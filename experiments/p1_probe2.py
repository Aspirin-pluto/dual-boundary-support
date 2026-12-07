"""P1 probe v2 -- ambiguity and error both measured in PIXELS.

Fixes the flaw of v1, where ambiguity was a spread of score values and error was
a blob-overlap number: the two were not comparable.

Definition used here
--------------------
* anchors are mined from the image itself (zero reference), thresholds are
  image-level score quantiles;
* every abnormal anchor is matched to its k nearest NORMAL anchors in feature
  space -- each match is a *plausible pairing*;
* along each pairing's image-space segment the reference score crosses the
  midpoint threshold at some pixel: that pixel is where THIS pairing says the
  boundary is;
* ambiguity u = mean pairwise distance (px) among the crossing points of one
  abnormal anchor;
* error = distance (px) from those crossings to the ground-truth boundary,
  approximated by successive dilations (ring radius).

If u and error are unrelated, the ambiguity story is dead and we say so.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.index import load_index  # noqa: E402
from src.metrics import dilate, rankdata  # noqa: E402
from src.score import build_memory, emb_avg, score_patches  # noqa: E402

CAT = "capsules"
RES = 448
PATCH = 14
GRID = (RES // PATCH, RES // PATCH)
Q_N, Q_A = 0.30, 0.98
K = 5
RADII = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]


def load_rgb(p: str) -> torch.Tensor:
    from PIL import Image
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    im = Image.open(p).convert("RGB").resize((RES, RES), Image.BICUBIC)
    a = (np.asarray(im, dtype=np.float32) / 255.0 - mean) / std
    return torch.from_numpy(a).permute(2, 0, 1)


def load_mask(p: str | None) -> np.ndarray:
    from PIL import Image
    if not p:
        return np.zeros((RES, RES), bool)
    m = Image.open(p).convert("L").resize((RES, RES), Image.NEAREST)
    return np.asarray(m) > 0


@torch.no_grad()
def extract(model, paths, batch=8):
    out = []
    for i in range(0, len(paths), batch):
        x = torch.stack([load_rgb(p) for p in paths[i : i + batch]]).cuda()
        out.append(model.forward_features(x)[:, 1:, :].cpu())
    return torch.cat(out)


def spearman(a, b):
    ra, rb = rankdata(a), rankdata(b)
    ra = (ra - ra.mean()) / (ra.std() + 1e-12)
    rb = (rb - rb.mean()) / (rb.std() + 1e-12)
    return float((ra * rb).mean())


def patch_centers():
    ys, xs = np.mgrid[0 : GRID[0], 0 : GRID[1]]
    return (ys * PATCH + PATCH // 2).ravel(), (xs * PATCH + PATCH // 2).ravel()


def crossing(s_map, a, b, mid):
    """First patch-grid position along a->b where the score crosses `mid`.

    a, b are (row, col) indices in the 32x32 patch grid; the returned point is in
    pixels (so it is comparable with the ground-truth boundary distance).
    """
    t = np.linspace(0.0, 1.0, 25)
    ys = a[0] + (b[0] - a[0]) * t
    xs = a[1] + (b[1] - a[1]) * t
    iy = np.clip(np.rint(ys).astype(int), 0, GRID[0] - 1)
    ix = np.clip(np.rint(xs).astype(int), 0, GRID[1] - 1)
    vals = s_map[iy, ix]
    for i in range(1, len(t)):
        if (vals[i - 1] - mid) * (vals[i] - mid) <= 0 and vals[i] != vals[i - 1]:
            py = ys[i] * PATCH + PATCH // 2
            px = xs[i] * PATCH + PATCH // 2
            return float(py), float(px)
    return None


def dist_to_boundary(boundary_band, crossings):
    """Approximate pixel distance from each crossing to the GT boundary band."""
    out = []
    for (y, x) in crossings:
        inside = boundary_band[max(0, int(y) - 1) : int(y) + 2, max(0, int(x) - 1) : int(x) + 2]
        if inside.any():
            out.append(0.0)
            continue
        d = None
        for r in RADII:
            grown = dilate(boundary_band, r)
            if grown[int(y), int(x)]:
                d = float(r)
                break
        out.append(d if d is not None else float(max(RADII) * 2))
    return np.asarray(out)


def main():
    import timm

    recs = [r for r in load_index(REPO / "data/index/visa_1cls.json") if r["category"] == CAT]
    train = [r["path"] for r in recs if r["split"] == "train"]
    test = [r for r in recs if r["split"] == "test" and r["label"] == 1]

    model = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True,
                              num_classes=0, img_size=RES, dynamic_img_size=True).eval().cuda()
    tr = emb_avg(extract(model, train).cuda(), GRID, 3).cpu()
    memory = build_memory(tr, ratio=0.01, seed=0).cuda()
    feats = emb_avg(extract(model, [r["path"] for r in test]).cuda(), GRID, 3)
    dist = score_patches(feats, memory)

    cy, cx = patch_centers()
    rows = []
    for i, r in enumerate(test):
        s = dist[i].cpu().numpy()
        s_map = s.reshape(GRID)
        lo, hi = np.quantile(s, Q_N), np.quantile(s, Q_A)
        if hi - lo < 1e-6:
            continue
        mid = 0.5 * (lo + hi)
        idx_n = np.flatnonzero(s <= lo)
        idx_a = np.flatnonzero(s >= hi)
        if len(idx_n) < K or not len(idx_a):
            continue

        d = torch.cdist(feats[i, idx_a].cpu(), feats[i, idx_n].cpu())
        topk = d.topk(min(K, d.shape[1]), largest=False).indices.numpy()

        gt = load_mask(r["mask"])
        from src.metrics import boundary_band
        gb = boundary_band(gt, 1)

        per_anchor_pts, all_pts = [], []
        for ai in range(len(idx_a)):
            pts = []
            ra, ca = divmod(int(idx_a[ai]), GRID[1])
            for ni in topk[ai]:
                rn, cn = divmod(int(idx_n[ni]), GRID[1])
                c = crossing(s_map, (ra, ca), (rn, cn), mid)
                if c is not None:
                    pts.append(c)
            if len(pts) >= 2:
                arr = np.asarray(pts)
                dd = np.linalg.norm(arr[:, None, :] - arr[None, :, :], axis=-1)
                iu = np.triu_indices(len(arr), k=1)
                per_anchor_pts.append(dd[iu].mean())
            all_pts.extend(pts)

        if not per_anchor_pts:
            continue
        u = float(np.mean(per_anchor_pts))
        err = float(dist_to_boundary(gb, all_pts).mean())
        rows.append(dict(image=Path(r["path"]).name, u=u, err=err,
                         area=float(gt.mean()), n_a=int(len(idx_a))))

    u = np.array([r["u"] for r in rows])
    e = np.array([r["err"] for r in rows])
    a = np.array([r["area"] for r in rows])
    print(f"images used: {len(rows)}")
    print(f"ambiguity (px) : mean {u.mean():.2f}  std {u.std():.2f}  range [{u.min():.2f}, {u.max():.2f}]")
    print(f"error     (px) : mean {e.mean():.2f}  std {e.std():.2f}")
    print(f"defect area    : mean {a.mean():.4f}")
    print(f"\nSpearman rho(u, err)              = {spearman(u, e):+.3f}")
    print(f"Spearman rho(sqrt(area), err)     = {spearman(np.sqrt(a), e):+.3f}")
    print(f"Spearman rho(u, sqrt(area))       = {spearman(u, np.sqrt(a)):+.3f}")
    # size-controlled: residual of u after removing its dependence on size
    z = np.polyfit(np.sqrt(a), u, 1)
    u_res = u - np.polyval(z, np.sqrt(a))
    print(f"Spearman rho(u|size, err)         = {spearman(u_res, e):+.3f}")

    out = REPO / "runs/p1_probe2.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(rows=rows), indent=1))
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
