"""P1 probe: is pairing ambiguity measurable, and does it track localization error?

Minimal, honest version of the core premise:
  * frozen DINOv2 features, PatchCore-style reference score s0 (zero reference:
    no target support images, anchors are mined from the image itself)
  * normal/abnormal anchors by score quantiles
  * for every abnormal anchor, its k nearest NORMAL anchors are all plausible
    partners -> each partner gives a boundary estimate b (score-axis midpoint)
  * ambiguity u = std of b over all plausible pairs, normalised by the anchor
    score gap
  * localisation error = 1 - boundary_recall at the score midpoint

If u and error are unrelated, the whole "ambiguity" story dies here.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.index import load_index  # noqa: E402
from src.metrics import boundary_recall, rankdata  # noqa: E402
from src.score import build_memory, emb_avg, score_patches, to_score_map  # noqa: E402

CAT = "capsules"
RES = 448
PATCH = 14
GRID = (RES // PATCH, RES // PATCH)
Q_N = 0.30   # lowest 30% of patches = normal anchors
Q_A = 0.98   # top 2% = abnormal anchors
K = 5        # plausible partners per abnormal anchor


def load_image(p: str) -> torch.Tensor:
    from PIL import Image
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    im = Image.open(p).convert("RGB").resize((RES, RES), Image.BICUBIC)
    a = np.asarray(im, dtype=np.float32) / 255.0
    a = (a - mean) / std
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
        x = torch.stack([load_image(p) for p in paths[i : i + batch]]).cuda()
        out.append(model.forward_features(x)[:, 1:, :].cpu())
    return torch.cat(out)


def spearman(a, b):
    ra, rb = rankdata(a), rankdata(b)
    ra = (ra - ra.mean()) / (ra.std() + 1e-12)
    rb = (rb - rb.mean()) / (rb.std() + 1e-12)
    return float((ra * rb).mean())


def main():
    recs = [r for r in load_index(REPO / "data/index/visa_1cls.json") if r["category"] == CAT]
    train = [r["path"] for r in recs if r["split"] == "train"]
    test = [r for r in recs if r["split"] == "test" and r["label"] == 1]
    print(f"train {len(train)}  anomaly-test {len(test)}")

    import timm

    model = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True,
                              num_classes=0, img_size=RES, dynamic_img_size=True).eval().cuda()
    tr = emb_avg(extract(model, train).cuda(), GRID, 3).cpu()
    memory = build_memory(tr, ratio=0.01, seed=0).cuda()
    print(f"memory {tuple(memory.shape)}")

    te = [r["path"] for r in test]
    feats = emb_avg(extract(model, te).cuda(), GRID, 3)
    dist = score_patches(feats, memory)                      # (N, P) s0
    maps = to_score_map(dist, GRID, (RES, RES)).cpu().numpy()  # (N, H, W)

    rows = []
    for i, r in enumerate(test):
        s = dist[i].cpu().numpy()
        lo, hi = np.quantile(s, Q_N), np.quantile(s, Q_A)
        if hi - lo < 1e-6:
            continue
        idx_n = np.flatnonzero(s <= lo)
        idx_a = np.flatnonzero(s >= hi)
        if len(idx_n) < K or len(idx_a) < 1:
            continue

        # plausible partners: k nearest normal anchors per abnormal anchor (feature space)
        zn = feats[i, idx_n].cpu()
        za = feats[i, idx_a].cpu()
        d = torch.cdist(za, zn)                              # (A, N)
        kk = min(K, d.shape[1])
        topk = d.topk(kk, largest=False).indices.numpy()

        b = []
        for ai in range(len(idx_a)):
            for ni in topk[ai]:
                b.append(0.5 * (s[idx_a[ai]] + s[idx_n[ni]]))
        b = np.asarray(b)
        u = float(b.std() / max(hi - lo, 1e-6))

        # localisation error at the midpoint threshold
        gt = load_mask(r["mask"])
        pred = maps[i] >= 0.5 * (lo + hi)
        err = 1.0 - boundary_recall(pred, gt, tolerance=3)
        rows.append(dict(image=Path(r["path"]).name, u=u, err=float(err),
                         n_a=int(len(idx_a)), n_n=int(len(idx_n)), gap=float(hi - lo)))

    u = np.array([r["u"] for r in rows])
    e = np.array([r["err"] for r in rows])
    rho = spearman(u, e)
    print(f"\nimages used: {len(rows)}")
    print(f"ambiguity u : mean {u.mean():.3f}  std {u.std():.3f}  range [{u.min():.3f}, {u.max():.3f}]")
    print(f"error       : mean {e.mean():.3f}  std {e.std():.3f}")
    print(f"Spearman rho(u, error) = {rho:+.3f}")
    out = REPO / "runs/p1_probe.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(rho=rho, n=len(rows), rows=rows), indent=1))
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
