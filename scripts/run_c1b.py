"""C1b: boundary-targeted supports (v5*) instead of the fixed midpoint.

Round 1 put supports at t = 0.45 / 0.55 of the segment between a paired normal and
abnormal anchor -- a guess that has no relation to the model's own decision boundary.
This script fixes that in one way only:

  1. train f0 on the v7 (direct-anchor) supports, 12 epochs, same budget as C1;
  2. for every pair, walk the segment and find t* where f0's probability crosses 0.5
     (`src.anchor.make_supports`), then take the two supports at t* -+ eps;
  3. drop pairs whose path never crosses (report the drop rate);
  4. train f1 from scratch on those supports, same architecture/seed/epochs, and
     evaluate on the same target sets.

Arms:
    v5star     paired anchors, supports placed at f0's boundary
    v5starshuf paired anchors with partners SHUFFLED, same placement rule

If v5star does not beat v7 (0.6948 image AUROC, 0.8230 pixel AUROC), the pairing
story is dead in this form; if it beats v7 but v5starshuf does too, the gain comes
from boundary targeting, not from pairing.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.anchor import place_supports  # noqa: E402
from src.backbone import extract, grid_for, load_mask, load_model, memory_from  # noqa: E402
from src.index import load_index  # noqa: E402
from src.metrics import average_precision, roc_auc  # noqa: E402
from src.predictor import predict, train_predictor  # noqa: E402
from src.score import emb_avg, score_patches  # noqa: E402
from src.support import pair_anchors, select_anchors, synthesize  # noqa: E402


def _safe(v):
    v = float(v)
    return v if np.isfinite(v) else float("nan")


def youden_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    """Threshold maximising TPR - FPR on f0's own training supports.

    f0 is fit on a mixed pool (easy normal patches + GT abnormal patches), so its
    raw 0.5 output is not the decision point we care about; the Youden point is the
    closest thing to 'where this classifier actually separates the two sides'.
    """
    pos, neg = scores[labels >= 0.5], scores[labels < 0.5]
    if pos.size == 0 or neg.size == 0:
        return 0.5
    best, best_t = -1.0, 0.5
    for t in np.unique(np.concatenate([pos, neg])):
        j = float((pos >= t).mean()) - float((neg >= t).mean())
        if j > best:
            best, best_t = j, float(t)
    return best_t


def feats_of(model, paths, res, grid, dim=384):
    if not paths:
        return np.zeros((0, grid[0] * grid[1], dim), dtype=np.float32)
    f = extract(model, paths, res)
    f = emb_avg(f.cuda(), grid, k=3).cpu().numpy()
    return f.astype(np.float32)


def scores_of(feats, memory):
    with torch.no_grad():
        s = score_patches(torch.from_numpy(feats).cuda(), memory)
    return s.cpu().numpy()


def patch_mask(mask_px, grid):
    h, w = grid
    ph, pw = mask_px.shape[0] // h, mask_px.shape[1] // w
    m = mask_px[: h * ph, : w * pw].reshape(h, ph, w, pw).mean(axis=(1, 3))
    return (m > 0.5).reshape(-1)


def coords(grid):
    ys, xs = np.mgrid[0 : grid[0], 0 : grid[1]]
    return np.stack([ys.ravel() / max(grid[0] - 1, 1), xs.ravel() / max(grid[1] - 1, 1)], axis=1)


def direct_supports(feats_a, masks_a, feats_n, scores, grid, max_pairs, seed, norm_per_img=10):
    """v7 exactly as in C1: raw anchors, no synthesis."""
    xy = coords(grid)
    xs_all, ys_all = [], []
    for i in range(feats_a.shape[0]):
        idx_n, idx_a = select_anchors(scores[i], patch_mask(masks_a[i], grid), max_abn=max_pairs)
        if idx_n.size == 0 or idx_a.size == 0:
            continue
        sup, lab = synthesize(feats_a[i][idx_n], feats_a[i][idx_a],
                              np.stack([np.arange(min(len(idx_n), len(idx_a))),
                                        np.arange(min(len(idx_n), len(idx_a)))], 1),
                              "direct")
        xs_all.append(sup)
        ys_all.append(lab)
    rng = np.random.default_rng(seed)
    for i in range(feats_n.shape[0]):
        pick = rng.permutation(feats_n.shape[1])[:norm_per_img]
        xs_all.append(feats_n[i][pick])
        ys_all.append(np.zeros(len(pick), dtype=np.float32))
    return (np.concatenate(xs_all).astype(np.float32),
            np.concatenate(ys_all).astype(np.float32))


def boundary_supports(f0, feats_a, masks_a, feats_n, scores, grid, max_pairs, seed,
                      eps=0.03, shuffle=False, tau=0.5, tol=0.10):
    """Place supports at f0's decision boundary along each paired segment.

    Pairs whose segment never comes near the boundary are dropped, and the drop
    count is returned so the write-up can report it instead of hiding it.
    """
    xy = coords(grid)
    xs_all, ys_all = [], []
    stats = {"crossed": 0, "near": 0, "dropped": 0, "degenerate": 0, "start_crossed": 0,
             "pairs_total": 0}
    for i in range(feats_a.shape[0]):
        idx_n, idx_a = select_anchors(scores[i], patch_mask(masks_a[i], grid), max_abn=max_pairs)
        if idx_n.size == 0 or idx_a.size == 0:
            continue
        pairs = pair_anchors(feats_a[i][idx_n], feats_a[i][idx_a], xy[idx_n], xy[idx_a],
                             shuffle_seed=seed if shuffle else None)
        if len(pairs) == 0:
            continue
        zn, za = feats_a[i][idx_n], feats_a[i][idx_a]

        def score_fn(z, _f0=f0):
            return predict(_f0, np.atleast_2d(z)).reshape(-1)

        for a_i, n_i in pairs:
            stats["pairs_total"] += 1
            out = place_supports(score_fn, zn[n_i], za[a_i], tau=tau, eps=eps, n=33, tol=tol)
            if not out["ok"]:
                stats[out["kind"]] = stats.get(out["kind"], 0) + 1
                continue
            stats[out["kind"]] += 1
            xs_all.append(np.asarray(out["z_neg"], np.float32)[None, :])
            ys_all.append(np.array([0.0], dtype=np.float32))
            xs_all.append(np.asarray(out["z_pos"], np.float32)[None, :])
            ys_all.append(np.array([1.0], dtype=np.float32))

    rng = np.random.default_rng(seed)
    for i in range(feats_n.shape[0]):
        pick = rng.permutation(feats_n.shape[1])[:10]
        xs_all.append(feats_n[i][pick])
        ys_all.append(np.zeros(len(pick), dtype=np.float32))

    if not xs_all:
        return np.zeros((0, feats_a.shape[-1]), np.float32), np.zeros((0,), np.float32), stats
    return (np.concatenate(xs_all).astype(np.float32),
            np.concatenate(ys_all).astype(np.float32),
            stats)


def add_shot(X, y, tgt, shot_patches, seed):
    extra = []
    for d in tgt.values():
        sf = d["shot_feats"]
        if sf.shape[0]:
            flat = sf.reshape(-1, sf.shape[-1])
            idx = np.random.default_rng(seed).permutation(flat.shape[0])[:shot_patches]
            extra.append(flat[idx])
    if extra:
        X = np.concatenate([X] + extra).astype(np.float32)
        y = np.concatenate([y, np.zeros(sum(e.shape[0] for e in extra), np.float32)])
    return X, y


def fit_eval(arm, X, y, tgt, grid, res, epochs, seed, rows):
    pm = np.random.default_rng(seed).permutation(len(X))
    n_val = max(256, int(0.1 * len(X)))
    f = train_predictor(X[pm[n_val:]], y[pm[n_val:]], dim=X.shape[1], epochs=epochs,
                        seed=seed, val=(X[pm[:n_val]], y[pm[:n_val]]))
    for cat, d in tgt.items():
        tf = d["feats"]
        prob = predict(f, tf.reshape(-1, tf.shape[-1]))
        maps = prob.reshape(tf.shape[0], grid[0], grid[1]).astype(np.float32)
        maps_px = torch.nn.functional.interpolate(
            torch.from_numpy(maps).unsqueeze(1), size=(res, res),
            mode="bilinear", align_corners=False).squeeze(1).numpy()
        y_pix = d["masks"].reshape(-1).astype(bool)
        s_pix = maps_px.reshape(-1)
        img = maps_px.reshape(maps_px.shape[0], -1).max(1)
        row = {"arm": arm, "target": cat, "supports": int(len(X)),
               "pixel_auroc": round(_safe(roc_auc(y_pix, s_pix)), 4),
               "pixel_ap": round(_safe(average_precision(y_pix, s_pix)), 4),
               "image_auroc": round(_safe(roc_auc(d["labels"], img)), 4)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    return f


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--source", default="pcb1,pcb2,pcb3,pcb4")
    ap.add_argument("--target", default="capsules,candle,cashew,macaroni1")
    ap.add_argument("--model", default="vit_small_patch14_dinov2.lvd142m")
    ap.add_argument("--resolution", type=int, default=448)
    ap.add_argument("--max-source", type=int, default=40)
    ap.add_argument("--max-anom", type=int, default=60)
    ap.add_argument("--max-pairs", type=int, default=30)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--shot", type=int, default=1)
    ap.add_argument("--shot-patches", type=int, default=256)
    ap.add_argument("--eps", type=float, default=0.03)
    ap.add_argument("--tol", type=float, default=0.10,
                    help="accept a pair whose segment comes within this distance of tau")
    ap.add_argument("--tau-mode", default="mid", choices=["auto", "mid", "half"],
                    help="mid = midpoint of class medians (default); auto = Youden; half = fixed 0.5")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    recs = load_index(args.index)
    src_cats = [c.strip() for c in args.source.split(",")]
    tgt_cats = [c.strip() for c in args.target.split(",")]
    grid = grid_for(args.resolution)
    rng = np.random.default_rng(args.seed)

    src_normals = [r for r in recs if r["category"] in src_cats and r["split"] == "train"]
    src_anoms = [r for r in recs if r["category"] in src_cats and r["split"] == "test" and r["label"] == 1]
    perm = rng.permutation(len(src_normals))
    half = len(perm) // 2
    mem_paths = [src_normals[i]["path"] for i in perm[:half]][:400]
    anchor_normals = [src_normals[i] for i in perm[half:]][: args.max_source]
    anom_sel = [src_anoms[i] for i in rng.permutation(len(src_anoms))[: args.max_anom]]

    t0 = time.time()
    model = load_model(args.model, args.resolution)
    memory = memory_from(model, mem_paths, args.resolution, 0.01, args.seed)
    feats_a = feats_of(model, [r["path"] for r in anom_sel], args.resolution, grid)
    masks_a = [load_mask(r["mask"], args.resolution) for r in anom_sel]
    feats_n = feats_of(model, [r["path"] for r in anchor_normals], args.resolution, grid)
    scores = scores_of(feats_a, memory)
    print(f"source ready {feats_a.shape} ({time.time() - t0:.1f}s)", flush=True)

    tgt = {}
    for cat in tgt_cats:
        test = [r for r in recs if r["category"] == cat and r["split"] == "test"]
        shots = [r for r in recs if r["category"] == cat and r["split"] == "train"
                 and r["label"] == 0][: args.shot]
        tgt[cat] = {
            "feats": feats_of(model, [r["path"] for r in test], args.resolution, grid),
            "masks": np.stack([load_mask(r["mask"], args.resolution) for r in test]),
            "labels": np.array([r["label"] for r in test]),
            "shot_feats": feats_of(model, [r["path"] for r in shots], args.resolution, grid),
        }
        print(f"target {cat}: {tgt[cat]['feats'].shape[0]} test ({time.time() - t0:.1f}s)", flush=True)

    rows, summary = [], {}

    # ---- f0: the v7 baseline, used only as the boundary probe --------------
    X7, y7 = direct_supports(feats_a, masks_a, feats_n, scores, grid, args.max_pairs, args.seed)
    X7, y7 = add_shot(X7, y7, tgt, args.shot_patches, args.seed)
    print(f"v7 supports {len(X7)}", flush=True)
    f0 = fit_eval("v7", X7, y7, tgt, grid, args.resolution, args.epochs, args.seed, rows)

    # ---- v5star / v5starshuf ----------------------------------------------
    s7 = predict(f0, X7).reshape(-1)
    s_neg, s_pos = s7[y7 < 0.5], s7[y7 >= 0.5]
    if args.tau_mode == "auto":
        tau = youden_threshold(s7, y7)
    elif args.tau_mode == "mid":
        tau = float((np.median(s_neg) + np.median(s_pos)) / 2) if s_pos.size else 0.5
    else:
        tau = 0.5
    print(f"f0 boundary tau={tau:.4f} ({args.tau_mode}); "
          f"train scores: neg med={np.median(s_neg):.3f} pos med={np.median(s_pos):.3f}", flush=True)

    for arm, shuffle in (("v5star", False), ("v5starshuf", True)):
        t0 = time.time()
        Xs, ys, stats = boundary_supports(
            f0, feats_a, masks_a, feats_n, scores, grid, args.max_pairs, args.seed,
            eps=args.eps, shuffle=shuffle, tau=tau, tol=args.tol)
        if len(Xs) == 0:
            print(f"{arm}: no supports ({stats})", flush=True)
            summary[arm] = {"stats": stats}
            continue
        Xs, ys = add_shot(Xs, ys, tgt, args.shot_patches, args.seed)
        fit_eval(arm, Xs, ys, tgt, grid, args.resolution, args.epochs, args.seed, rows)
        summary[arm] = {"stats": stats, "supports": int(len(Xs))}
        print(f"[{arm}] {stats} ({time.time() - t0:.1f}s)", flush=True)

    print("\n=== C1b summary ===")
    for a in dict.fromkeys(r["arm"] for r in rows):
        sub = [r for r in rows if r["arm"] == a]
        print(f"{a:12s} pixelAUC={np.nanmean([r['pixel_auroc'] for r in sub]):.4f} "
              f"imgAUC={np.nanmean([r['image_auroc'] for r in sub]):.4f}")

    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"args": vars(args), "rows": rows, "summary": summary},
                                indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"saved -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
