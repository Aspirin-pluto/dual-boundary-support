"""Why does C1b drop every pair at the boundary search?

Reuses run_c1b's pipeline (source setup, v7 supports, f0) but instead of training
f1 it prints:
  * the score distribution of f0 on its own training supports, split by label;
  * the f0 probability profile along the first few normal->abnormal segments;
  * how many pairs `make_supports` accepts for several candidate thresholds tau.

Usage:
    python scripts/diag_scores.py --index data/index/visa_1cls.json \
        --source pcb1 --target capsules --max-anom 8 --max-pairs 6 --epochs 12
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from run_c1b import (  # noqa: E402
    add_shot, coords, direct_supports, feats_of, patch_mask, scores_of,
)
from src.anchor import first_crossing, make_supports, path_point  # noqa: E402
from src.backbone import grid_for, load_mask, load_model, memory_from  # noqa: E402
from src.index import load_index  # noqa: E402
from src.predictor import predict, train_predictor  # noqa: E402
from src.support import pair_anchors, select_anchors  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index/visa_1cls.json")
    ap.add_argument("--source", default="pcb1")
    ap.add_argument("--target", default="capsules")
    ap.add_argument("--model", default="vit_small_patch14_dinov2.lvd142m")
    ap.add_argument("--resolution", type=int, default=448)
    ap.add_argument("--max-source", type=int, default=8)
    ap.add_argument("--max-anom", type=int, default=8)
    ap.add_argument("--max-pairs", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--shot", type=int, default=1)
    ap.add_argument("--shot-patches", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eps", type=float, default=0.03)
    args = ap.parse_args()

    recs = load_index(args.index)
    src_cats = [c.strip() for c in args.source.split(",")]
    grid = grid_for(args.resolution)
    rng = np.random.default_rng(args.seed)

    src_normals = [r for r in recs if r["category"] in src_cats and r["split"] == "train"]
    src_anoms = [r for r in recs if r["category"] in src_cats and r["split"] == "test" and r["label"] == 1]
    perm = rng.permutation(len(src_normals))
    half = len(perm) // 2
    mem_paths = [src_normals[i]["path"] for i in perm[:half]][:400]
    anchor_normals = [src_normals[i] for i in perm[half:]][: args.max_source]
    anom_sel = [src_anoms[i] for i in rng.permutation(len(src_anoms))[: args.max_anom]]

    model = load_model(args.model, args.resolution)
    memory = memory_from(model, mem_paths, args.resolution, 0.01, args.seed)
    feats_a = feats_of(model, [r["path"] for r in anom_sel], args.resolution, grid)
    masks_a = [load_mask(r["mask"], args.resolution) for r in anom_sel]
    feats_n = feats_of(model, [r["path"] for r in anchor_normals], args.resolution, grid)
    scores = scores_of(feats_a, memory)

    tgt = {}
    for cat in [c.strip() for c in args.target.split(",")]:
        test = [r for r in recs if r["category"] == cat and r["split"] == "test"]
        shots = [r for r in recs if r["category"] == cat and r["split"] == "train" and r["label"] == 0][: args.shot]
        tgt[cat] = {"shot_feats": feats_of(model, [r["path"] for r in shots], args.resolution, grid)}

    X7, y7 = direct_supports(feats_a, masks_a, feats_n, scores, grid, args.max_pairs, args.seed)
    X7, y7 = add_shot(X7, y7, tgt, args.shot_patches, args.seed)
    pm = np.random.default_rng(args.seed).permutation(len(X7))
    n_val = max(256, int(0.1 * len(X7)))
    f0 = train_predictor(X7[pm[n_val:]], y7[pm[n_val:]], dim=X7.shape[1], epochs=args.epochs,
                         seed=args.seed, val=(X7[pm[:n_val]], y7[pm[:n_val]]))

    s7 = predict(f0, X7).reshape(-1)
    for lab, name in ((0.0, "neg(normal/shot)"), (1.0, "pos(abnormal anchor)")):
        v = s7[y7 == lab]
        if v.size:
            print(f"f0 on {name:22s} n={v.size:4d} min={v.min():.3f} p10={np.percentile(v,10):.3f} "
                  f"med={np.median(v):.3f} p90={np.percentile(v,90):.3f} max={v.max():.3f} "
                  f"frac>=0.5={float((v>=0.5).mean()):.2f}")

    xy = coords(grid)
    print("\nsegment profiles (t = 0..1):")
    prof = []
    for i in range(feats_a.shape[0]):
        idx_n, idx_a = select_anchors(scores[i], patch_mask(masks_a[i], grid), max_abn=args.max_pairs)
        if idx_n.size == 0 or idx_a.size == 0:
            continue
        pairs = pair_anchors(feats_a[i][idx_n], feats_a[i][idx_a], xy[idx_n], xy[idx_a])
        zn, za = feats_a[i][idx_n], feats_a[i][idx_a]
        for a_i, n_i in pairs[:2]:
            ts = np.linspace(0, 1, 9)
            zs = np.stack([path_point(zn[n_i], za[a_i], t) for t in ts])
            sv = predict(f0, zs).reshape(-1)
            prof.append(sv)
            print("  t= " + " ".join(f"{t:.2f}" for t in ts))
            print("  s= " + " ".join(f"{v:.2f}" for v in sv))
    if not prof:
        print("  no pairs at all")

    print("\naccept rate of make_supports for candidate tau:")
    allpairs = []
    for i in range(feats_a.shape[0]):
        idx_n, idx_a = select_anchors(scores[i], patch_mask(masks_a[i], grid), max_abn=args.max_pairs)
        if idx_n.size == 0 or idx_a.size == 0:
            continue
        pairs = pair_anchors(feats_a[i][idx_n], feats_a[i][idx_a], xy[idx_n], xy[idx_a])
        for a_i, n_i in pairs:
            allpairs.append((feats_a[i][idx_n][n_i], feats_a[i][idx_a][a_i]))
    s_neg_ref = s7[y7 == 0.0]
    s_pos_ref = s7[y7 == 1.0]
    cands = {
        "0.50": 0.5,
        "mid_point_of_means": float((s_neg_ref.mean() + s_pos_ref.mean()) / 2) if s_pos_ref.size else 0.5,
        "median_all": float(np.median(s7)),
        "youden": float(_youden(s_neg_ref, s_pos_ref)) if s_pos_ref.size else 0.5,
    }
    for name, tau in cands.items():
        n_ok = 0
        for zn, za in allpairs:
            out = make_supports(lambda z: float(predict(f0, np.atleast_2d(z)).reshape(-1)[0]),
                                zn, za, tau=tau, eps=args.eps, n=33)
            n_ok += int(out["ok"])
        print(f"  tau={tau:.3f} ({name:20s}) accepted {n_ok}/{len(allpairs)}")


def _youden(neg: np.ndarray, pos: np.ndarray) -> float:
    best, best_t = -1.0, 0.5
    for t in np.unique(np.concatenate([neg, pos])):
        tpr = float((pos >= t).mean())
        fpr = float((neg >= t).mean())
        if tpr - fpr > best:
            best, best_t = tpr - fpr, float(t)
    return best_t


if __name__ == "__main__":
    main()
