"""C2 -- what happens when the support pool is contaminated by false anchors?

The audit's Prediction 3 says confidence errors must not reverse the gain. Up to now
every arm was fed clean anchors, so there was nothing to reverse. This script
injects a controlled rate of *false alarms* into the source pool: patches taken from
normal training images but labelled abnormal. That is the realistic failure for an
anomaly detector -- a normal-looking patch that an upstream selector flags as
defective -- and it is invisible to any method that trusts its anchors.

Arms (same 1-shot budget, same architecture/seed/epochs):

    clean      p=0
    c10        p=0.10 of the source-normal patches flipped to abnormal
    c25        p=0.25
    c50        p=0.50
    c25filt    p=0.25, but the most suspicious source-normal patches (highest memory
               score, i.e. the ones an unlabelled reliability filter would drop) are
               removed *before* contamination

If c50 collapses while c25filt stays close to clean, the contribution is "reliability
filtering buys robustness to contaminated supports" -- the only mechanism-level claim
still standing. If everything collapses equally, the anchors are simply not load
bearing and the negative-result route absorbs this too.

Usage:
    python scripts/run_c2.py --index data/index/visa_1cls.json \
        --target capsules,candle,cashew,macaroni1 --out runs/c2/c2_contam.json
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

import run_c1b as c1b  # noqa: E402
from src.backbone import grid_for, load_mask, load_model, memory_from  # noqa: E402
from src.index import load_index  # noqa: E402
from src.metrics import average_precision, roc_auc  # noqa: E402
from src.predictor import predict, train_predictor  # noqa: E402
from src.support import select_anchors, synthesize  # noqa: E402


def _safe(v):
    v = float(v)
    return v if np.isfinite(v) else float("nan")


def build_pool(feats_a, masks_a, feats_n, scores, grid, max_pairs, norm_per_img=10):
    """v7 supports, but keeping the source-normal rows identifiable."""
    xs, ys, is_source_normal = [], [], []
    for i in range(feats_a.shape[0]):
        idx_n, idx_a = select_anchors(scores[i], c1b.patch_mask(masks_a[i], grid), max_abn=max_pairs)
        if idx_n.size == 0 or idx_a.size == 0:
            continue
        k = min(len(idx_n), len(idx_a))
        sup, lab = synthesize(feats_a[i][idx_n], feats_a[i][idx_a],
                              np.stack([np.arange(k), np.arange(k)], 1), "direct")
        xs.append(sup)
        ys.append(lab)
        is_source_normal.append(np.zeros(len(lab), bool))
    for i in range(feats_n.shape[0]):
        pick = np.arange(feats_n.shape[1])[:norm_per_img]
        xs.append(feats_n[i][pick])
        ys.append(np.zeros(len(pick), np.float32))
        is_source_normal.append(np.ones(len(pick), bool))
    X = np.concatenate(xs).astype(np.float32)
    y = np.concatenate(ys).astype(np.float32)
    return X, y, np.concatenate(is_source_normal)


def evaluate(X, y, tgt, grid, res, epochs, seed, rows, arm):
    pm = np.random.default_rng(seed).permutation(len(X))
    n_val = max(256, int(0.1 * len(X)))
    f = train_predictor(X[pm[n_val:]], y[pm[n_val:]], dim=X.shape[1], epochs=epochs,
                        seed=seed, val=(X[pm[:n_val]], y[pm[:n_val]]))
    for cat, d in tgt.items():
        tf = d["feats"]
        prob = predict(f, tf.reshape(-1, tf.shape[-1])).reshape(tf.shape[0], grid[0], grid[1])
        maps = torch.nn.functional.interpolate(
            torch.from_numpy(prob.astype(np.float32)).unsqueeze(1), size=(res, res),
            mode="bilinear", align_corners=False).squeeze(1).numpy()
        y_pix = d["masks"].reshape(-1).astype(bool)
        s_pix = maps.reshape(-1)
        row = {"arm": arm, "target": cat, "supports": int(len(X)),
               "pos_frac": round(float(y.mean()), 3),
               "pixel_auroc": round(_safe(roc_auc(y_pix, s_pix)), 4),
               "pixel_ap": round(_safe(average_precision(y_pix, s_pix)), 4),
               "image_auroc": round(_safe(roc_auc(d["labels"], maps.reshape(len(maps), -1).max(1))), 4)}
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
    ap.add_argument("--rates", default="0,0.1,0.25,0.5")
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
    feats_a = c1b.feats_of(model, [r["path"] for r in anom_sel], args.resolution, grid)
    masks_a = [load_mask(r["mask"], args.resolution) for r in anom_sel]
    feats_n = c1b.feats_of(model, [r["path"] for r in anchor_normals], args.resolution, grid)
    scores = c1b.scores_of(feats_a, memory)
    print(f"source ready ({time.time() - t0:.1f}s)", flush=True)

    tgt = {}
    for cat in tgt_cats:
        test = [r for r in recs if r["category"] == cat and r["split"] == "test"]
        shots = [r for r in recs if r["category"] == cat and r["split"] == "train"
                 and r["label"] == 0][: args.shot]
        tgt[cat] = {
            "feats": c1b.feats_of(model, [r["path"] for r in test], args.resolution, grid),
            "masks": np.stack([load_mask(r["mask"], args.resolution) for r in test]),
            "labels": np.array([r["label"] for r in test]),
            "shot_feats": c1b.feats_of(model, [r["path"] for r in shots], args.resolution, grid),
        }
        print(f"target {cat}: {tgt[cat]['feats'].shape[0]} ({time.time() - t0:.1f}s)", flush=True)

    X7, y7, src_norm = build_pool(feats_a, masks_a, feats_n, scores, grid, args.max_pairs)
    print(f"pool {len(X7)} ({int(src_norm.sum())} source-normal, pos_frac={y7.mean():.3f})", flush=True)

    # suspicion score for the unlabelled filter: memory distance of each source-normal patch
    flat_norm = X7[src_norm]
    with torch.no_grad():
        s_norm = c1b.score_patches(
            torch.from_numpy(flat_norm).cuda().unsqueeze(1), memory).cpu().numpy()
    if s_norm.ndim == 3:
        s_norm = s_norm.mean(-1)
    s_norm = s_norm.reshape(-1)
    norm_idx = np.flatnonzero(src_norm)

    def make_arm(rate: float, filt: bool):
        """Return (X, y) with `rate` of the surviving source-normal patches flipped."""
        if filt:
            keep_local = np.argsort(s_norm)[: int(len(s_norm) * 0.75)]
            drop_rows = norm_idx[np.setdiff1d(np.arange(len(norm_idx)), keep_local)]
            keep_mask = np.ones(len(X7), bool)
            keep_mask[drop_rows] = False
            X, y = X7[keep_mask].copy(), y7[keep_mask].copy()
            newpos = np.cumsum(keep_mask) - 1
            surviving = newpos[norm_idx[keep_local]]
            sus = s_norm[keep_local]
        else:
            X, y = X7.copy(), y7.copy()
            surviving = norm_idx
            sus = s_norm
        if rate > 0:
            n_flip = int(round(rate * len(surviving)))
            order = np.argsort(-sus)
            y[surviving[order[:n_flip]]] = 1.0
        return X, y

    rows = []
    for rate in [float(x) for x in args.rates.split(",")]:
        for filt in (False, True):
            if filt and rate == 0.0:
                continue
            arm = f"c{int(rate * 100)}" + ("filt" if filt else "")
            X, y = make_arm(rate, filt)
            X, y = c1b.add_shot(X, y, tgt, args.shot_patches, args.seed)
            evaluate(X, y, tgt, grid, args.resolution, args.epochs, args.seed, rows, arm)
            print(f"[{arm}] done ({time.time() - t0:.1f}s)", flush=True)

    print("\n=== C2 summary ===")
    for a in dict.fromkeys(r["arm"] for r in rows):
        sub = [r for r in rows if r["arm"] == a]
        print(f"{a:10s} pixAUC={np.nanmean([r['pixel_auroc'] for r in sub]):.4f} "
              f"imgAUC={np.nanmean([r['image_auroc'] for r in sub]):.4f} "
              f"pos={np.mean([r['pos_frac'] for r in sub]):.3f}")

    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"args": vars(args), "rows": rows}, indent=1, ensure_ascii=False),
                     encoding="utf-8")
        print(f"saved -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
