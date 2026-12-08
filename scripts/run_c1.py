"""C1: the four-arm matched-budget experiment.

Question: under an identical budget, do *paired, side-preserving* supports teach a
better frozen predictor than (a) the anchors themselves, (b) unpaired moves, or
(c) randomly rewired pairs?

Protocol (the part that must not drift between arms)
---------------------------------------------------
* backbone frozen; f = same MLP, same seed, same epochs, same optimiser;
* supports per image = 2 * n_pairs for EVERY arm (budget matched by construction);
* f is trained on source categories only and then frozen;
* target categories contribute NO images: evaluation is zero-reference;
* every arm is scored with the same metric code.

Run:
    python scripts/run_c1.py --source pcb1,pcb2,pcb3,pcb4 \
        --target capsules,candle,cashew --arms v7,v5,v5line,v5shuffle
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.backbone import extract, grid_for, load_mask, load_model, memory_from, score_maps  # noqa: E402
from src.index import load_index  # noqa: E402
from src.metrics import average_precision, roc_auc  # noqa: E402
from src.predictor import predict, train_predictor  # noqa: E402
from src.support import pair_anchors, select_anchors, synthesize  # noqa: E402

ARM_MODE = {"v7": "direct", "v5": "paired", "v5line": "line", "v5shuffle": "shuffle"}


def patch_mask(mask_px: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
    h, w = grid
    ph, pw = mask_px.shape[0] // h, mask_px.shape[1] // w
    m = mask_px[: h * ph, : w * pw].reshape(h, ph, w, pw).mean(axis=(1, 3))
    return (m > 0.5).reshape(-1)


def coords(grid: tuple[int, int]) -> np.ndarray:
    ys, xs = np.mgrid[0 : grid[0], 0 : grid[1]]
    out = np.stack([ys.ravel() / max(grid[0] - 1, 1), xs.ravel() / max(grid[1] - 1, 1)], axis=1)
    return out


def collect_supports(model, anom_paths, anom_masks, norm_paths, res, memory, mode, grid,
                     delta, seed, max_pairs=40, norm_per_img=10):
    """Turn source images into (supports, labels) for one arm.

    Only ANOMALOUS source images generate pairs (their GT mask gives real abnormal
    anchors). Normal source images contribute plain normal patches, sampled with a
    fixed budget per image, so the class ratio stays comparable across arms.
    """
    if not anom_paths:
        return np.zeros((0, 384)), np.zeros((0,))
    from src.score import emb_avg, score_patches
    feats = extract(model, anom_paths, res)                      # (N,P,D) raw tokens
    feats = emb_avg(feats.cuda(), grid, k=3).cpu()               # same smoothing as the scorer
    scores = score_patches(feats.cuda(), memory).cpu().numpy()   # (N,P) patch-level s0
    feats = feats.numpy()

    xy = coords(grid)
    xs_all, ys_all = [], []
    for i in range(len(anom_paths)):
        s = scores[i]
        gt = patch_mask(anom_masks[i], grid)
        idx_n, idx_a = select_anchors(s, gt, max_abn=max_pairs)
        if idx_n.size == 0 or idx_a.size == 0:
            continue
        pairs = pair_anchors(feats[i][idx_n], feats[i][idx_a], xy[idx_n], xy[idx_a],
                             shuffle_seed=seed if mode == "shuffle" else None)
        if len(pairs) == 0:
            continue
        sup, lab = synthesize(feats[i][idx_n], feats[i][idx_a], pairs, mode, delta=delta, seed=seed)
        xs_all.append(sup)
        ys_all.append(lab)

    if norm_paths:
        nfeat = extract(model, norm_paths, res)
        nfeat = emb_avg(nfeat.cuda(), grid, k=3).cpu().numpy()
        rng = np.random.default_rng(seed)
        for i in range(len(norm_paths)):
            pick = rng.permutation(nfeat.shape[1])[:norm_per_img]
            xs_all.append(nfeat[i][pick])
            ys_all.append(np.zeros(len(pick), dtype=np.float32))

    if not xs_all:
        return np.zeros((0, feats.shape[-1])), np.zeros((0,))
    return np.concatenate(xs_all), np.concatenate(ys_all).astype(np.float32)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--source", default="pcb1,pcb2,pcb3,pcb4")
    ap.add_argument("--target", default="capsules,candle,cashew,macaroni1")
    ap.add_argument("--arms", default="v7,v5,v5line,v5shuffle")
    ap.add_argument("--model", default="vit_small_patch14_dinov2.lvd142m")
    ap.add_argument("--resolution", type=int, default=448)
    ap.add_argument("--coreset", type=float, default=0.01)
    ap.add_argument("--max-source", type=int, default=60, help="normal images used to mine anchors")
    ap.add_argument("--max-anom", type=int, default=80, help="anomalous source images")
    ap.add_argument("--max-pairs", type=int, default=30)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--delta", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-test", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    recs = load_index(args.index)
    src_cats = [c.strip() for c in args.source.split(",")]
    tgt_cats = [c.strip() for c in args.target.split(",")]
    grid = grid_for(args.resolution)

    # ---- source: memory from half the normals, anchors from the rest + anomalies
    src_normals = [r for r in recs if r["category"] in src_cats and r["split"] == "train"]
    src_anoms = [r for r in recs if r["category"] in src_cats and r["split"] == "test" and r["label"] == 1]
    rng = np.random.default_rng(args.seed)
    norm_idx = rng.permutation(len(src_normals))
    half = len(norm_idx) // 2
    mem_paths = [src_normals[i]["path"] for i in norm_idx[:half]][:400]
    anchor_normals = [src_normals[i] for i in norm_idx[half:]][: args.max_source]
    anom_sel = [src_anoms[i] for i in rng.permutation(len(src_anoms))[: args.max_anom]]
    print(f"source: memory {len(mem_paths)} | anchor normals {len(anchor_normals)} | "
          f"anomalies {len(anom_sel)}")

    t0 = time.time()
    model = load_model(args.model, args.resolution)
    memory = memory_from(model, mem_paths, args.resolution, args.coreset, args.seed)
    print(f"source memory {tuple(memory.shape)} ({time.time() - t0:.1f}s)")

    norm_paths = [r["path"] for r in anchor_normals]
    anom_paths = [r["path"] for r in anom_sel]
    anom_masks = [load_mask(r["mask"], args.resolution) for r in anom_sel]
    print(f"mining anchors on {len(anom_paths)} anomalous + {len(norm_paths)} normal source images")

    # ---- target features are extracted ONCE and reused by every arm
    tgt = {}
    for cat in tgt_cats:
        test = [r for r in recs if r["category"] == cat and r["split"] == "test"]
        if args.max_test:
            test = test[: args.max_test]
        tgt[cat] = dict(
            paths=[r["path"] for r in test],
            masks=np.stack([load_mask(r["mask"], args.resolution) for r in test]),
            labels=np.array([r["label"] for r in test]),
        )

    rows = []
    for arm in [a.strip() for a in args.arms.split(",")]:
        mode = ARM_MODE[arm]
        t0 = time.time()
        X, y = collect_supports(model, anom_paths, anom_masks, norm_paths, args.resolution,
                                memory, mode, grid, args.delta, args.seed,
                                max_pairs=args.max_pairs)
        if len(X) < 100:
            print(f"{arm}: too few supports ({len(X)}), skip")
            continue
        perm = np.random.default_rng(args.seed).permutation(len(X))
        n_val = max(200, int(0.1 * len(X)))
        val = (X[perm[:n_val]], y[perm[:n_val]])
        train = perm[n_val:]

        f = train_predictor(X[train], y[train], dim=X.shape[1], epochs=args.epochs,
                            seed=args.seed, val=val)
        for cat, d in tgt.items():
            feats = extract(model, d["paths"], args.resolution)
            prob = predict(f, feats.reshape(-1, feats.shape[-1]).numpy())
            maps = prob.reshape(len(d["paths"]), grid[0], grid[1])
            maps_px = torch.nn.functional.interpolate(
                torch.from_numpy(maps).unsqueeze(1), size=(args.resolution, args.resolution),
                mode="bilinear", align_corners=False).squeeze(1).numpy()

            y_pix = d["masks"].reshape(-1).astype(bool)
            s_pix = maps_px.reshape(-1)
            img = maps_px.reshape(len(d["paths"]), -1).max(1)
            row = {
                "arm": arm, "mode": mode, "target": cat,
                "supports": int(len(X)), "support_loss_ratio": round(float(y.mean()), 4),
                "pixel_auroc": round(roc_auc(y_pix, s_pix), 4),
                "pixel_ap": round(average_precision(y_pix, s_pix), 4),
                "image_auroc": round(roc_auc(d["labels"], img), 4),
                "test_images": len(d["paths"]),
            }
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False))
        print(f"  [{arm}] supports={len(X)} done in {time.time() - t0:.1f}s")

    print("\n=== C1 summary (zero-reference target, source-trained f) ===")
    for r in rows:
        print(f"{r['arm']:10s} {r['target']:12s} pixelAUC={r['pixel_auroc']:.3f} "
              f"pixelAP={r['pixel_ap']:.3f} imgAUC={r['image_auroc']:.3f}")
    if rows:
        arms = sorted({r["arm"] for r in rows})
        for a in arms:
            sub = [r for r in rows if r["arm"] == a]
            print(f"{a:10s} mean pixelAUC={np.mean([r['pixel_auroc'] for r in sub]):.4f} "
                  f"mean imgAUC={np.mean([r['image_auroc'] for r in sub]):.4f}")

    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"args": vars(args), "rows": rows}, indent=1, ensure_ascii=False),
                     encoding="utf-8")
        print(f"saved -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
