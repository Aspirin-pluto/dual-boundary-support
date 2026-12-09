"""C1: matched-budget comparison of four ways to build supports for the frozen f.

    v7        direct      use the anchors themselves (no synthesis)
    v5        paired      points on the segment between a MATCHED (normal, abnormal)
                          pair, one just inside each side
    v5line    line        each anchor moves toward the opposite-class mean; same
                          count, but no pairing
    v5shuffle shuffle     v5 geometry with the partners randomly permuted

Everything else is identical across arms: backbone frozen, one MLP, one seed,
one optimiser, and exactly 2 * n_pairs supports per anomalous source image.

Protocol is 1-shot by default: each target class contributes its first K normal
*train* images as extra normal patches for f (the same for every arm), then f is
frozen and scored on that class's test split. `--shot 0` gives the zero-reference
protocol, which the audit asks for as a separate row.

Run:
    python scripts/run_c1.py --index D:/data/visa_index.json \
        --source pcb1,pcb2,pcb3,pcb4 --target capsules,candle,cashew,macaroni1 \
        --arms v7,v5,v5line,v5shuffle --shot 1
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def _git_commit() -> str:
    """A4: every run records the code version it was produced with."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parents[2], text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"

from src.backbone import extract, grid_for, load_mask, load_model, memory_from, score_maps  # noqa: E402
from src.index import load_index  # noqa: E402
from src.metrics import average_precision, roc_auc  # noqa: E402
from src.predictor import predict, train_predictor  # noqa: E402
from src.support import pair_anchors, select_anchors, synthesize  # noqa: E402

def _safe(v):
    v = float(v)
    return v if np.isfinite(v) else float("nan")


ARM_MODE = {
    "v7": ("direct", None),
    "v5": ("paired", None),
    "v5line": ("line", 0.45),
    "v5shuffle": ("shuffle", None),
    # ablations that separate "cross-class direction" from "shrinkage"
    "v7shrink": ("shrink", 0.45),
    "v5line015": ("line", 0.15),
    "v5line075": ("line", 0.75),
    "v7jitter": ("jitter", 1.0),
}


# --------------------------------------------------------------------------- #
# features (extracted once, reused by every arm)
# --------------------------------------------------------------------------- #
def feats_of(model, paths, res, grid):
    from src.score import emb_avg
    if not paths:
        return np.zeros((0, grid[0] * grid[1], 384), dtype=np.float32)
    f = extract(model, paths, res)
    f = emb_avg(f.cuda(), grid, k=3).cpu().numpy()
    return f.astype(np.float32)


def scores_of(feats, memory):
    from src.score import score_patches
    with torch.no_grad():
        s = score_patches(torch.from_numpy(feats).cuda(), memory)
    return s.cpu().numpy()


def patch_mask(mask_px: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
    h, w = grid
    ph, pw = mask_px.shape[0] // h, mask_px.shape[1] // w
    m = mask_px[: h * ph, : w * pw].reshape(h, ph, w, pw).mean(axis=(1, 3))
    return (m > 0.5).reshape(-1)


def coords(grid: tuple[int, int]) -> np.ndarray:
    ys, xs = np.mgrid[0 : grid[0], 0 : grid[1]]
    return np.stack([ys.ravel() / max(grid[0] - 1, 1), xs.ravel() / max(grid[1] - 1, 1)], axis=1)


# --------------------------------------------------------------------------- #
# support construction (the only thing the arms change)
# --------------------------------------------------------------------------- #
def build_supports(feats_a, masks_a, feats_n, mode, grid, delta, seed,
                   max_pairs=30, norm_per_img=10, alpha=None):
    xy = coords(grid)
    xs_all, ys_all = [], []
    for i in range(feats_a.shape[0]):
        s = SCORES[i]
        gt = patch_mask(masks_a[i], grid)
        idx_n, idx_a = select_anchors(s, gt, max_abn=max_pairs)
        if idx_n.size == 0 or idx_a.size == 0:
            continue
        pairs = pair_anchors(feats_a[i][idx_n], feats_a[i][idx_a], xy[idx_n], xy[idx_a],
                             shuffle_seed=seed if mode == "shuffle" else None)
        if len(pairs) == 0:
            continue
        sup, lab = synthesize(feats_a[i][idx_n], feats_a[i][idx_a], pairs, mode,
                              delta=delta, seed=seed, alpha=alpha)
        xs_all.append(sup)
        ys_all.append(lab)

    rng = np.random.default_rng(seed)
    if feats_n.shape[0]:
        for i in range(feats_n.shape[0]):
            pick = rng.permutation(feats_n.shape[1])[:norm_per_img]
            xs_all.append(feats_n[i][pick])
            ys_all.append(np.zeros(len(pick), dtype=np.float32))

    if not xs_all:
        return np.zeros((0, feats_a.shape[-1]), np.float32), np.zeros((0,), np.float32)
    return (np.concatenate(xs_all).astype(np.float32),
            np.concatenate(ys_all).astype(np.float32))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--source", default="pcb1,pcb2,pcb3,pcb4")
    ap.add_argument("--target", default="capsules,candle,cashew,macaroni1")
    ap.add_argument("--arms", default="v7,v5,v5line,v5shuffle")
    ap.add_argument("--model", default="vit_small_patch14_dinov2.lvd142m")
    ap.add_argument("--resolution", type=int, default=448)
    ap.add_argument("--coreset", type=float, default=0.01)
    ap.add_argument("--max-source", type=int, default=40)
    ap.add_argument("--max-anom", type=int, default=60)
    ap.add_argument("--max-pairs", type=int, default=30)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--delta", type=float, default=0.10)
    ap.add_argument("--shot", type=int, default=1, help="normal target images used as extra patches; 0 = zero-reference")
    ap.add_argument("--shot-patches", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-test", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    global SCORES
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
    print(f"source: memory {len(mem_paths)} | anchor normals {len(anchor_normals)} | anomalies {len(anom_sel)}")

    t0 = time.time()
    model = load_model(args.model, args.resolution)
    memory = memory_from(model, mem_paths, args.resolution, args.coreset, args.seed)
    print(f"source memory {tuple(memory.shape)} ({time.time() - t0:.1f}s)")

    # ---- source features, extracted once -----------------------------------
    t0 = time.time()
    feats_a = feats_of(model, [r["path"] for r in anom_sel], args.resolution, grid)
    masks_a = [load_mask(r["mask"], args.resolution) for r in anom_sel]
    feats_n = feats_of(model, [r["path"] for r in anchor_normals], args.resolution, grid)
    SCORES = scores_of(feats_a, memory)
    print(f"source features {feats_a.shape} + {feats_n.shape} ({time.time() - t0:.1f}s)")

    # ---- target features, extracted once -----------------------------------
    tgt = {}
    for cat in tgt_cats:
        test = [r for r in recs if r["category"] == cat and r["split"] == "test"]
        if args.max_test:
            test = test[: args.max_test]
        shots = [r for r in recs if r["category"] == cat and r["split"] == "train" and r["label"] == 0][: args.shot]
        t0 = time.time()
        tf = feats_of(model, [r["path"] for r in test], args.resolution, grid)
        sf = feats_of(model, [r["path"] for r in shots], args.resolution, grid) if shots else np.zeros((0, grid[0] * grid[1], feats_a.shape[-1]), np.float32)
        tgt[cat] = {
            "feats": tf,
            "masks": np.stack([load_mask(r["mask"], args.resolution) for r in test]),
            "labels": np.array([r["label"] for r in test]),
            "shot_feats": sf,
        }
        print(f"target {cat}: {tf.shape[0]} test + {sf.shape[0]} shot ({time.time() - t0:.1f}s)")

    rows, summary = [], {}
    for arm in [a.strip() for a in args.arms.split(",")]:
        mode, alpha = ARM_MODE[arm]
        t0 = time.time()
        X, y = build_supports(feats_a, masks_a, feats_n, mode, grid, args.delta, args.seed,
                              max_pairs=args.max_pairs, alpha=alpha)

        # 1-shot: the SAME normal patches are appended to every arm
        if args.shot and any(d["shot_feats"].shape[0] for d in tgt.values()):
            extra = []
            for cat, d in tgt.items():
                sf = d["shot_feats"]
                if sf.shape[0]:
                    flat = sf.reshape(-1, sf.shape[-1])
                    idx = np.random.default_rng(args.seed).permutation(flat.shape[0])[: args.shot_patches]
                    extra.append(flat[idx])
            if extra:
                X = np.concatenate([X] + extra).astype(np.float32)
                y = np.concatenate([y, np.zeros(sum(e.shape[0] for e in extra), np.float32)])

        if len(X) < 200:
            print(f"{arm}: too few supports ({len(X)}), skip")
            continue
        pm = np.random.default_rng(args.seed).permutation(len(X))
        n_val = max(256, int(0.1 * len(X)))
        val = (X[pm[:n_val]], y[pm[:n_val]])
        train = pm[n_val:]

        f = train_predictor(X[train], y[train], dim=X.shape[1], epochs=args.epochs,
                            seed=args.seed, val=val)
        for cat, d in tgt.items():
            tf = d["feats"]
            prob = predict(f, tf.reshape(-1, tf.shape[-1]))
            maps = prob.reshape(tf.shape[0], grid[0], grid[1]).astype(np.float32)
            maps_px = torch.nn.functional.interpolate(
                torch.from_numpy(maps).unsqueeze(1), size=(args.resolution, args.resolution),
                mode="bilinear", align_corners=False).squeeze(1).numpy()

            y_pix = d["masks"].reshape(-1).astype(bool)
            s_pix = maps_px.reshape(-1)
            img = maps_px.reshape(maps_px.shape[0], -1).max(1)
            row = {
                "arm": arm, "mode": mode, "target": cat,
                "supports": int(len(X)), "pos_ratio": round(float(y.mean()), 4),
                "pixel_auroc": round(_safe(roc_auc(y_pix, s_pix)), 4),
                "pixel_ap": round(_safe(average_precision(y_pix, s_pix)), 4),
                "image_auroc": round(_safe(roc_auc(d["labels"], img)), 4),
                "test_images": int(len(d["labels"])),
            }
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False))
        print(f"  [{arm}] supports={len(X)} ({time.time() - t0:.1f}s)")
        summary[arm] = dict(supports=int(len(X)))

    print("\n=== C1 summary (1-shot target, source-trained f) ===")
    for a in dict.fromkeys(r["arm"] for r in rows):
        sub = [r for r in rows if r["arm"] == a]
        m_px = float(np.nanmean([r["pixel_auroc"] for r in sub]))
        m_img = float(np.nanmean([r["image_auroc"] for r in sub]))
        summary[a].update(mean_pixel_auroc=round(m_px, 4), mean_image_auroc=round(m_img, 4))
        print(f"{a:10s} supports={summary[a]['supports']:6d} mean pixelAUC={m_px:.4f} mean imgAUC={m_img:.4f}")

    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"args": vars(args), "rows": rows, "summary": summary,
                                 "commit": _git_commit(),
                                 "finished_at": datetime.now().isoformat(timespec="seconds")},
                                indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"saved -> {p}")
    return 0


SCORES = None

if __name__ == "__main__":
    raise SystemExit(main())

