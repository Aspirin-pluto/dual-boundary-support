"""P2 -- re-score the same predictors on the metric the audit actually asks for.

Everything so far was judged by image AUROC, where a training-free memory bank wins
by construction (0.80 vs 0.73). The audit's main criterion is different: how well is
the *boundary* of a defect localised, and does the score separate normal from
abnormal on the pixels that sit on that boundary.

Three scorers, identical target sets, identical 1-shot budget:

    memory   kNN distance to the single target normal image (no training)
    f        v7 direct-anchor supports, source pcb1-4, 12 epochs
    fusion   per-class rank-average of the two

Metrics per target class:

    pixel AP / AUROC          -- the old yardstick, for continuity
    band AP / band AUROC      -- restricted to pixels within `--band` px of the GT edge
    image AUROC by size bin   -- area-stratified, as required by the |rho|=0.77 confound

Usage:
    python scripts/run_p2.py --index data/index/visa_1cls.json \
        --target capsules,candle,cashew,macaroni1 --out runs/p2/p2_metric.json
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
from src.score import emb_avg, score_patches  # noqa: E402


def _safe(v):
    v = float(v)
    return v if np.isfinite(v) else float("nan")


# --------------------------------------------------------------------------- #
# morphology without scipy
# --------------------------------------------------------------------------- #
def _shift_min(a, r):
    out = a
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy == 0 and dx == 0:
                continue
            out = np.minimum(out, np.roll(np.roll(a, dy, 0), dx, 1))
    return out


def _shift_max(a, r):
    out = a
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy == 0 and dx == 0:
                continue
            out = np.maximum(out, np.roll(np.roll(a, dy, 0), dx, 1))
    return out


def edge_band(mask: np.ndarray, r_px: int = 2, patch: int = 14) -> np.ndarray:
    """Pixels within `r_px` of the boundary of a binary mask (H x W).

    Done at patch resolution because a 448x448 erosion with a 33x33 structuring
    element costs minutes per image and the score map has no detail below one patch
    anyway (patch = `patch` px).
    """
    h, w = mask.shape
    g = max(1, h // patch)
    m = mask[: g * patch, : g * patch].reshape(g, patch, g, patch).mean(axis=(1, 3)) > 0.5
    eroded = _shift_min(m.astype(np.float32), 1) > 0.5
    edges = m & ~eroded
    s = max(1, int(round(r_px / patch)))
    band_g = _shift_max(edges.astype(np.float32), s) > 0.5
    band = np.repeat(np.repeat(band_g, patch, 0), patch, 1)
    out = np.zeros((h, w), bool)
    out[: band.shape[0], : band.shape[1]] = band
    return out


def rank01(v: np.ndarray) -> np.ndarray:
    order = np.argsort(v, kind="stable")
    out = np.empty(len(v), np.float32)
    out[order] = np.linspace(0, 1, len(v), dtype=np.float32)
    return out


def metrics_block(s_pix, y_pix, masks, labels, band_r, patch=14):
    band = np.concatenate([edge_band(m, band_r, patch).ravel() for m in masks])
    y_band, s_band = y_pix[band], s_pix[band]
    img = s_pix.reshape(len(labels), -1).max(1)
    out = {
        "pixel_ap": _safe(average_precision(y_pix, s_pix)),
        "pixel_auroc": _safe(roc_auc(y_pix, s_pix)),
        "band_ap": _safe(average_precision(y_band, s_band)),
        "band_auroc": _safe(roc_auc(y_band, s_band)),
        "image_auroc": _safe(roc_auc(labels, img)),
        "band_frac": float(band.mean()),
    }
    # area-stratified image AUROC
    areas = masks.reshape(len(labels), -1).sum(1)
    abn = labels >= 0.5
    if abn.sum() >= 6:
        qs = np.quantile(areas[abn], [1 / 3, 2 / 3])
        bins = np.digitize(areas, qs)
        for b in range(3):
            sel = (bins == b)
            if sel.sum() >= 3 and labels[sel].min() < 0.5 and labels[sel].max() >= 0.5:
                out[f"img_auroc_bin{b}"] = _safe(roc_auc(labels[sel], img[sel]))
    return out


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
    ap.add_argument("--band", type=int, default=2, help="band radius in pixels")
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
    print(f"source ready {feats_a.shape} ({time.time() - t0:.1f}s)", flush=True)

    tgt, shot_paths = {}, {}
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
        shot_paths[cat] = [r["path"] for r in shots]
        print(f"target {cat}: {tgt[cat]['feats'].shape[0]} test ({time.time() - t0:.1f}s)", flush=True)

    X7, y7 = c1b.direct_supports(feats_a, masks_a, feats_n, scores, grid, args.max_pairs, args.seed)
    X7, y7 = c1b.add_shot(X7, y7, tgt, args.shot_patches, args.seed)
    print(f"v7 supports {len(X7)}", flush=True)
    pm = np.random.default_rng(args.seed).permutation(len(X7))
    n_val = max(256, int(0.1 * len(X7)))
    f = train_predictor(X7[pm[n_val:]], y7[pm[n_val:]], dim=X7.shape[1], epochs=args.epochs,
                        seed=args.seed, val=(X7[pm[:n_val]], y7[pm[:n_val]]))

    rows = []
    for cat in tgt_cats:
        d = tgt[cat]
        tf = d["feats"]
        flat = tf.reshape(-1, tf.shape[-1])

        p_f = predict(f, flat).reshape(tf.shape[0], grid[0], grid[1]).astype(np.float32)
        p_f = torch.nn.functional.interpolate(
            torch.from_numpy(p_f).unsqueeze(1), size=(args.resolution, args.resolution),
            mode="bilinear", align_corners=False).squeeze(1).numpy()

        mem_t = memory_from(model, shot_paths[cat], args.resolution, 0.01, args.seed)
        with torch.no_grad():
            s_m = score_patches(torch.from_numpy(tf).cuda(), mem_t).cpu().numpy()
        if s_m.ndim == 3:  # (N, P, K) -> average over the K neighbours
            s_m = s_m.mean(-1)
        p_m = s_m.reshape(tf.shape[0], grid[0], grid[1]).astype(np.float32)
        p_m = torch.nn.functional.interpolate(
            torch.from_numpy(p_m).unsqueeze(1), size=(args.resolution, args.resolution),
            mode="bilinear", align_corners=False).squeeze(1).numpy()

        y_pix = d["masks"].reshape(-1).astype(bool)
        for name, pix in (("memory", p_m), ("f", p_f)):
            m = metrics_block(pix.reshape(-1), y_pix, d["masks"], d["labels"], args.band, args.resolution // grid[0])
            m.update({"arm": name, "target": cat})
            rows.append(m)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}),
                  flush=True)
        r_m, r_f = rank01(p_m.reshape(-1)), rank01(p_f.reshape(-1))
        for name, fused in (("fusion", 0.5 * (r_m + r_f)), ("fusion_max", np.maximum(r_m, r_f))):
            m = metrics_block(fused, y_pix, d["masks"], d["labels"], args.band, args.resolution // grid[0])
            m.update({"arm": name, "target": cat})
            rows.append(m)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}),
                  flush=True)

    print("\n=== P2 summary (mean over targets) ===")
    print(f"{'arm':8s} {'pixAP':>7s} {'pixAUC':>7s} {'bandAP':>7s} {'bandAUC':>8s} {'imgAUC':>7s}")
    for a in ("memory", "f", "fusion", "fusion_max"):
        sub = [r for r in rows if r["arm"] == a]
        print(f"{a:8s} "
              f"{np.nanmean([r['pixel_ap'] for r in sub]):7.4f} "
              f"{np.nanmean([r['pixel_auroc'] for r in sub]):7.4f} "
              f"{np.nanmean([r['band_ap'] for r in sub]):7.4f} "
              f"{np.nanmean([r['band_auroc'] for r in sub]):8.4f} "
              f"{np.nanmean([r['image_auroc'] for r in sub]):7.4f}")

    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"args": vars(args), "rows": rows}, indent=1, ensure_ascii=False),
                     encoding="utf-8")
        print(f"saved -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
