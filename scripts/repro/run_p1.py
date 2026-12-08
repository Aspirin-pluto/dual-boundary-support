"""P1: which side carries the information?

The audit's Prediction 1 says the normal side and the abnormal side each carry
information the other does not. Dropping a side entirely is untestable inside a
discriminative f (with no abnormal anchors there is no positive class at all), so
the honest version of the question is a *mix ratio* at fixed budget:

    both        400 source-normal + 892 abnormal anchors   (v7, the reference)
    abn_heavy   100 source-normal + 1192 abnormal anchors
    norm_heavy  892 source-normal + 400 abnormal anchors

Every arm also carries the same 1-shot patches (1024 normal patches from the target
class) and is padded to the SAME total support count (2316) with replacement, so a
difference cannot come from set size.

If `both` is not the best arm, the two sides are not simply complementary: the mix
of evidence matters more than the number of anchors.

Usage:
    python scripts/run_p1.py --index data/index/visa_1cls.json --out runs/p1/p1.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from run_c1b import (  # noqa: E402
    add_shot, direct_supports, feats_of, fit_eval, scores_of,
)
from src.backbone import grid_for, load_mask, load_model, memory_from  # noqa: E402
from src.index import load_index  # noqa: E402

TARGET_N = 2316  # v7's support count in C1/C1b, kept fixed across arms


def resample(X: np.ndarray, n: int, seed: int) -> np.ndarray:
    if len(X) == 0:
        return np.zeros((0, X.shape[-1] if X.ndim == 2 else 384), np.float32)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), n, replace=len(X) < n)
    return X[idx].astype(np.float32)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index/visa_1cls.json")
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
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dup-arm", action="store_true",
                    help="add abn_dup400: same 1192 abnormal slots but drawn from only 400 unique anchors")
    ap.add_argument("--only", default="", help="comma list of arms to run (default all)")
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
        shots = [r for r in recs if r["category"] == cat and r["split"] == "train" and r["label"] == 0][: args.shot]
        tgt[cat] = {
            "feats": feats_of(model, [r["path"] for r in test], args.resolution, grid),
            "masks": np.stack([load_mask(r["mask"], args.resolution) for r in test]),
            "labels": np.array([r["label"] for r in test]),
            "shot_feats": feats_of(model, [r["path"] for r in shots], args.resolution, grid),
        }
        print(f"target {cat}: {tgt[cat]['feats'].shape[0]} test", flush=True)

    X7, y7 = direct_supports(feats_a, masks_a, feats_n, scores, grid, args.max_pairs, args.seed)
    X7, y7 = add_shot(X7, y7, tgt, args.shot_patches, args.seed)
    dim = X7.shape[1]

    # shot-only block, isolated so all three arms start from the same 1-shot evidence
    Xshot, _ = add_shot(np.zeros((0, dim), np.float32), np.zeros((0,), np.float32),
                        tgt, args.shot_patches, args.seed)
    Xn, Xa = X7[y7 < 0.5], X7[y7 >= 0.5]
    mix = {
        "both": (400, 892),
        "abn_heavy": (100, 1192),
        "norm_heavy": (892, 400),
    }
    arms = {}
    for name, (n_n, n_a) in mix.items():
        Xn_s, Xa_s = resample(Xn, n_n, args.seed), resample(Xa, n_a, args.seed + 1)
        X = np.concatenate([Xshot, Xn_s, Xa_s]).astype(np.float32)
        y = np.concatenate([np.zeros(len(Xshot)), np.zeros(n_n), np.ones(n_a)]).astype(np.float32)
        arms[name] = (X, y)
        print(f"[{name}] normal={n_n} abnormal={n_a} shot={len(Xshot)} total={len(X)}", flush=True)

    if args.dup_arm:
        rng = np.random.default_rng(args.seed + 7)
        Xa400 = Xa[rng.choice(len(Xa), min(400, len(Xa)), replace=False)]
        Xn_s, Xa_s = resample(Xn, 100, args.seed), resample(Xa400, 1192, args.seed + 1)
        X = np.concatenate([Xshot, Xn_s, Xa_s]).astype(np.float32)
        y = np.concatenate([np.zeros(len(Xshot)), np.zeros(100), np.ones(1192)]).astype(np.float32)
        arms["abn_dup400"] = (X, y)
        print(f"[abn_dup400] normal=100 abnormal=1192 (from {len(Xa400)} unique) total={len(X)}", flush=True)

    if args.only:
        keep = [a.strip() for a in args.only.split(",")]
        arms = {k: v for k, v in arms.items() if k in keep}

    rows, summary = [], {}
    for arm, (X, y) in arms.items():
        t0 = time.time()
        print(f"\n[{arm}] n={len(X)} pos={int(y.sum())}", flush=True)
        f = fit_eval(arm, X, y, tgt, grid, args.resolution, args.epochs, args.seed, rows)
        del f
        summary[arm] = {"supports": int(len(X)), "pos": int(y.sum())}
        print(f"[{arm}] done ({time.time() - t0:.1f}s)", flush=True)

    print("\n=== P1 summary: does each side carry unique information? ===")
    for a in arms:
        sub = [r for r in rows if r["arm"] == a]
        m_px = float(np.nanmean([r["pixel_auroc"] for r in sub]))
        m_img = float(np.nanmean([r["image_auroc"] for r in sub]))
        summary[a].update(mean_pixel_auroc=round(m_px, 4), mean_image_auroc=round(m_img, 4))
        print(f"{a:9s} supports={len(arms[a][0]):5d} mean pixelAUC={m_px:.4f} mean imgAUC={m_img:.4f}")

    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"args": vars(args), "rows": rows, "summary": summary},
                                indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"saved -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
