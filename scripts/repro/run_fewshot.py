"""Few-shot base check: how good is the frozen-feature memory when the target
category is allowed K normal images?

The cross-category run (`run_cross_category.py`) showed that with zero target
images the image-level ranking is at or below chance. This script answers the
next question: with K in {1, 2, 4} target-category normal images, does the base
detector become strong enough to carry the method on top of it?

The K images are drawn from the target category's *train* split, which is the
standard few-shot protocol (and is never used for threshold tuning on test).

Usage:
    python scripts/run_fewshot.py --index data/index/visa_1cls.json \
        --categories capsules,candle --shot 1 --out runs/base/fewshot_k1.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.backbone import extract, load_mask, load_model, memory_from, score_maps  # noqa: E402
from src.index import load_index  # noqa: E402
from src.metrics import average_precision, roc_auc  # noqa: E402


def best_f1(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Best image-level F1 over thresholds, plus the threshold that achieves it."""
    order = np.argsort(-scores)
    s, y = scores[order], labels[order]
    tp = np.cumsum(y == 1)
    fp = np.cumsum(y == 0)
    f1 = 2 * tp / np.maximum(2 * tp + fp + (y.sum() - tp), 1e-9)
    k = int(np.argmax(f1))
    return float(f1[k]), float(s[k])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--categories", required=True)
    ap.add_argument("--shot", type=int, default=1)
    ap.add_argument("--source", default="", help="optional extra source pool, e.g. pcb1,pcb2")
    ap.add_argument("--no-source", action="store_true")
    ap.add_argument("--model", default="vit_small_patch14_dinov2.lvd142m")
    ap.add_argument("--resolution", type=int, default=448)
    ap.add_argument("--coreset", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-test", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    recs = load_index(args.index)
    cats = [c.strip() for c in args.categories.split(",") if c.strip()]
    model = load_model(args.model, args.resolution)

    source_memory = None
    if args.source and not args.no_source:
        pool = [r["path"] for r in recs
                if r["category"] in [c.strip() for c in args.source.split(",")] and r["split"] == "train"]
        t0 = time.time()
        source_memory = memory_from(model, pool, args.resolution, args.coreset, args.seed)
        print(f"source memory {tuple(source_memory.shape)} from {len(pool)} imgs ({time.time() - t0:.1f}s)")

    rows = []
    for cat in cats:
        train = [r["path"] for r in recs if r["category"] == cat and r["split"] == "train"]
        test = [r for r in recs if r["category"] == cat and r["split"] == "test"]
        if args.max_test:
            test = test[: args.max_test]
        rng = np.random.default_rng(args.seed)
        k = min(args.shot, len(train))
        shot_paths = [train[i] for i in rng.permutation(len(train))[:k]]

        t0 = time.time()
        shot_feats = memory_from(model, shot_paths, args.resolution, ratio=1.0, seed=args.seed)
        memory = shot_feats if source_memory is None else torch.cat([source_memory, shot_feats], dim=0)
        maps = score_maps(model, [r["path"] for r in test], args.resolution, memory).numpy()
        masks = np.stack([load_mask(r["mask"], args.resolution) for r in test])
        labels = np.array([r["label"] for r in test])

        y = masks.reshape(-1).astype(bool)
        s = maps.reshape(-1)
        img = maps.reshape(len(test), -1).max(1)
        f1, _ = best_f1(img, labels)
        row = {
            "variant": "v0_fewshot_base",
            "category": cat, "shot": k,
            "source_pool": args.source or None,
            "memory_patches": int(memory.shape[0]),
            "test_images": len(test), "test_anomalies": int(labels.sum()),
            "pixel_auroc": round(roc_auc(y, s), 4),
            "pixel_ap": round(average_precision(y, s), 4),
            "image_auroc": round(roc_auc(labels, img), 4),
            "image_best_f1": round(f1, 4),
            "seconds": round(time.time() - t0, 1),
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))

    print(f"\n=== few-shot base, K={args.shot}, source={args.source or 'none'} ===")
    for r in rows:
        print(f"{r['category']:12s} imgAUC={r['image_auroc']:.3f} F1={r['image_best_f1']:.3f} "
              f"pixelAUC={r['pixel_auroc']:.3f} pixelAP={r['pixel_ap']:.3f}")
    mean_auc = float(np.mean([r["image_auroc"] for r in rows]))
    print(f"mean image AUROC = {mean_auc:.3f}")

    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"args": vars(args), "rows": rows,
                                 "mean_image_auroc": round(mean_auc, 4)},
                                indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"saved -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
