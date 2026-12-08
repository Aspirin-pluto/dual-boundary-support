"""Strict zero-reference check: build the memory bank from OTHER categories.

Why this exists
---------------
The first probe built its memory from the target category's own normal training
images, which is "few-shot normal reference", not zero-reference. The paper's
claim is only interesting if the method works without ANY target-category image.
This script is the honest version:

    memory  <- normal train images of source categories (e.g. pcb1..pcb4)
    target  <- test images of a category that appears nowhere in memory
    scale   <- FIXED by source statistics; the target test set is never min/max
               normalised (that would leak the test distribution)

What it answers
---------------
"Does frozen DINOv2 feature memory transfer across VisA categories at all?"
If pixel AUROC here is ~0.5, the whole direction needs a different backbone or
must admit target-category normal references, and we want to know that today.

Usage
-----
    python scripts/run_cross_category.py --index data/index/visa_1cls.json \
        --source pcb1,pcb2,pcb3,pcb4 --target capsules,candle
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.index import load_index  # noqa: E402
from src.metrics import average_precision, roc_auc  # noqa: E402
from src.score import build_memory, emb_avg, score_patches, to_score_map  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PATCH = 14


def load_image(path: str, res: int) -> torch.Tensor:
    im = Image.open(path).convert("RGB").resize((res, res), Image.BICUBIC)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return torch.from_numpy(arr).permute(2, 0, 1)


def load_mask(path: str | None, res: int) -> np.ndarray:
    if not path:
        return np.zeros((res, res), dtype=np.uint8)
    m = Image.open(path).convert("L").resize((res, res), Image.NEAREST)
    return (np.asarray(m) > 0).astype(np.uint8)


@torch.no_grad()
def extract(model, paths, res, batch=8):
    out = []
    for start in range(0, len(paths), batch):
        chunk = paths[start : start + batch]
        x = torch.stack([load_image(p, res) for p in chunk]).cuda()
        feats = model.forward_features(x)[:, 1:, :]
        out.append(feats.cpu())
    return torch.cat(out, dim=0)


def score_list(model, paths, res, grid, memory):
    feats = extract(model, paths, res)
    feats = emb_avg(feats.cuda(), grid, k=3)
    dists = score_patches(feats, memory)
    return to_score_map(dists, grid, (res, res)).cpu()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--source", required=True, help="comma separated, used to build memory")
    ap.add_argument("--target", required=True, help="comma separated, evaluated zero-reference")
    ap.add_argument("--model", default="vit_small_patch14_dinov2.lvd142m")
    ap.add_argument("--resolution", type=int, default=448)
    ap.add_argument("--coreset", type=float, default=0.01)
    ap.add_argument("--max-source", type=int, default=0, help="cap source images (0 = all)")
    ap.add_argument("--max-target", type=int, default=0)
    ap.add_argument("--calib-frac", type=float, default=0.25,
                    help="fraction of SOURCE normals held out to fit the score scale")
    ap.add_argument("--norm", choices=["source", "image"], default="source",
                    help="score scale: 'source' = fixed source calibration (strict zero-ref); "
                         "'image' = per-image median/MAD residual (label-free, transductive)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    src_cats = [c.strip() for c in args.source.split(",") if c.strip()]
    tgt_cats = [c.strip() for c in args.target.split(",") if c.strip()]
    recs = load_index(args.index)

    src_train = [r["path"] for r in recs if r["category"] in src_cats and r["split"] == "train"]
    if args.max_source:
        src_train = src_train[: args.max_source]
    if len(src_train) < 10:
        raise SystemExit(f"too few source images: {len(src_train)}")
    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(len(src_train))
    n_calib = max(4, int(len(src_train) * args.calib_frac))
    calib_paths = [src_train[i] for i in idx[:n_calib]]
    fit_paths = [src_train[i] for i in idx[n_calib:]]
    print(f"source {src_cats}: {len(src_train)} normals -> fit {len(fit_paths)} / calib {len(calib_paths)}")

    import timm

    model = timm.create_model(args.model, pretrained=True, num_classes=0,
                              img_size=args.resolution, dynamic_img_size=True)
    model.eval().cuda()
    grid = (args.resolution // PATCH, args.resolution // PATCH)

    t0 = time.time()
    fit_feats = extract(model, fit_paths, args.resolution)
    fit_feats = emb_avg(fit_feats.cuda(), grid, k=3).cpu()
    memory = build_memory(fit_feats, ratio=args.coreset, seed=args.seed).cuda()
    print(f"memory {tuple(memory.shape)} in {time.time() - t0:.1f}s")

    # ---- source calibration: the ONLY scale the target ever sees -------------
    t0 = time.time()
    calib_maps = score_list(model, calib_paths, args.resolution, grid, memory)
    mu, sd = float(calib_maps.mean()), float(calib_maps.std())

    def scale(maps: torch.Tensor) -> torch.Tensor:
        """Fixed score scale. 'source': one affine fitted on source normals only.
        'image': subtract each image's own median and MAD (label-free, per image)."""
        if args.norm == "image":
            flat = maps.reshape(maps.shape[0], -1)
            med = flat.median(dim=1, keepdim=True).values
            mad = (flat - med).abs().median(dim=1, keepdim=True).values.clamp_min(1e-6)
            return ((flat - med) / mad).reshape_as(maps)
        return (maps - mu) / max(sd, 1e-6)

    calib = scale(calib_maps).reshape(-1)
    q999 = float(torch.quantile(calib, 0.999))
    print(f"source calibration [{args.norm}]: mean={float(calib.mean()):.4f} "
          f"std={float(calib.std()):.4f} q999={q999:.4f} ({time.time() - t0:.1f}s)")

    results = []
    for cat in tgt_cats:
        test = [r for r in recs if r["category"] == cat and r["split"] == "test"]
        if args.max_target:
            test = test[: args.max_target]
        if not test:
            print(f"skip {cat}: no test images")
            continue
        t0 = time.time()
        maps = score_list(model, [r["path"] for r in test], args.resolution, grid, memory)
        z = scale(maps).numpy()                             # fixed scale, no target min/max
        masks = np.stack([load_mask(r["mask"], args.resolution) for r in test])
        labels = np.array([r["label"] for r in test])
        y = masks.reshape(-1).astype(bool)
        s = z.reshape(-1)
        # image-level: max z per image; normal images in this category give FPR
        img_scores = z.reshape(len(test), -1).max(1)
        thr = q999
        row = {
            "variant": "v0_cross_category_zero_ref",
            "source": src_cats,
            "target": cat,
            "source_train_images": len(fit_paths),
            "target_images": len(test),
            "target_anomalies": int(labels.sum()),
            "memory_patches": int(memory.shape[0]),
            "calib_mean": round(mu, 4),
            "calib_std": round(sd, 4),
            "pixel_auroc": round(roc_auc(y, s), 4),
            "pixel_ap": round(average_precision(y, s), 4),
            "image_auroc": round(roc_auc(labels, img_scores), 4),
            "pixel_tpr_at_source_q999": round(float((s[y] > thr).mean()), 4),
            "image_fpr_at_source_q999": round(
                float((img_scores[labels == 0] > thr).mean()), 4) if (labels == 0).any() else None,
            "seconds": round(time.time() - t0, 1),
        }
        results.append(row)
        print(json.dumps(row, ensure_ascii=False))

    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"args": vars(args), "rows": results}, indent=1, ensure_ascii=False),
                     encoding="utf-8")
        print(f"saved -> {p}")

    print("\n=== summary (zero-reference across categories) ===")
    for r in results:
        print(f"{r['target']:12s} pixelAUC={r['pixel_auroc']:.3f} pixelAP={r['pixel_ap']:.3f} "
              f"imgAUC={r['image_auroc']:.3f} imgFPR@q999={r['image_fpr_at_source_q999']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
