"""Run the frozen-feature baseline on one VisA category and report pixel metrics.

Usage:
    python scripts/run_baseline.py --index data/index/visa_1cls.json --category capsules
    python scripts/run_baseline.py ... --max-train 20 --max-test 10   # smoke run

What it prints is the row that goes into the paper's main table. Every later
variant must differ from this only in the stage it studies.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.index import load_index  # noqa: E402
from src.metrics import average_precision, aupro, roc_auc  # noqa: E402
from src.score import build_memory, emb_avg, normalize_maps, score_patches, to_score_map  # noqa: E402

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
        feats = model.forward_features(x)[:, 1:, :]  # drop cls token
        out.append(feats.cpu())
    return torch.cat(out, dim=0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--category", default="capsules")
    ap.add_argument("--model", default="vit_small_patch14_dinov2.lvd142m")
    ap.add_argument("--resolution", type=int, default=448)
    ap.add_argument("--coreset", type=float, default=0.01)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-test", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    recs = [r for r in load_index(args.index) if r["category"] == args.category]
    train = [r["path"] for r in recs if r["split"] == "train"]
    test = [r for r in recs if r["split"] == "test"]
    if args.max_train:
        train = train[: args.max_train]
    if args.max_test:
        test = test[: args.max_test]
    if not train or not test:
        raise SystemExit(f"empty split for {args.category}: {len(train)} train / {len(test)} test")
    print(f"category={args.category} train={len(train)} test={len(test)}")

    import timm

    t0 = time.time()
    model = timm.create_model(args.model, pretrained=True, num_classes=0,
                              img_size=args.resolution, dynamic_img_size=True)
    model.eval().cuda()
    grid = (args.resolution // PATCH, args.resolution // PATCH)
    print(f"model ready in {time.time() - t0:.1f}s, grid {grid}")

    t0 = time.time()
    train_feats = extract(model, train, args.resolution)
    train_feats = emb_avg(train_feats.cuda(), grid, k=3).cpu()
    memory = build_memory(train_feats, ratio=args.coreset, seed=0).cuda()
    print(f"train features {tuple(train_feats.shape)} -> memory {tuple(memory.shape)} "
          f"({time.time() - t0:.1f}s)")

    t0 = time.time()
    test_feats = extract(model, [r["path"] for r in test], args.resolution)
    test_feats = emb_avg(test_feats.cuda(), grid, k=3)
    dists = score_patches(test_feats, memory)
    maps = normalize_maps(to_score_map(dists, grid, (args.resolution, args.resolution))).cpu().numpy()
    print(f"scored {len(test)} images in {time.time() - t0:.1f}s")

    masks = np.stack([load_mask(r["mask"], args.resolution) for r in test])
    y = masks.reshape(-1).astype(bool)
    s = maps.reshape(-1)
    res = {
        "variant": "v0_reference",
        "category": args.category,
        "train_images": len(train),
        "test_images": len(test),
        "memory_patches": int(memory.shape[0]),
        "pixel_auroc": roc_auc(y, s),
        "pixel_ap": average_precision(y, s),
        "image_auroc": roc_auc(np.array([r["label"] for r in test]),
                               maps.reshape(len(test), -1).max(1)),
    }
    if len(test) <= 40:  # AUPRO is O(pixels * thresholds); keep it for real runs only
        res["aupro"] = aupro([m.astype(bool) for m in masks], list(maps))
    for k, v in res.items():
        print(f"  {k:14s} {v}")
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(f"saved -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
