"""Smoke test: images -> frozen DINOv2 patch features on GPU.

Acceptance (what you should see):
    tokens (3, 1025, 384)      # 1 cls + 32x32 patches at 448px, dim 384
    grid     32 x 32
    ms/image ~ 20-80           # depends on GPU; any finite number is fine

Why this script exists: it is the cheapest possible proof that the whole
"GPU -> pretrained model -> patch features" path works, BEFORE any experiment
code is written on top of it. If this fails, nothing downstream can work.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

MODEL = "vit_small_patch14_dinov2.lvd142m"  # timm name for DINOv2 ViT-S/14
PATCH = 14


def load_batch(paths, resolution):
    imgs = []
    for p in paths:
        im = Image.open(p).convert("RGB").resize((resolution, resolution), Image.BICUBIC)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        imgs.append(torch.from_numpy(arr).permute(2, 0, 1))
    return torch.stack(imgs), (resolution // PATCH, resolution // PATCH)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="a VisA category dir, e.g. D:/data/capsules")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--resolution", type=int, default=448)
    ap.add_argument("--model", default=MODEL)
    args = ap.parse_args(argv)

    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available -- run this inside the dbnd env with the cu126 torch")

    paths = sorted(Path(args.root).glob("Data/Images/Normal/*"))[: args.n]
    if not paths:
        raise SystemExit(f"no normal images under {args.root}/Data/Images/Normal")
    print(f"images: {len(paths)} from {paths[0].parent}")

    t0 = time.time()
    import timm

    model = timm.create_model(
        args.model,
        pretrained=True,
        num_classes=0,
        img_size=args.resolution,  # DINOv2 defaults to 518; let timm interpolate pos-emb
        dynamic_img_size=True,
    )
    model.eval().cuda()
    print(f"model loaded in {time.time() - t0:.1f}s: {args.model}")

    x, grid = load_batch(paths, args.resolution)
    x = x.cuda()
    print(f"input {tuple(x.shape)} -> patch grid {grid[0]}x{grid[1]}")

    with torch.no_grad():
        model(x[:1])  # warmup
        torch.cuda.synchronize()
        t1 = time.time()
        feats = model.forward_features(x)
        torch.cuda.synchronize()
        dt = (time.time() - t1) * 1000.0 / x.shape[0]

    print(f"tokens {tuple(feats.shape)}")
    print(f"grid     {grid[0]} x {grid[1]}")
    print(f"ms/image {dt:.1f}")
    print(f"vram     {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
