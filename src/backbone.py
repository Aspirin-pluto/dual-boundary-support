"""One place that turns images into anomaly score maps.

Every experiment in this repo shares the same frozen backbone + memory bank; what
changes between variants is *what goes into the memory* and *how the two sides are
synthesised*. Keeping extraction here means a new variant cannot silently change
the feature pipeline and get a free win.

Backbone: timm vision transformer, patch tokens only (CLS dropped).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.score import build_memory, emb_avg, score_patches, to_score_map

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PATCH = 14

__all__ = ["load_model", "grid_for", "load_image", "load_mask", "extract",
           "memory_from", "score_maps", "visa_source_pool"]


def load_model(name: str, resolution: int):
    import timm

    model = timm.create_model(name, pretrained=True, num_classes=0,
                              img_size=resolution, dynamic_img_size=True)
    model.eval().cuda()
    return model


def grid_for(resolution: int) -> tuple[int, int]:
    return (resolution // PATCH, resolution // PATCH)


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
def extract(model, paths: list[str], resolution: int, batch: int | None = None) -> torch.Tensor:
    if batch is None:
        batch = int(__import__("os").environ.get("DBS_BATCH", "8"))
    out = []
    for start in range(0, len(paths), batch):
        chunk = paths[start : start + batch]
        x = torch.stack([load_image(p, resolution) for p in chunk]).cuda()
        out.append(model.forward_features(x)[:, 1:, :].cpu())
    return torch.cat(out, dim=0)


def memory_from(model, paths: list[str], resolution: int, ratio: float, seed: int = 0):
    """Patch features -> smoothed -> random coreset, on the GPU."""
    if not paths:
        return None
    feats = extract(model, paths, resolution)
    feats = emb_avg(feats.cuda(), grid_for(resolution), k=3).cpu()
    return build_memory(feats, ratio=ratio, seed=seed).cuda()


def score_maps(model, paths: list[str], resolution: int, memory) -> torch.Tensor:
    """(N, H, W) distance-to-memory maps at pixel resolution."""
    feats = extract(model, paths, resolution)
    feats = emb_avg(feats.cuda(), grid_for(resolution), k=3)
    dists = score_patches(feats, memory)
    return to_score_map(dists, grid_for(resolution), (resolution, resolution)).cpu()


def visa_source_pool(categories: list[str]) -> list[str]:
    """Convenience: the usual source pool for cross-category runs."""
    return [c.strip() for c in categories if c.strip()]
