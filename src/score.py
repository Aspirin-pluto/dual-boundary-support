"""Frozen-feature anomaly scoring: the baseline every variant is compared to.

This is a PatchCore-style scorer, deliberately kept small:
    patch features -> 3x3 local averaging -> memory bank (random coreset)
    -> nearest-neighbour distance = anomaly score

It is NOT a faithful PatchCore re-implementation (no greedy coreset, no
multi-layer concat). It exists so that the harness, the metrics, and the
data plumbing are proven end-to-end. When the number matters for the paper,
replace `build_memory` with a greedy k-center coreset and add layer2+layer3.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

__all__ = ["emb_avg", "build_memory", "score_patches", "to_score_map"]


def emb_avg(feats: torch.Tensor, grid: tuple[int, int], k: int = 3) -> torch.Tensor:
    """Average each patch with its (k x k) neighbours (PatchCore's local smoothing).

    feats: (B, P, D) with P = h*w; returns the same shape.
    """
    b, p, d = feats.shape
    h, w = grid
    assert p == h * w, f"grid {grid} does not match {p} patches"
    x = feats.reshape(b, h, w, d).permute(0, 3, 1, 2)  # B,D,h,w
    x = F.avg_pool2d(x, kernel_size=k, stride=1, padding=k // 2)
    return x.permute(0, 2, 3, 1).reshape(b, h * w, d)


def build_memory(feats: torch.Tensor, ratio: float = 0.01, seed: int = 0) -> torch.Tensor:
    """Random coreset over all training patches.

    feats: (N, P, D) -> (M, D) with M = max(1, int(N*P*ratio)).
    TODO(paper): replace with greedy k-center coreset for a fair PatchCore number.
    """
    flat = feats.reshape(-1, feats.shape[-1])
    n = flat.shape[0]
    m = max(1, int(n * ratio))
    if m >= n:
        return flat
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randperm(n, generator=g)[:m]
    return flat[idx]


def score_patches(
    query: torch.Tensor,
    memory: torch.Tensor,
    chunk: int = 8192,
) -> torch.Tensor:
    """Distance from every query patch to its nearest memory patch.

    query: (B, P, D), memory: (M, D) -> (B, P).
    Chunked so a 8 GB card survives a large memory bank.
    """
    b, p, d = query.shape
    q = query.reshape(-1, d)
    out = torch.empty(q.shape[0], device=q.device, dtype=q.dtype)
    for start in range(0, q.shape[0], chunk):
        block = q[start : start + chunk]
        # (chunk, M) distances; M is small after the coreset
        dist = torch.cdist(block, memory, p=2) if hasattr(torch, "cdist") else None
        if dist is None:  # very old torch fallback
            dist = (block[:, None, :] - memory[None, :, :]).pow(2).sum(-1).sqrt()
        out[start : start + chunk] = dist.min(dim=1).values
    return out.reshape(b, p)


def to_score_map(dists: torch.Tensor, grid: tuple[int, int], out_hw: tuple[int, int]) -> torch.Tensor:
    """(B, P) patch distances -> (B, H, W) pixel-level map via bilinear upsample."""
    b, p = dists.shape
    h, w = grid
    assert p == h * w, f"grid {grid} does not match {p} patches"
    x = dists.reshape(b, 1, h, w)
    x = F.interpolate(x, size=out_hw, mode="bilinear", align_corners=False)
    return x[:, 0]


def normalize_maps(maps: torch.Tensor, per_image: bool = False) -> torch.Tensor:
    """Scale maps to [0, 1].

    Default is GLOBAL min/max over the whole test set: thresholds and image-level
    AUC are meaningless if every image is rescaled by its own maximum.
    """
    if per_image:
        b = maps.shape[0]
        flat = maps.reshape(b, -1)
        lo = flat.min(dim=1, keepdim=True).values
        hi = flat.max(dim=1, keepdim=True).values
        return ((flat - lo) / (hi - lo).clamp_min(1e-12)).reshape_as(maps)
    lo = maps.min()
    hi = maps.max()
    return (maps - lo) / (hi - lo).clamp_min(1e-12)


def numpy_metrics(maps: np.ndarray, masks: np.ndarray) -> dict:
    """Pixel AUROC / AP over a whole category (normal images included)."""
    from src.metrics import average_precision, roc_auc

    y = masks.reshape(-1).astype(bool)
    s = maps.reshape(-1).astype(np.float64)
    return {
        "pixel_auroc": roc_auc(y, s),
        "pixel_ap": average_precision(y, s),
        "n_pos_pixels": int(y.sum()),
        "n_pixels": int(y.size),
    }
