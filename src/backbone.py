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


class _PatchOnly(torch.nn.Module):
    """Keep only the patch tokens, whatever prefix tokens the backbone prepends.

    Register-augmented ViTs add 4 registers next to the CLS token, so a hard-coded
    ``[:, 1:, :]`` would silently feed 4 register vectors into the memory bank.
    """

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        f = self.net.forward_features(x)
        h = x.shape[-2] // PATCH
        w = x.shape[-1] // PATCH
        return f[:, -(h * w):, :]


def _load_local_weights(name: str, path: Path, resolution: int):
    """Any timm DINOv2 checkpoint from a local safetensors file.

    The HF cache is not writable inside this sandbox, so weights are fetched once
    with scripts/repro/fetch_range.py and the position table is interpolated from
    the checkpoint's native grid to the working resolution here.
    """
    import timm
    from safetensors.torch import load_file

    net = timm.create_model(name, pretrained=False, num_classes=0,
                            img_size=resolution, dynamic_img_size=True)
    raw = load_file(str(path))

    def _interp(pe: torch.Tensor) -> torch.Tensor:
        n = pe.shape[1]
        side = int(round(n ** 0.5))
        prefix = n - side * side
        tgt = resolution // PATCH
        if side == tgt:
            return pe
        grid = pe[:, prefix:].reshape(1, side, side, -1).permute(0, 3, 1, 2)
        grid = torch.nn.functional.interpolate(grid, size=(tgt, tgt), mode="bicubic",
                                               align_corners=False)
        grid = grid.permute(0, 2, 3, 1).reshape(1, tgt * tgt, -1)
        return torch.cat([pe[:, :prefix], grid], 1)

    if "pos_embed" in raw:  # timm layout
        sd = dict(raw)
        sd["pos_embed"] = _interp(sd["pos_embed"])
    elif "embeddings.position_embeddings" in raw:  # HF transformers layout
        raise RuntimeError(
            "HF-layout DINOv2 checkpoint: the local giant uses SwiGLU FFN + LayerScale "
            "(use_swiglu_ffn=true), which timm's plain ViT cannot load. Fetch the "
            "timm-format weights (timm/vit_giant_patch14_dinov2.lvd142m) instead."
        )
    else:
        raise RuntimeError("unrecognized local checkpoint layout")

    model_keys = set(net.state_dict().keys())
    sd = {k: v for k, v in sd.items() if k in model_keys}
    missing, unexpected = net.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"weight mismatch: missing={sorted(missing)[:3]} unexpected={sorted(unexpected)[:3]}")
    return net


_LOCAL: tuple[tuple[str, str], ...] = (
    ("reg4_dinov2", "regbase.safetensors"),
    ("vit_giant_patch14_dinov2", "giant_timm.safetensors"),
)


def load_model(name: str, resolution: int):
    import timm

    tools = Path(__file__).resolve().parents[1] / "data" / "tools"
    for marker, fname in _LOCAL:
        local = tools / fname
        if marker in name and local.exists():
            model = _PatchOnly(_load_local_weights(name, local, resolution))
            model.eval().cuda()
            return model
    model = timm.create_model(name, pretrained=True, num_classes=0,
                              img_size=resolution, dynamic_img_size=True)
    model.eval().cuda()
    return _PatchOnly(model)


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
        out.append(model.forward_features(x).cpu())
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
