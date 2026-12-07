"""CPU-only check of the scoring math (no GPU, no images, no pretrained weights).

Run: python tests/test_score.py
If this passes, any bug left in the baseline is in the data plumbing or the GPU
call, not in the distance/threshold/metric logic.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.score import build_memory, emb_avg, normalize_maps, numpy_metrics, score_patches, to_score_map  # noqa: E402

PASSED = []


def check(name, cond, detail=""):
    if not cond:
        raise AssertionError(f"FAIL {name} {detail}")
    PASSED.append(name)


def main():
    torch.manual_seed(0)
    grid = (8, 8)
    d = 16
    p = grid[0] * grid[1]
    res = 16  # 2x2 pixels per patch

    train = torch.randn(20, p, d) * 0.3            # normal patches live near 0
    memory = build_memory(train, ratio=0.5, seed=0)

    test = torch.randn(5, p, d) * 0.3
    masks = np.zeros((5, res, res), dtype=np.uint8)
    # two images get a 2x2-patch block of clearly shifted features
    for img in (1, 3):
        test[img, 20:22, :] += 6.0                  # patches 20,21 -> row 2, cols 4,5
        test[img, 24:26, :] += 6.0
        masks[img, 4:8, 8:12] = 1

    feats = emb_avg(test, grid, k=3)
    dists = score_patches(feats, memory)
    maps = normalize_maps(to_score_map(dists, grid, (res, res))).detach().numpy()

    m = numpy_metrics(maps, masks)
    prevalence = float(masks.mean())
    check("auroc_high", m["pixel_auroc"] > 0.9, m["pixel_auroc"])
    check("ap_beats_random", m["pixel_ap"] > 5 * prevalence,
          (m["pixel_ap"], prevalence))
    check("normal_images_low", maps[0].max() < 0.6, maps[0].max())

    # a perfect scorer must give exactly 1.0 / 1.0
    perfect = masks.astype(np.float64)
    pm = numpy_metrics(perfect, masks)
    check("perfect_auroc", abs(pm["pixel_auroc"] - 1.0) < 1e-12)
    check("perfect_ap", abs(pm["pixel_ap"] - 1.0) < 1e-12)

    print(f"{len(PASSED)} PASS")
    for n in PASSED:
        print("  ok", n)


if __name__ == "__main__":
    main()
