"""Offline independent replay of image AUROC and low-FPR AU-PRO (both in percent).

python checker/check.py grids.npz gt.npy results.csv

Each GT entry must be the 448 x 448 binary mask of the corresponding grid.
An empty mask means a genuinely normal image. An abnormal image lacking a
usable mask needs a distinct image label and is outside this CLI's contract.
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage


def components(gt):
    """Keep only the flattened indices of each 8-connected region."""
    out = []
    for mask in gt:
        if not mask.any():
            out.append([])
            continue
        ids, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
        loc = np.flatnonzero(ids).astype(np.int32)
        if n == 1:
            out.append([loc])
        else:
            regions = ids.ravel()[loc]
            order = regions.argsort(kind="stable")
            sizes = np.bincount(regions, minlength=n + 1)[1:]
            out.append(np.split(loc[order], np.cumsum(sizes[:-1])))
    return out


def pair_auc(scores, regions):
    positive = np.fromiter(map(bool, regions), dtype=bool)
    if positive.all() or not positive.any():
        raise ValueError("Image AUROC needs both positive and normal images.")
    ref = np.sort(np.asarray(scores)[~positive])
    pos = np.asarray(scores)[positive]
    wins = np.searchsorted(ref, pos, side="left")
    nonlosses = np.searchsorted(ref, pos, side="right")
    return 50. * (wins + nonlosses).sum() / (ref.size * pos.size)


def area(cuts, fp, region_values):
    # Each pixel votes for all thresholds at or below it. Counting votes one
    # region at a time avoids sorting foreground pixels or area weighting.
    low_to_high = np.ascontiguousarray(cuts[::-1])
    tally = np.zeros(len(cuts) + 1, dtype=np.float64)
    for v in region_values:
        bins = np.searchsorted(low_to_high, v, side="right")
        tally += np.bincount(bins, minlength=tally.size) / len(v)
    coverage = np.cumsum(tally[:0:-1]) / len(region_values)
    # Anchor the curve at (0,0), integrate up to 1% and linearly interpolate
    # the last partial interval. Equal-FPR steps have zero width.
    x = np.r_[0., fp]
    y = np.r_[0., coverage]
    top = .01
    dx = np.diff(x)
    width = np.diff(np.minimum(x, top))
    fraction = np.divide(width, dx, out=np.zeros_like(dx), where=dx > 0)
    midpoint = y[:-1] + .5 * fraction * np.diff(y)
    total = width @ midpoint + max(0., top - x[-1]) * y[-1]
    return 100. * total / top


def replay(grids, regions, batch=24):
    """Use the exact upper negative tail, keeping ties even across blocks."""
    if grids.shape != (len(regions), 32, 32):
        raise ValueError(f"Expected ({len(regions)},32,32), received {grids.shape}")
    pixels = 448 * 448
    negative_n = pixels * len(regions) - sum(r.size for rs in regions for r in rs)
    if not (0 < negative_n < pixels * len(regions)):
        raise ValueError("Both foreground and background pixels are required.")
    # The 300 requested ranks refer to the full ascending background array.
    targets = np.linspace(0., .01, 301)[1:]
    ranks = ((1. - targets) * (negative_n - 1)).astype(np.int64)
    keep = int(negative_n - ranks[-1])
    batch = min(batch, len(grids))
    # The first batch*pixels slots hold images. The last keep slots retain
    # the largest values in all images processed so far.
    work = np.full(batch * pixels + keep, -np.inf, np.float32)
    first, discarded = -np.inf, 0
    predictions, positives = [], []
    k = pixels // 100
    for offset in range(0, len(grids), batch):
        maps = grids[offset:offset + batch]
        start = (batch - len(maps)) * pixels
        for j, raw in enumerate(maps):
            dense = cv2.resize(np.asarray(raw, dtype=np.float32), (448, 448),
                               interpolation=cv2.INTER_LINEAR)
            plane = cv2.GaussianBlur(dense, (3, 3), 4.).reshape(-1)
            if not np.isfinite(plane).all():
                raise ValueError("Invalid score in upsampled map")
            # Preserve float32, argpartition order, and accumulation precision.
            selected = np.argpartition(plane, -k)[-k:]
            predictions.append(float(plane[selected].mean()))
            for loc in regions[offset + j]:
                positives.append(plane[loc])
                plane[loc] = -np.inf
            base = start + j * pixels
            work[base:base + pixels] = plane
        block = work[start:]
        pivot = len(maps) * pixels
        block.partition(pivot)
        floor = block[pivot]
        if floor > first:
            discarded = 0
        elif floor < first:
            raise ArithmeticError("Decreasing upper-tail boundary.")
        first = floor
        # Among earlier discarded values, only copies of the smallest
        # retained value can still affect the inclusive false-positive rate.
        discarded += np.count_nonzero(block[:pivot] == first)
    tail = work[-keep:]
    tail.sort()
    if not np.isfinite(tail[0]):
        raise ArithmeticError("Missing background values.")
    cuts = tail[ranks - ranks[-1]]
    counts = keep - np.searchsorted(tail, cuts, side="left")
    counts[cuts == tail[0]] += discarded
    return pair_auc(predictions, regions), area(cuts, counts / negative_n, positives)


def methods(bundle):
    l = bundle["local"]
    f = bundle["directional"]
    d = bundle["radius"]
    if any(x.dtype != np.float32 for x in (l, f, d)):
        raise TypeError("The archived local, radius, and directional grids must be float32.")
    if not ((l <= d).all() and (d <= f).all()):
        raise ValueError("Local <= radius <= directional invariant violated.")
    yield "local", l
    yield "directional", f
    yield "radius", d
    yield "local_author", bundle["local_author"]
    yield "contrast", np.minimum(f, l + (f - d))
    if "extra" in bundle:
        yield "extra", bundle["extra"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grids", type=Path)
    parser.add_argument("gt", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    gt = np.load(args.gt, mmap_mode="r", allow_pickle=False)
    if gt.ndim != 3 or gt.shape[1:] != (448, 448) or gt.dtype not in (np.uint8, np.bool_):
        raise ValueError("GT must be an N x 448 x 448 uint8 or bool array.")
    regions = components(gt)
    del gt
    with np.load(args.grids, allow_pickle=False) as bundle:
        rows = [(name, *replay(arr, regions)) for name, arr in methods(bundle)]
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        table = csv.writer(handle)
        table.writerow(("model", "image_auroc", "pro01"))
        table.writerows(rows)


if __name__ == "__main__":
    main()
