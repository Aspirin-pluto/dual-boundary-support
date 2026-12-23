"""Evaluate five sealed 1-shot runs for one product on the 448 x 448 grid.

Run in the job directory containing bb_scores64.npy, bb_maps.npy and truth.npz.
The caller must finish sealing the predictions before supplying the labels.
"""

import json
import tempfile
from pathlib import Path

import numpy as np
from scipy.ndimage import label
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score

CONNECTIVITY = np.ones((3, 3), dtype=np.uint8)
LIMIT = 0.30
CHUNK = 65536


def pixel_metrics(maps, masks, workdir):
    """Exact pixel AUROC and normalized AU-PRO for one reference, in [0, 1].

    Each positive pixel contributes a step to the curve, weighted equally
    for AUROC or by inverse component area for PRO. Against B backgrounds,
    let g score higher than this pixel and e tie. In FP-count coordinates
    its step is a linear ramp on [g, g+e], vertical if e=0. For a cutoff c,
    its integrated area is d - w + w*w/(2*e), where d=max(c-g,0) and
    w=min(e,d). Thus a cutoff inside a tie is interpolated exactly.
    """
    npos = np.count_nonzero(masks)
    nneg = masks.size - npos
    if not npos or not nneg:
        raise ValueError("Pixel metrics require both foreground and background")
    # Only a disk-backed vector of negative scores is sorted, in place.
    # Masking and component labeling use a single image at a time.
    with tempfile.TemporaryFile(dir=workdir) as tmp:
        bg = np.memmap(tmp, mode="w+", dtype=maps.dtype, shape=(nneg,))
        offset = 0
        for pred, mask in zip(maps, masks):
            if not np.isfinite(pred).all():
                raise ValueError("Non-finite map score")
            values = pred[mask == 0]
            bg[offset:offset + values.size] = values
            offset += values.size
        if offset != nneg:
            raise ValueError("Wrong number of background pixels")
        bg.sort(kind="quicksort")
        pairs = 0
        regions = 0
        area = 0.0
        cutoff = LIMIT * nneg
        for pred, mask in zip(maps, masks):
            if not mask.any():
                continue
            components, count = label(mask, structure=CONNECTIVITY)
            regions += count
            sizes = np.bincount(components.ravel())
            foreground = np.flatnonzero(mask)
            for start in range(0, foreground.size, CHUNK):
                idx = foreground[start:start + CHUNK]
                vals = pred.ravel()[idx]
                left = np.searchsorted(bg, vals, side="left")
                right = np.searchsorted(bg, vals, side="right")
                # Twice the Mann-Whitney numerator, half credit on ties.
                pairs += int((left + right).sum(dtype=np.int64))
                ties = right - left
                d = np.maximum(cutoff - (nneg - right), 0.0)
                w = np.minimum(ties, d)
                contribution = d - w + 0.5 * w * w / np.maximum(ties, 1)
                area += float(np.sum(contribution / sizes[components.ravel()[idx]]))
        del bg
    return pairs / (2 * npos * nneg), area / (cutoff * regions)


def evaluate(job):
    scores = np.load(job / "bb_scores64.npy", mmap_mode="r", allow_pickle=False)
    maps = np.load(job / "bb_maps.npy", mmap_mode="r", allow_pickle=False)
    if scores.ndim != 2 or scores.shape[0] != 5:
        raise ValueError("Expected image scores of shape (5, n)")
    n = scores.shape[1]
    if maps.shape != (5, n, 448, 448) or maps.dtype.kind not in "fiu":
        raise ValueError("Expected real-valued maps of shape (5, n, 448, 448)")
    if scores.dtype.kind not in "fiu" or not np.isfinite(scores).all():
        raise ValueError("Expected finite real-valued image scores")
    with np.load(job / "truth.npz", allow_pickle=False) as data:
        y, masks = data["y"], data["mask"]
    if y.shape != (n,) or masks.shape != maps.shape[1:]:
        raise ValueError("Labels and masks must match the prediction dimensions")
    if y.dtype != np.uint8 or masks.dtype != np.uint8 or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Expected uint8 ground truth with both image classes")
    has_region = masks.any(axis=(1, 2))
    if masks.max() > 1 or np.any(has_region[y == 0]):
        raise ValueError("Expected binary masks with no foreground in normal images")
    # A tiny region can disappear under nearest-neighbor resampling.
    # Image labels are supplied independently, never inferred from the mask.
    empty = np.flatnonzero((y == 1) & ~has_region)
    if empty.size:
        print("Anomalous images with empty 448-grid masks:", empty.tolist(), flush=True)
    rows = []
    for ref in range(5):
        s = scores[ref]
        precision, recall, _ = precision_recall_curve(y, s)
        pixel, pro = pixel_metrics(maps[ref], masks, job)
        result = dict(ref=ref, auc=100 * float(roc_auc_score(y, s)),
                      ap=100 * float(average_precision_score(y, s)),
                      aupr=100 * float(auc(recall, precision)), pixel=100 * pixel, pro=100 * pro)
        print(json.dumps(result, allow_nan=False), flush=True)
        rows.append(result)
    return rows


def main():
    job = Path.cwd()
    rows = evaluate(job)
    dest = job / "metrics.json"
    body = json.dumps(rows, allow_nan=False, indent=2) + "\n"
    with tempfile.NamedTemporaryFile("w", dir=job, delete=False, encoding="utf-8") as out:
        out.write(body)
    Path(out.name).replace(dest)


if __name__ == "__main__":
    main()
