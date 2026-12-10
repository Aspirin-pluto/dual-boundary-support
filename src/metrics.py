"""Pixel-level anomaly-detection metrics, dependency-free (numpy only).

Everything here is pure numpy so it can be unit-tested on a laptop without a GPU
and without scikit-learn. If you later need speed, swap PRO's flood fill for
scipy.ndimage.label -- but keep these functions as the reference implementation,
because the reference is what the paper's numbers must match.

Conventions
-----------
- masks: bool arrays, True = anomalous pixel
- maps:  float arrays in [0, 1], larger = more anomalous
- all functions are elementwise-safe for empty/degenerate inputs (return nan)
"""
from __future__ import annotations

import os

import numpy as np

__all__ = [
    "rankdata",
    "roc_auc",
    "average_precision",
    "dilate",
    "erode",
    "boundary_band",
    "boundary_recall",
    "label_components",
    "pro_curve",
    "aupro",
    "interval_coverage",
]


def rankdata(a: np.ndarray) -> np.ndarray:
    """1-based ranks with ties averaged (the Mann-Whitney convention)."""
    a = np.asarray(a, dtype=np.float64).ravel()
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(a.size, dtype=np.float64)
    ranks[order] = np.arange(1, a.size + 1, dtype=np.float64)
    sorted_a = a[order]
    i = 0
    while i < a.size:
        j = i
        while j + 1 < a.size and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return ranks


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Area under the ROC curve via the rank statistic (ties handled)."""
    y_true = np.asarray(y_true).ravel().astype(bool)
    y_score = np.asarray(y_score, dtype=np.float64).ravel()
    if y_true.size != y_score.size:
        raise ValueError("y_true and y_score must have the same length")
    n_pos = int(y_true.sum())
    n_neg = int((~y_true).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    if os.environ.get("DBS_FAST_METRICS") == "1":
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(y_true, y_score))
    r = rankdata(y_score)
    return float((r[y_true].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """AP as defined by sklearn (step-wise precision at each recall increment)."""
    y_true = np.asarray(y_true).ravel().astype(bool)
    y_score = np.asarray(y_score, dtype=np.float64).ravel()
    if y_true.size != y_score.size:
        raise ValueError("y_true and y_score must have the same length")
    n_pos = int(y_true.sum())
    if n_pos == 0:
        return float("nan")
    if os.environ.get("DBS_FAST_METRICS") == "1":
        from sklearn.metrics import average_precision_score
        return float(average_precision_score(y_true, y_score))
    order = np.argsort(-y_score, kind="mergesort")
    y = y_true[order]
    s = y_score[order]
    tp = np.cumsum(y)
    fp = np.cumsum(~y)
    distinct = np.where(np.diff(s) != 0)[0]
    idx = np.r_[distinct, y.size - 1]
    tp = tp[idx].astype(np.float64)
    fp = fp[idx].astype(np.float64)
    precision = tp / np.maximum(tp + fp, 1.0)
    recall = tp / n_pos
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def _offsets(radius: int):
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            yield dy, dx


def dilate(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """Square-window binary dilation (radius in pixels)."""
    mask = np.asarray(mask).astype(bool)
    if radius <= 0:
        return mask.copy()
    padded = np.pad(mask, radius, mode="constant", constant_values=False)
    h, w = mask.shape
    out = np.zeros_like(mask)
    for dy, dx in _offsets(radius):
        out |= padded[radius + dy : radius + dy + h, radius + dx : radius + dx + w]
    return out


def erode(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """Square-window binary erosion; outside the image counts as False.

    Border handling matters: a defect touching the image edge must not be
    eroded away as if the image continued.
    """
    mask = np.asarray(mask).astype(bool)
    if radius <= 0:
        return mask.copy()
    padded = np.pad(mask, radius, mode="constant", constant_values=False)
    h, w = mask.shape
    out = padded[radius : radius + h, radius : radius + w].copy()
    for dy, dx in _offsets(radius):
        out &= padded[radius + dy : radius + dy + h, radius + dx : radius + dx + w]
    return out


def boundary_band(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """Pixels within `radius` of the mask edge (dilate - erode)."""
    mask = np.asarray(mask).astype(bool)
    return dilate(mask, radius) & ~erode(mask, radius)


def boundary_recall(pred_mask: np.ndarray, gt_mask: np.ndarray, tolerance: int = 2) -> float:
    """Fraction of ground-truth boundary pixels covered by a dilated predicted boundary.

    This is the metric that matters for a boundary paper: it answers
    "did we put predicted edges where the real edges are", not "did we get the
    blob roughly right".
    """
    gt_b = boundary_band(gt_mask, 1)
    pred_b = boundary_band(pred_mask, 1)
    if gt_b.sum() == 0:
        return float("nan")
    hit = gt_b & dilate(pred_b, tolerance)
    return float(hit.sum() / gt_b.sum())


def label_components(mask: np.ndarray, connectivity: int = 4):
    """Deterministic connected-component labelling (4- or 8-connectivity).

    Returns (labels, n). Pure python flood fill: fine for a few hundred masks per
    evaluation, slow for millions -- replace with scipy.ndimage.label if needed.
    """
    mask = np.asarray(mask).astype(bool)
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    if connectivity == 4:
        nbrs = ((-1, 0), (1, 0), (0, -1), (0, 1))
    elif connectivity == 8:
        nbrs = tuple(
            (dy, dx)
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
            if not (dy == 0 and dx == 0)
        )
    else:
        raise ValueError("connectivity must be 4 or 8")
    current = 0
    for sy in range(h):
        for sx in range(w):
            if not mask[sy, sx] or labels[sy, sx]:
                continue
            current += 1
            stack = [(sy, sx)]
            labels[sy, sx] = current
            while stack:
                y, x = stack.pop()
                for dy, dx in nbrs:
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not labels[ny, nx]:
                        labels[ny, nx] = current
                        stack.append((ny, nx))
    return labels, current


def pro_curve(gt_masks, pred_maps, thresholds=None, fpr_limit: float = 0.3):
    """Per-Region Overlap curve (Bergmann et al., MVTec AD, Sec. 4.2).

    PRO(t) = mean over ground-truth connected components of the recall of that
    component at threshold t. The FPR axis is computed over normal pixels only.
    Returns (fpr, pro) arrays ordered by decreasing threshold.

    Components are labelled once, before the threshold sweep; each component is
    kept as a flat index array so the sweep is a handful of gathers.
    """
    gt_masks = [np.asarray(m).astype(bool) for m in gt_masks]
    pred_maps = [np.asarray(p).astype(np.float64) for p in pred_maps]
    if len(gt_masks) != len(pred_maps):
        raise ValueError("gt_masks and pred_maps must have the same length")
    if thresholds is None:
        thresholds = np.linspace(1.0, 0.0, 101)
    thresholds = np.asarray(thresholds, dtype=np.float64)

    flat_preds = []
    components = []  # (flat pixel indices, size)
    normal_total = 0
    for m, p in zip(gt_masks, pred_maps):
        if m.shape != p.shape:
            raise ValueError("mask and map shapes differ")
        flat_preds.append(p.ravel())
        normal_total += int((~m).sum())
        lab, n = label_components(m, 4)
        flat_lab = lab.ravel()
        for cid in range(1, n + 1):
            idx = np.flatnonzero(flat_lab == cid)
            components.append((idx, int(idx.size)))
    if not components:
        return np.array([]), np.array([])

    fprs, pros = [], []
    for t in thresholds:
        recs = []
        for flat_p, (idx, size) in zip(flat_preds, components):
            h = int((flat_p[idx] >= t).sum())
            recs.append(h / size)
        fp = 0
        for flat_p, m in zip(flat_preds, gt_masks):
            fp += int((flat_p >= t).sum()) - int(((flat_p >= t) & m.ravel()).sum())
        fpr = fp / normal_total if normal_total else 0.0
        fprs.append(fpr)
        pros.append(float(np.mean(recs)))
    return np.asarray(fprs), np.asarray(pros)


def aupro(gt_masks, pred_maps, fpr_limit: float = 0.3, thresholds=None) -> float:
    """Area under the PRO curve up to `fpr_limit`, normalised by the limit."""
    fpr, pro = pro_curve(gt_masks, pred_maps, thresholds=thresholds, fpr_limit=fpr_limit)
    if fpr.size == 0:
        return float("nan")
    keep = fpr <= fpr_limit
    f = fpr[keep]
    p = pro[keep]
    if f.size < 2:
        return float("nan")
    area = float(np.sum(np.diff(f) * (p[1:] + p[:-1]) / 2.0))
    # flat extrapolation when the curve never reaches the limit
    if f[-1] < fpr_limit:
        area += (fpr_limit - f[-1]) * p[-1]
    return float(area / fpr_limit)


def interval_coverage(lo, hi, values) -> float:
    """Empirical coverage of 1-D intervals: fraction of `values` inside [lo, hi].

    This is the number the calibration experiment reports: it must be close to
    the nominal 1 - alpha of the interval construction.
    """
    lo = np.asarray(lo, dtype=np.float64).ravel()
    hi = np.asarray(hi, dtype=np.float64).ravel()
    values = np.asarray(values, dtype=np.float64).ravel()
    if lo.size != values.size or hi.size != values.size:
        raise ValueError("lo, hi and values must have the same length")
    inside = (values >= lo) & (values <= hi)
    return float(inside.mean()) if inside.size else float("nan")
