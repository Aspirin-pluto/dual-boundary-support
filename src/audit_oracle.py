"""Diagnostic oracle and audit metrics, vendored for repo reproducibility.

Copied verbatim in behaviour from the audit package dated 2026-12-14
(``IJCAI27_Audit_20261214/code/ops.py`` and ``code/metrics.py``).  Formulas are
kept fixed: do not tune them when reporting the oracle upper bound.

The oracle is an analysis-only upper bound.  It uses ground-truth component ids
to rerank a score map inside fixed 28x28 blocks while preserving the exact
multiset of scores in each block; it is never a predictor.
"""
from __future__ import annotations

import numpy as np

BLOCK = 28


def blocks(a, size):
    h, w = a.shape
    if h % size or w % size:
        raise ValueError("Expected a grid divisible by the block size")
    return (
        a.reshape(h // size, size, w // size, size)
        .transpose(0, 2, 1, 3)
        .reshape(-1, size * size)
    )


def unblocks(x, shape, size):
    h, w = shape
    return x.reshape(h // size, w // size, size, size).transpose(0, 2, 1, 3).reshape(shape)


def assign(s, key, size=BLOCK):
    """Preserve the exact multiset of s in each tile. Ties prefer prior order."""
    b, k = blocks(s, size), blocks(key, size)
    order = np.lexsort((b, k), axis=1)
    out = np.empty_like(b)
    np.put_along_axis(out, order, np.sort(b, axis=1), axis=1)
    return unblocks(out, s.shape, size)


def oracle(s, ids, size=BLOCK):
    """Mask access is confined to the diagnostic bound and evaluation."""
    counts = np.bincount(ids.ravel())
    weights = 1.0 / np.maximum(1, counts)
    weights[0] = 0
    return assign(s, weights[ids], size)


def weighted_areas(neg, pos, weight):
    """Exact weighted ROC integral with linear interpolation through ties.

    weight = reciprocal region size for PRO. neg is sorted ascending.
    """
    if len(neg) == 0 or len(pos) == 0:
        raise ValueError("Need negative pixels and at least one defect")
    lo = (len(neg) - np.searchsorted(neg, pos, side="right")) / len(neg)
    hi = (len(neg) - np.searchsorted(neg, pos, side="left")) / len(neg)

    def area(limit):
        portion = np.maximum(np.minimum(hi, limit) - lo, 0.0)
        ramp = np.divide(
            0.5 * portion**2, hi - lo, out=np.zeros_like(lo), where=hi > lo
        )
        return (ramp + np.maximum(limit - hi, 0.0)) * 100 / limit

    return dict(
        P01=float(np.average(area(0.01), weights=weight)),
        P30=float(np.average(area(0.30), weights=weight)),
        pixel_auc=float(area(1.0).mean()),
    )


def label8(mask):
    """8-connected binary components. Use SciPy when available, else a row-run union find."""
    try:
        from scipy.ndimage import label
    except ImportError:
        return label_runs(mask)
    return label(mask, structure=np.ones((3, 3), np.uint8))


def label_runs(mask):
    ids = np.zeros(mask.shape, dtype=np.int32)
    parent = [0]

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for y in np.flatnonzero(mask.any(axis=1)):
        borders = np.flatnonzero(np.diff(np.r_[False, mask[y], False])).reshape(-1, 2)
        for lo, hi in borders:
            tag = len(parent)
            parent.append(tag)
            if y:
                for prev in np.unique(ids[y - 1, max(0, lo - 1):hi + 1]):
                    if prev:
                        parent[root(int(prev))] = tag
            ids[y, lo:hi] = tag
    labels, lookup = np.unique([root(i) for i in range(len(parent))], return_inverse=True)
    return lookup[ids], len(labels) - 1


def boxsum(a, r):
    """Clipped support at edges, centred square, Chebyshev radius r."""
    z = np.pad(np.asarray(a, dtype=np.float64), r)
    c = np.pad(z.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    d = 2 * r + 1
    return c[d:, d:] - c[d:, :-d] - c[:-d, d:] + c[:-d, :-d]


def auc_ap(y, s):
    p = s[y]
    n = np.sort(s[~y])
    if not len(p) or not len(n):
        raise ValueError("Need both labels")
    a = np.searchsorted(n, p)
    b = np.searchsorted(n, p, side="right")
    pos = len(p) - np.searchsorted(np.sort(p), p)
    return 50 * (a + b).mean() / len(n), 100 * np.mean(pos / (pos + len(n) - a))


def top(s):
    k = max(1, int(s.size * 0.01))
    return float(np.partition(s.ravel(), -k)[-k:].mean())


def official_pro(neg, pos, w):
    """Equivalent to upstream compute_aupro with 300 FPR points and 8-connectivity."""
    t = np.linspace(0, 0.3, 301)[1:]
    thr = neg[np.floor((1.0 - t) * (len(neg) - 1)).astype(np.int64)]
    f = (len(neg) - np.searchsorted(neg, thr)) / len(neg)
    idx = np.argsort(pos)
    c = np.r_[0.0, np.cumsum(w[idx])]
    y = 1 - c[np.searchsorted(pos[idx], thr)] / c[-1]
    x = np.r_[0.0, f]
    y = np.r_[0.0, y]
    j = np.searchsorted(x, 0.3, side="right")
    if j < len(x):
        final = y[j - 1] + (y[j] - y[j - 1]) * (0.3 - x[j - 1]) / (x[j] - x[j - 1])
        x = np.r_[x[:j], 0.3]
        y = np.r_[y[:j], final]
    elif x[-1] < 0.3:
        x = np.r_[x, 0.3]
        y = np.r_[y, y[-1]]
    return 100 * np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2) / 0.3


class Truth:
    def __init__(self, gt):
        self.y = np.asarray(gt, bool)
        self.weight = []
        self.bands = []
        for i, m in enumerate(self.y):
            if not m.any():
                continue
            lab, n = label8(m)
            counts = np.bincount(lab.ravel())
            self.weight.append(1.0 / counts[lab[m]])
            for j in range(1, n + 1):
                a = counts[j]
                yy, xx = np.where(lab == j)
                sl = np.s_[max(0, yy.min() - 7):yy.max() + 8, max(0, xx.min() - 7):xx.max() + 8]
                obj = lab[sl] == j
                nbr = boxsum(obj, 7)
                inner = obj & (nbr < boxsum(np.ones_like(obj), 7))
                outer = (~m[sl]) & (nbr > 0)
                if inner.any() and outer.any():
                    self.bands.append(
                        (i, sl, np.flatnonzero(inner), np.flatnonzero(outer),
                         0 if a / m.size < 0.001 else (1 if a / m.size <= 0.01 else 2))
                    )
        if not self.weight or not self.bands:
            raise ValueError("No evaluable defect regions")
        self.weight = np.concatenate(self.weight)
        self.labels = self.y.any((1, 2))
        if self.labels.all():
            raise ValueError("Missing normal images")

    def evaluate(self, maps, img_scores, ref_thr=None):
        y = self.y
        v = maps[y]
        neg = np.sort(maps[~y])
        if np.any(~np.isfinite(v)) or not np.isfinite(neg[0]) or not np.isfinite(neg[-1]):
            raise ValueError("Invalid score")
        a = weighted_areas(neg, v, self.weight)
        a["PRO300"] = official_pro(neg, v, self.weight)
        i_auc, i_ap = auc_ap(self.labels, np.asarray(img_scores))
        fg = len(v) - np.searchsorted(np.sort(v), v)
        p_ap = 100 * np.mean(fg / (fg + len(neg) - np.searchsorted(neg, v)))
        a.update(I_AUC=i_auc, I_AP=i_ap, P_AP=p_ap)
        tau = np.partition(v, len(v) // 10)[len(v) // 10]
        frac = np.clip((0.9 * len(v) - np.sum(v > tau)) / np.sum(v == tau), 0, 1)

        def portion(z):
            return 100 * ((z > tau).sum() + frac * (z == tau).sum()) / len(z)

        rows = []
        for i, sl, b, c, g in self.bands:
            flat = maps[i][sl].ravel()
            rows.append((portion(flat[b]), portion(flat[c]), g))
        r = np.asarray(rows)
        a.update(
            In90=r[:, 0].mean(),
            Out90=r[:, 1].mean(),
            Gap90=(r[:, 0] - r[:, 1]).mean(),
        )
        for k, g in enumerate(("small", "medium", "large")):
            rr = r[r[:, 2] == k]
            a["n_" + g] = len(rr)
            if len(rr):
                a["Gap_" + g] = (rr[:, 0] - rr[:, 1]).mean()
        if ref_thr is None:
            ref_thr = neg[int(0.99 * (len(neg) - 1))]
        stats = []
        for i in np.flatnonzero(~self.labels):
            m = maps[i] >= ref_thr
            lab, n = label8(m)
            largest = np.bincount(lab.ravel())[1:].max() if n else 0
            stats.append((m.sum(), n, largest))
        a.update(zip(["FP_area", "FP_count", "FP_largest"], np.mean(stats, axis=0)))
        return {key: float(u) for key, u in a.items()}, float(ref_thr)
