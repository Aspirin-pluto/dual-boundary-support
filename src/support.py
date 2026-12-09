"""Anchor selection, pairing and support synthesis.

This is the part of the method that the four C1 arms vary. Everything else
(backbone, memory, predictor, budget) is identical across arms.

Notation follows the audit's formulation: a frozen score s0, confident normal
anchors N, confident abnormal anchors A, and supports z~ produced on both sides.
The arms differ ONLY in how z~ is produced:

    v7  direct        z~ = the anchors themselves (no synthesis)
    v5  paired        z~ = points ON the segment between a matched (normal,
                      abnormal) pair, slightly inside each side
    v5-line           z~ = points on each anchor's own move toward the opposite
                      class mean -- same count, no pairing
    v5-shuffle        same as v5, but the normal partners are randomly permuted
"""
from __future__ import annotations

import numpy as np

__all__ = ["select_anchors", "pair_anchors", "synthesize"]


def select_anchors(scores: np.ndarray, mask: np.ndarray | None = None,
                   q_norm: float = 0.30, q_abn: float = 0.98,
                   max_abn: int | None = None):
    """Pick pseudo anchors from ONE image.

    scores: (P,) patch anomaly scores; mask: (P,) bool GT patch mask (source only).

    Normal anchors are always score-based (low tail). Abnormal anchors use the GT
    mask when it exists (training on source), else the high score tail (inference),
    which is exactly the distribution mismatch the contamination curve measures.
    """
    s = np.asarray(scores, dtype=np.float64)
    idx_n = np.flatnonzero(s <= np.quantile(s, q_norm))

    if mask is not None and mask.any():
        idx_a = np.flatnonzero(mask)
        # keep the highest-scoring half of the masked patches: those are the ones
        # the method would also pick without labels
        if idx_a.size > 1:
            order = np.argsort(-s[idx_a])
            keep = max(1, idx_a.size // 2)
            idx_a = idx_a[order[:keep]]
    else:
        idx_a = np.flatnonzero(s >= np.quantile(s, q_abn))

    if max_abn is not None and idx_a.size > max_abn:
        order = np.argsort(-s[idx_a])[:max_abn]
        idx_a = np.sort(idx_a[order])
    return idx_n, idx_a


def pair_anchors(zn: np.ndarray, za: np.ndarray, xy_n: np.ndarray, xy_a: np.ndarray,
                 w_feat: float = 1.0, w_spatial: float = 1.0, shuffle_seed: int | None = None):
    """Greedy one-to-one matching between abnormal and normal anchors.

    Cost = w_feat * L2(feature) + w_spatial * L2(patch-centre distance, normalised).
    Greedy by sorted cost is enough for the first table; Hungarian is an ablation.
    `shuffle_seed` destroys the geometry while keeping the pair count: the partner
    identities are permuted, so any gain that survives is NOT from geometry.
    """
    if len(zn) == 0 or len(za) == 0:
        return np.zeros((0, 2), dtype=int)

    d_feat = np.linalg.norm(za[:, None, :] - zn[None, :, :], axis=-1)
    d_sp = np.linalg.norm(xy_a[:, None, :] - xy_n[None, :, :], axis=-1)
    d_sp = d_sp / max(float(d_sp.max()), 1e-6)
    cost = w_feat * d_feat / max(float(d_feat.max()), 1e-6) + w_spatial * d_sp

    if shuffle_seed is not None:
        rng = np.random.default_rng(shuffle_seed)
        n_pairs = min(len(zn), len(za))
        a_idx = np.arange(n_pairs)
        n_idx = rng.permutation(len(zn))[:n_pairs]
        return np.stack([a_idx, n_idx], axis=1)

    pairs = []
    used_n: set[int] = set()
    order = np.argsort(cost, axis=None)
    for flat in order:
        i, j = divmod(int(flat), cost.shape[1])
        if i in {p[0] for p in pairs} or j in used_n:
            continue
        pairs.append((i, j))
        used_n.add(j)
        if len(pairs) >= min(len(za), len(zn)):
            break
    return np.asarray(pairs, dtype=int).reshape(-1, 2)


def synthesize(zn: np.ndarray, za: np.ndarray, pairs: np.ndarray, mode: str,
               delta: float = 0.10, seed: int = 0, alpha: float | None = None):
    """Produce supports and their side labels.

    Returns (supports (M, D), labels (M,) with 0=normal side, 1=abnormal side).
    Every arm returns exactly 2 * len(pairs) supports, so budgets match by
    construction -- this is the property the audit's matched comparison needs.

    `alpha` is the fraction of the way each anchor travels toward its target
    (cross-class mean for "line", own-class mean for "shrink"). The default
    None reproduces the historical (1 - delta) / 2 = 0.45 step, so old runs
    stay comparable.
    """
    if mode not in {"direct", "paired", "line", "shuffle", "shrink", "jitter"}:
        raise ValueError(f"unknown mode {mode}")
    step = (1.0 - delta) / 2.0 if alpha is None else float(alpha)

    if len(pairs) == 0:
        return np.zeros((0, zn.shape[1])), np.zeros((0,), dtype=int)

    out, lab = [], []

    if mode == "direct":
        for i, j in pairs:
            out.append(za[i]); lab.append(1)
            out.append(zn[j]); lab.append(0)
        return np.asarray(out), np.asarray(lab)

    if mode in {"paired", "shuffle"}:
        seed_used = seed if mode == "shuffle" else None
        if seed_used is not None:
            rng = np.random.default_rng(seed_used)
            j_perm = rng.permutation(pairs[:, 1])
            pairs = np.stack([pairs[:, 0], j_perm], axis=1)
        for i, j in pairs:
            a, n = za[i], zn[j]
            # t=0 at normal anchor, t=1 at abnormal anchor; supports sit just
            # inside each side of the pair's own margin
            out.append(n + (a - n) * (1.0 - delta) / 2.0); lab.append(0)
            out.append(n + (a - n) * (1.0 + delta) / 2.0); lab.append(1)
        return np.asarray(out), np.asarray(lab)

    # jitter: isotropic noise of matched energy, labels untouched -- the control
    # that separates "prototype contraction" from "any smoothing of the anchors".
    if mode == "jitter":
        rng = np.random.default_rng(seed)
        scale = float(alpha) if alpha is not None else step
        mean_n = zn.mean(0)
        travel = float(np.mean([np.linalg.norm(x - mean_n) for x in zn])) if len(zn) else 0.0
        sigma = scale * travel / np.sqrt(zn.shape[1])
        for i, j in pairs:
            out.append(za[i] + rng.normal(0.0, sigma, za.shape[1])); lab.append(1)
            out.append(zn[j] + rng.normal(0.0, sigma, zn.shape[1])); lab.append(0)
        return np.asarray(out), np.asarray(lab)

    # line: each anchor moves toward the opposite-class mean, no pairing
    mean_n, mean_a = zn.mean(0), za.mean(0)
    if mode == "shrink":
        # same travel distance, but toward the anchor's own mean: separates
        # "cross-class direction" from "shrinkage toward a prototype".
        for i, j in pairs:
            a, n = za[i], zn[j]
            out.append(n + (mean_n - n) * step); lab.append(0)
            out.append(a + (mean_a - a) * step); lab.append(1)
        return np.asarray(out), np.asarray(lab)

    for i, j in pairs:
        a, n = za[i], zn[j]
        out.append(n + (mean_a - n) * step); lab.append(0)
        out.append(a + (mean_n - a) * step); lab.append(1)
    return np.asarray(out), np.asarray(lab)
