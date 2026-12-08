"""Pseudo anchors, two-sided pairing, local geometry, and the joint path.

This module is deliberately score-agnostic: it never looks at a label, and it never
touches the backbone. It takes (patch features, per-patch scores, a scoring callable)
and returns the objects the predictor is trained on:

    anchors  -> N-side (low anomaly score) and A-side (high anomaly score) patches
    pairs    -> which normal anchor is allowed to talk to which abnormal anchor
    frame    -> local PCA basis: tangent (= appearance variation) vs boundary normal
    path     -> z(t) = z_N + t (z_A - z_N), shared t for both sides
    supports -> two points on that path, straddling the decision boundary, each on
                its own side; these are what the predictor is trained on

Why the path matters: "synthesise a hard normal and a hard abnormal" can be done
independently (arm v5-line) and then the two supports have no geometric relation.
The paired arm requires a single t that walks both sides toward the SAME boundary,
which is the only thing that makes the two supports describe one local decision edge.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "patch_coords",
    "select_anchors",
    "pair_anchors",
    "local_frame",
    "split_delta",
    "path_point",
    "path_points",
    "first_crossing",
    "make_supports",
]


# --------------------------------------------------------------------------- #
# anchors
# --------------------------------------------------------------------------- #
def patch_coords(grid: tuple[int, int], image_size: int) -> np.ndarray:
    """Pixel-centre coordinates of every patch token, shape (P, 2)."""
    h, w = grid
    ys = (np.arange(h) + 0.5) * image_size / h
    xs = (np.arange(w) + 0.5) * image_size / w
    gy, gx = np.meshgrid(ys, xs, indexing="ij")
    return np.stack([gy.reshape(-1), gx.reshape(-1)], axis=1)


def select_anchors(scores: np.ndarray, k: int, side: str) -> np.ndarray:
    """Indices of the k lowest ('normal') or highest ('anomaly') scoring patches.

    These are PSEUDO anchors: nothing here is a real label. A normal image may
    legitimately return k high-scoring patches that are all noise, and the caller
    must keep an empty-anomaly fallback rather than assume both sides exist.
    """
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if side not in {"normal", "anomaly"}:
        raise ValueError(f"side must be 'normal' or 'anomaly', got {side!r}")
    k = max(0, min(int(k), scores.size))
    if k == 0:
        return np.zeros(0, dtype=np.int64)
    order = np.argsort(scores, kind="stable")
    chosen = order[:k] if side == "normal" else order[-k:][::-1]
    return chosen.astype(np.int64)


# --------------------------------------------------------------------------- #
# pairing
# --------------------------------------------------------------------------- #
def _normalised(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def pair_anchors(
    feat_n: np.ndarray,
    xy_n: np.ndarray,
    feat_a: np.ndarray,
    xy_a: np.ndarray,
    w_feat: float = 1.0,
    w_space: float = 1.0,
    max_space_ratio: float = 0.5,
) -> dict:
    """Mutual-nearest pairing under a cost that mixes feature and spatial distance.

    cost(i, j) = w_feat * (1 - cos) + w_space * |x_i - x_j| / image_diagonal

    Returns a dict with `pairs` (K, 2) indices, `cost` per pair, and the full cost
    matrix so a later ablation can swap in optimal transport without touching callers.
    Pairs whose spatial distance exceeds `max_space_ratio * diagonal` are dropped:
    two anchors on opposite ends of the image cannot describe one local edge.
    """
    fn = np.asarray(feat_n, dtype=np.float64)
    fa = np.asarray(feat_a, dtype=np.float64)
    if fn.size == 0 or fa.size == 0:
        return {"pairs": np.zeros((0, 2), dtype=np.int64), "cost": np.zeros(0),
                "cost_matrix": np.zeros((fn.shape[0], fa.shape[0])), "diag": 0.0}

    fn = fn / np.clip(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12, None)
    fa = fa / np.clip(np.linalg.norm(fa, axis=1, keepdims=True), 1e-12, None)
    c_feat = 1.0 - fn @ fa.T

    pn = np.asarray(xy_n, dtype=np.float64)[:, None, :]
    pa = np.asarray(xy_a, dtype=np.float64)[None, :, :]
    d_space = np.sqrt(((pn - pa) ** 2).sum(-1))
    diag = float(np.linalg.norm(np.concatenate([xy_n, xy_a]).max(0) - np.concatenate([xy_n, xy_a]).min(0)))
    diag = max(diag, 1.0)

    cost = w_feat * c_feat + w_space * (d_space / diag)

    # mutual nearest pairs first, then greedy over the remaining cheapest cells
    nearest_a = cost.argmin(1)
    nearest_n = cost.argmin(0)
    pairs = [[i, int(nearest_a[i])] for i in range(cost.shape[0]) if nearest_n[nearest_a[i]] == i]

    used_n = {p[0] for p in pairs}
    used_a = {p[1] for p in pairs}
    flat = np.dstack(np.unravel_index(np.argsort(cost, axis=None), cost.shape))[0]
    for i, j in flat:
        i, j = int(i), int(j)
        if i in used_n or j in used_a:
            continue
        if d_space[i, j] > max_space_ratio * diag:
            continue
        pairs.append([i, j])
        used_n.add(i)
        used_a.add(j)
        if len(used_n) == min(cost.shape):
            break

    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    keep = np.array([d_space[i, j] <= max_space_ratio * diag for i, j in pairs], dtype=bool)
    pairs = pairs[keep] if pairs.size else pairs
    return {
        "pairs": pairs,
        "cost": np.array([cost[i, j] for i, j in pairs]) if pairs.size else np.zeros(0),
        "cost_matrix": cost,
        "space": np.array([d_space[i, j] for i, j in pairs]) if pairs.size else np.zeros(0),
        "diag": diag,
    }


# --------------------------------------------------------------------------- #
# local geometry
# --------------------------------------------------------------------------- #
def local_frame(feats: np.ndarray, xy: np.ndarray, centre: np.ndarray, radius: float,
                min_points: int = 8) -> dict:
    """PCA of the patch cloud inside `radius` around `centre` (pixel units).

    Returns mean, basis (rows = principal directions, descending variance) and the
    explained-variance ratios. With too few neighbours the basis falls back to the
    identity so callers keep a well-defined shape instead of crashing.
    """
    feats = np.asarray(feats, dtype=np.float64)
    xy = np.asarray(xy, dtype=np.float64)
    d = np.linalg.norm(xy - np.asarray(centre, dtype=np.float64)[None, :], axis=1)
    sel = np.where(d <= radius)[0]
    if sel.size < min_points:
        return {"n": int(sel.size), "mean": feats.mean(0) if feats.size else np.zeros(feats.shape[1]),
                "basis": np.eye(feats.shape[1]), "ratios": np.ones(feats.shape[1]) / max(feats.shape[1], 1)}

    sub = feats[sel]
    mean = sub.mean(0)
    cov = np.cov((sub - mean).T)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    ratios = vals / np.clip(vals.sum(), 1e-12, None)
    return {"n": int(sel.size), "mean": mean, "basis": vecs.T, "ratios": ratios}


def split_delta(delta: np.ndarray, basis: np.ndarray) -> dict:
    """Split a displacement into tangent (top-r principal directions) vs the rest.

    The 'boundary normal' is whatever is NOT explained by local appearance variation.
    This is an estimate, not a theorem: if the local cloud is isotropic, the split is
    arbitrary and the caller should treat the two components as equally uncertain.
    """
    delta = np.asarray(delta, dtype=np.float64)
    basis = np.asarray(basis, dtype=np.float64)
    r = max(1, basis.shape[0] // 2)
    tan_basis = basis[:r]
    proj = tan_basis.T @ (tan_basis @ delta)          # tangent part
    normal = delta - proj
    return {
        "tangent": proj,
        "normal": normal,
        "cos": float(np.dot(proj, delta) / max(np.linalg.norm(proj) * np.linalg.norm(delta), 1e-12)),
        "ratio": float(np.linalg.norm(normal) / max(np.linalg.norm(delta), 1e-12)),
    }


# --------------------------------------------------------------------------- #
# joint path + side-preserving supports
# --------------------------------------------------------------------------- #
def path_point(z_n: np.ndarray, z_a: np.ndarray, t: float) -> np.ndarray:
    return (1.0 - float(t)) * np.asarray(z_n, dtype=np.float64) + float(t) * np.asarray(z_a, dtype=np.float64)


def path_points(z_n: np.ndarray, z_a: np.ndarray, ts: np.ndarray) -> np.ndarray:
    ts = np.asarray(ts, dtype=np.float64).reshape(-1, 1)
    return (1.0 - ts) * np.asarray(z_n, dtype=np.float64)[None, :] + ts * np.asarray(z_a, dtype=np.float64)[None, :]


def first_crossing(score_fn, z_n: np.ndarray, z_a: np.ndarray, tau: float,
                   n: int = 33) -> float | None:
    """Smallest t in [0,1] where score(z(t)) >= tau, by scanning a grid.

    Returns None when the path never crosses the boundary (the pair is useless and
    the caller must drop it rather than fabricate a support).
    """
    ts = np.linspace(0.0, 1.0, n)
    s = np.asarray(score_fn(path_points(z_n, z_a, ts)), dtype=np.float64).reshape(-1)
    if s[0] >= tau:
        return 0.0
    hits = np.where(s >= tau)[0]
    if hits.size == 0:
        return None
    i = int(hits[0])
    # refine by linear interpolation between t_{i-1} and t_i
    s0, s1 = s[i - 1], s[i]
    if abs(s1 - s0) < 1e-12:
        return float(ts[i])
    w = (tau - s0) / (s1 - s0)
    return float(ts[i - 1] + w * (ts[i] - ts[i - 1]))


def place_supports(score_fn, z_n: np.ndarray, z_a: np.ndarray, tau: float,
                   eps: float = 0.05, n: int = 33, tol: float = 0.10) -> dict:
    """Supports straddling f0's boundary, with a bounded fallback.

    Two outcomes are distinguished, because they mean different things in the
    write-up:

        "crossed"  the segment's score really passes tau; supports are tightened
                   around the interpolation point t*.
        "near"     the segment never reaches tau but comes within `tol` of it;
                   supports are placed at the closest-approach point instead.
        "dropped"  neither: the pair's segment stays far from the boundary, so no
                   support is invented (this tap must be reported, not hidden).

    Every returned dict carries the reason under "kind".
    """
    ts = np.linspace(0.0, 1.0, n)
    s = np.asarray(score_fn(path_points(z_n, z_a, ts)), dtype=np.float64).reshape(-1)

    t_star, kind = None, "dropped"
    if s[0] >= tau:
        kind = "start_crossed"          # normal anchor already abnormal: unusable
    else:
        hits = np.where(s >= tau)[0]
        if hits.size:
            i = int(hits[0])
            s0, s1 = s[i - 1], s[i]
            w = 0.0 if abs(s1 - s0) < 1e-12 else (tau - s0) / (s1 - s0)
            t_star, kind = float(ts[i - 1] + w * (ts[i] - ts[i - 1])), "crossed"
        else:
            j = int(np.argmin(np.abs(s - tau)))
            if abs(s[j] - tau) <= tol:
                t_star, kind = float(ts[j]), "near"

    if t_star is None:
        return {"ok": False, "kind": kind, "t_star": None, "z_neg": None, "z_pos": None,
                "margin": 0.0, "gap": float(np.min(np.abs(s - tau)))}

    lo, hi = max(0.0, t_star - eps), min(1.0, t_star + eps)
    z_neg, z_pos = path_point(z_n, z_a, lo), path_point(z_n, z_a, hi)
    s_neg, s_pos = score_fn(z_neg[None, :])[0], score_fn(z_pos[None, :])[0]
    ok = bool(s_neg < tau <= s_pos)
    return {
        "ok": ok,
        "kind": kind if ok else "degenerate",
        "t_star": t_star,
        "z_neg": z_neg,
        "z_pos": z_pos,
        "margin": float(s_pos - s_neg),
        "gap": float(abs(s_neg - tau)),
        "t_lo": lo,
        "t_hi": hi,
    }


def make_supports(score_fn, z_n: np.ndarray, z_a: np.ndarray, tau: float,
                  eps: float = 0.05, n: int = 33) -> dict:
    """Two side-preserving supports straddling the boundary along one shared path.

        z~N = z(t* - eps)   -> must score below tau  (stays normal)
        z~A = z(t* + eps)   -> must score above tau  (stays abnormal)

    `ok` is False when the path never crosses the boundary; those pairs must be
    reported as skipped, never silently replaced by the raw anchors.
    """
    t_star = first_crossing(score_fn, z_n, z_a, tau, n=n)
    if t_star is None:
        return {"ok": False, "t_star": None, "z_neg": None, "z_pos": None, "margin": 0.0}
    lo = max(0.0, t_star - eps)
    hi = min(1.0, t_star + eps)
    z_neg, z_pos = path_point(z_n, z_a, lo), path_point(z_n, z_a, hi)
    s_neg, s_pos = score_fn(z_neg[None, :])[0], score_fn(z_pos[None, :])[0]
    return {
        "ok": bool(s_neg < tau <= s_pos),
        "t_star": t_star,
        "z_neg": z_neg,
        "z_pos": z_pos,
        "margin": float(s_pos - s_neg),
        "t_lo": lo, "t_hi": hi,
    }
