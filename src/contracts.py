"""Interfaces every variant must implement.

This file is deliberately only contracts + TODOs: it is the map, not the code.
Fill each function in the order listed in docs/EXPERIMENTS.md; the shape of the
data flowing between stages is fixed here so that variants differ *only* in the
stage you are studying.

Pipeline (frozen encoder, no target-side training):

    images --encoder--> patch features
    patch features --score--> s0 (reference anomaly score, source memory bank)
    s0 --anchors--> N (confident normal), A (confident abnormal) pseudo anchors
    N, A --pair--> [(i, j, W_ij)]            (W_ij = pair reliability)
    pairs --synth--> z~_N(t), z~_A(t) for t in [0, 1]   (side-preserving path)
    supports --predict--> dense anomaly map
    s0 + maps --interval--> [b - w, b + w] with calibrated coverage

Every function below takes and returns numpy arrays / plain python; keep torch
inside encoder.py so the contracts stay testable without a GPU.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------- data carriers


@dataclass
class PatchSet:
    """Features of one image on a regular patch grid."""

    feats: np.ndarray  # (Hp * Wp, D) float32
    grid: tuple[int, int]  # (Hp, Wp)
    coords: np.ndarray  # (Hp * Wp, 2) int32 patch centres in pixels

    def __post_init__(self):
        hp, wp = self.grid
        assert self.feats.shape[0] == hp * wp, "feats/grid mismatch"


@dataclass
class Pair:
    """One normal anchor i, one abnormal anchor j, and how much we trust the pair."""

    i: int  # index into anchors.normal
    j: int  # index into anchors.abnormal
    w: float  # W_ij in [0, 1]
    cost: dict = field(default_factory=dict)  # {'feat': .., 'geom': .., 'spatial': ..}


# ---------------------------------------------------------------- stages


def select_anchors(score: np.ndarray, tau_n: float, tau_a: float, reliability=None):
    """Return (normal_idx, abnormal_idx) of confident pseudo anchors.

    Contract:
      * EVERY returned index must satisfy the threshold (no silent padding);
      * either side may be empty -- the caller must handle it (see `fallback`);
      * `reliability`, when given, is a separate 0..1 array so stage 1 can be
        ablated independently of threshold choice.

    TODO(you): implement; start from the trivial version (threshold only).
    """
    raise NotImplementedError


def pair_anchors(feats: np.ndarray, normal_idx, abnormal_idx, lam=(1.0, 1.0, 1.0)):
    """Return list[Pair] linking normal and abnormal anchors of the same defect.

    TODO(you): implement the three costs and one matching strategy
    (greedy nearest is enough for the first run; Hungarian is an ablation).
    Record the cost terms in Pair.cost so figure/ablation come for free.
    """
    raise NotImplementedError


def estimate_boundary(score_n, score_a, pairs=None, mode: str = "midpoint"):
    """Estimate the local decision boundary b on the score axis.

    Modes to implement, in this order:
      "midpoint" -- b = (s(z_N) + s(z_A)) / 2                      [baseline]
      "geom"     -- project onto the local PCA normal of the pair   [improvement]
      "fixed"    -- fixed point: supports on both sides straddle b  [the claim]

    TODO(you): start with "midpoint". Do not write "fixed" before midpoint works.
    """
    raise NotImplementedError


def synthesize(anchor_feats, pairs, boundary, steps: int = 5):
    """Side-preserving path z~(t), t in [0, 1], for both sides.

    Contract: z~(0) == anchor, z~(1) sits on its own side of `boundary`
    (normal below, abnormal above) with a margin; the path must be monotone in
    the score and must not cross sides. Return (normal_paths, abnormal_paths)
    with shape (n_pairs, steps, D).

    TODO(you): implement with projected steps first; a residual MLP later.
    """
    raise NotImplementedError


def fallback(score_map):
    """What to predict when an anchor pool is empty.

    Contract (must be decided BEFORE seeing test results): either return the
    frozen reference score, or return a constant. Write your choice in
    docs/DECISIONS.md with the date.
    """
    return score_map


def boundary_interval(b: float, uncertainty: float, kappa: float, w_min: float):
    """[b - w, b + w] with w = w_min + kappa * uncertainty.

    `kappa` MUST be calibrated on the source dev split (see calibrate_kappa).
    """
    w = w_min + kappa * uncertainty
    return b - w, b + w


def calibrate_kappa(scores_n_dev, scores_a_dev, alpha: float = 0.1, grid=None):
    """Pick kappa so that empirical coverage on the source dev split >= 1 - alpha.

    Report the achieved coverage and the mean interval width; the paper needs both.
    """
    raise NotImplementedError
