"""Unit tests for src/anchor.py — pure numpy, no GPU, no dataset.

Runs under pytest (`pytest tests/test_anchor.py`) and also standalone
(`python tests/test_anchor.py`), which is why pytest is imported defensively.
"""
import sys
import types
from pathlib import Path

import numpy as np

try:
    import pytest
except ImportError:  # pragma: no cover - bare conda env without pytest
    pytest = types.ModuleType("pytest")

    class _Raises:
        def __init__(self, exc):
            self.exc = exc

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            if exc_type is None:
                raise AssertionError(f"expected {self.exc.__name__}")
            return issubclass(exc_type, self.exc)

    pytest.raises = _Raises
    sys.modules["pytest"] = pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.anchor import (  # noqa: E402
    patch_coords, select_anchors, pair_anchors, local_frame,
    split_delta, path_point, path_points, first_crossing, make_supports,
)


def _rng(seed=0):
    return np.random.default_rng(seed)


# ---------------------------------------------------------------- coordinates
def test_patch_coords_shape_and_centres():
    xy = patch_coords((12, 12), 256)
    assert xy.shape == (144, 2)
    half = 256 / 24  # half a patch: patch side = 256/12
    assert np.allclose(xy[0], [half, half])
    assert np.allclose(xy[-1], [256 - half, 256 - half])


# ------------------------------------------------------------------- anchors
def test_select_anchors_picks_extremes():
    scores = np.array([5.0, 1.0, 9.0, 3.0, 7.0])
    assert list(select_anchors(scores, 2, "normal")) == [1, 3]
    assert list(select_anchors(scores, 2, "anomaly")) == [2, 4]


def test_select_anchors_clamps_k_and_rejects_bad_side():
    scores = np.arange(10.0)
    assert select_anchors(scores, 99, "normal").size == 10
    assert select_anchors(scores, 0, "anomaly").size == 0
    with pytest.raises(ValueError):
        select_anchors(scores, 1, "both")


# ------------------------------------------------------------------- pairing
def _anchors(n, d=32, spread=256.0, seed=0):
    rng = _rng(seed)
    feats = rng.normal(size=(n, d))
    xy = rng.uniform(0, spread, size=(n, 2))
    return feats, xy


def test_pair_anchors_is_a_bijection():
    fn, xn = _anchors(40, seed=1)
    fa, xa = _anchors(30, seed=2)
    out = pair_anchors(fn, xn, fa, xa, max_space_ratio=1.0)
    pairs = out["pairs"]
    assert pairs.shape[1] == 2
    assert len({i for i, _ in pairs}) == len(pairs)
    assert len({j for _, j in pairs}) == len(pairs)
    assert pairs.shape[0] <= min(40, 30)


def test_pair_anchors_respects_spatial_cap():
    rng = _rng(3)
    fn = rng.normal(size=(2, 8))
    fa = rng.normal(size=(2, 8))
    xn = np.array([[0.0, 0.0], [200.0, 200.0]])
    xa = np.array([[0.0, 0.0], [200.0, 200.0]])
    out = pair_anchors(fn, xn, fa, xa, w_space=0.0, max_space_ratio=0.1)
    diag = out["diag"]
    for i, j in out["pairs"]:
        assert np.linalg.norm(xn[i] - xa[j]) <= 0.1 * diag + 1e-9


def test_pair_anchors_handles_empty_side():
    out = pair_anchors(np.zeros((0, 8)), np.zeros((0, 2)), np.ones((3, 8)), np.ones((3, 2)))
    assert out["pairs"].shape == (0, 2)


# ------------------------------------------------------------------ geometry
def test_local_frame_is_orthonormal():
    rng = _rng(4)
    feats = rng.normal(size=(144, 64))
    xy = patch_coords((12, 12), 256)
    frame = local_frame(feats, xy, centre=np.array([128.0, 128.0]), radius=80.0)
    basis = frame["basis"]
    assert basis.shape == (64, 64)
    assert np.allclose(basis @ basis.T, np.eye(64), atol=1e-8)
    assert abs(frame["ratios"].sum() - 1.0) < 1e-8


def test_local_frame_falls_back_when_too_few_points():
    feats = np.zeros((144, 16))
    xy = patch_coords((12, 12), 256)
    frame = local_frame(feats, xy, centre=np.array([0.0, 0.0]), radius=1.0)
    assert frame["n"] < 8
    assert np.allclose(frame["basis"], np.eye(16))


def test_split_delta_reconstructs_and_is_orthogonal():
    rng = _rng(5)
    basis = np.linalg.qr(rng.normal(size=(16, 16)))[0].T
    delta = rng.normal(size=16)
    out = split_delta(delta, basis)
    assert np.allclose(out["tangent"] + out["normal"], delta, atol=1e-10)
    # normal part has no projection on the tangent basis
    tan = basis[:8]
    assert np.allclose(tan @ out["normal"], 0.0, atol=1e-9)


# ---------------------------------------------------------------------- path
def test_path_endpoints():
    zn, za = np.zeros(4), np.ones(4)
    assert np.allclose(path_point(zn, za, 0.0), zn)
    assert np.allclose(path_point(zn, za, 1.0), za)
    pts = path_points(zn, za, np.array([0.0, 0.5, 1.0]))
    assert pts.shape == (3, 4)
    assert np.allclose(pts[1], 0.5)


# ------------------------------------------------------- boundary + supports
def _scorer_first_dim(z):
    return np.asarray(z)[:, 0]


def test_first_crossing_interpolates():
    zn = np.array([-1.0, 0.0])
    za = np.array([1.0, 0.0])
    t = first_crossing(_scorer_first_dim, zn, za, tau=0.0)
    assert t is not None and abs(t - 0.5) < 0.02


def test_first_crossing_returns_none_without_crossing():
    zn = np.array([-1.0, 0.0])
    za = np.array([-0.2, 0.0])
    assert first_crossing(_scorer_first_dim, zn, za, tau=0.0) is None


def test_make_supports_keeps_sides():
    zn = np.array([-1.0, 0.0])
    za = np.array([1.0, 0.0])
    out = make_supports(_scorer_first_dim, zn, za, tau=0.0, eps=0.05)
    assert out["ok"] is True
    assert _scorer_first_dim(out["z_neg"][None])[0] < 0.0
    assert _scorer_first_dim(out["z_pos"][None])[0] >= 0.0
    assert out["margin"] > 0.0


def test_make_supports_reports_failure():
    zn = np.array([-1.0, 0.0])
    za = np.array([-0.5, 0.0])
    out = make_supports(_scorer_first_dim, zn, za, tau=0.0)
    assert out["ok"] is False and out["z_neg"] is None


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
    print(f"{len(fns)} PASS")
