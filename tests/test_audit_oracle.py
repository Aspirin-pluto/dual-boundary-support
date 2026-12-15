"""Plain-assert tests for src/audit_oracle.py (no pytest needed)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import audit_oracle as A  # noqa: E402

PASSED = []


def check(name, cond, detail=""):
    if not cond:
        raise AssertionError(f"FAIL {name} {detail}")
    PASSED.append(name)


def test_blocks_roundtrip():
    rng = np.random.default_rng(0)
    s = rng.normal(size=(56, 56)).astype(np.float32)
    check("blocks_roundtrip", np.array_equal(A.unblocks(A.blocks(s, 28), s.shape, 28), s))


def test_oracle_preserves_multiset():
    rng = np.random.default_rng(1)
    s = rng.normal(size=(56, 56)).astype(np.float32)
    ids = np.zeros((56, 56), np.int32)
    ids[2:4, 2:4] = 1
    ids[10:15, 10:15] = 2
    out = A.oracle(s, ids)
    for bi in range(4):
        b_in = A.blocks(s, 28)[bi]
        b_out = A.blocks(out, 28)[bi]
        check(f"oracle_multiset_{bi}", np.allclose(np.sort(b_in), np.sort(b_out)))


def test_oracle_prioritises_small_component():
    rng = np.random.default_rng(2)
    s = rng.normal(size=(28, 28)).astype(np.float32)
    ids = np.zeros((28, 28), np.int32)
    ids[2:4, 2:4] = 1
    ids[10:15, 10:15] = 2
    out = A.oracle(s, ids)
    rare = out[ids == 1]
    common = out[ids == 2]
    check("oracle_rare_ge_common", rare.min() >= common.max() - 1e-6)
    check("oracle_top_scores_to_rare", abs(rare.min() - np.sort(s.ravel())[-4]) < 1e-6)


def test_weighted_areas_perfect():
    neg = np.zeros(10)
    pos = np.ones(5)
    w = np.ones(5)
    out = A.weighted_areas(neg, pos, w)
    check("p01_perfect", abs(out["P01"] - 100.0) < 1e-12)
    check("p30_perfect", abs(out["P30"] - 100.0) < 1e-12)
    check("pixel_auc_perfect", abs(out["pixel_auc"] - 100.0) < 1e-12)


def test_top_one_percent():
    s = np.arange(100, dtype=np.float64).reshape(10, 10)
    check("top_one_percent", abs(A.top(s) - 99.0) < 1e-12)


def test_size_bin_gap_uses_bin_rows():
    """Regression: each size bin must average only its own band rows."""
    y = np.zeros((3, 64, 64), bool)
    y[1, 20:22, 20:22] = True
    y[2, 20:26, 20:26] = True
    truth = A.Truth(y)
    maps = np.zeros((3, 64, 64), np.float32)
    maps[1][y[1]] = 10
    maps[2][y[2]] = 10
    for i, sl, b, c, g in truth.bands:
        if i == 2:
            flat = maps[i][sl].ravel()
            flat[c] = 10
            maps[i][sl] = flat.reshape(maps[i][sl].shape)
    res, _ = truth.evaluate(maps, np.zeros(3))
    check("size_bin_gap_rows", abs(res["Gap_small"] - 90.0) < 1e-9
          and abs(res["Gap_medium"] - 0.0) < 1e-9,
          f"got small={res.get('Gap_small')} medium={res.get('Gap_medium')}")


if __name__ == "__main__":
    for fn in (
        test_blocks_roundtrip,
        test_oracle_preserves_multiset,
        test_oracle_prioritises_small_component,
        test_weighted_areas_perfect,
        test_top_one_percent,
        test_size_bin_gap_uses_bin_rows,
    ):
        fn()
    print(f"OK {len(PASSED)} checks: {', '.join(PASSED)}")
