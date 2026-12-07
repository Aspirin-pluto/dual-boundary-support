"""Plain-assert test suite (no pytest needed): python tests/test_metrics.py

Rule: every metric in src/metrics.py gets at least one hand-computable case.
If you change a formula, this file must still pass -- that is what keeps the
paper's numbers comparable across weeks.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import metrics as M  # noqa: E402

PASSED = []


def check(name, cond, detail=""):
    if not cond:
        raise AssertionError(f"FAIL {name} {detail}")
    PASSED.append(name)


def test_roc_auc():
    y = np.array([0, 0, 1, 1])
    check("auc_perfect", abs(M.roc_auc(y, np.array([0.1, 0.2, 0.8, 0.9])) - 1.0) < 1e-12)
    check("auc_inverted", abs(M.roc_auc(y, np.array([0.9, 0.8, 0.2, 0.1])) - 0.0) < 1e-12)
    check("auc_all_ties", abs(M.roc_auc(y, np.zeros(4)) - 0.5) < 1e-12)
    # one positive above both negatives, one below -> 2 of 4 pairs correct
    y2 = np.array([0, 0, 1, 1])
    s2 = np.array([0.2, 0.8, 0.9, 0.1])
    check("auc_partial", abs(M.roc_auc(y2, s2) - 0.5) < 1e-12, M.roc_auc(y2, s2))
    # ties count as half: 1 + 1 + 1 + 0.5 = 3.5 of 4 pairs
    s2b = np.array([0.2, 0.8, 0.9, 0.8])
    check("auc_tie_half", abs(M.roc_auc(y2, s2b) - 0.875) < 1e-12, M.roc_auc(y2, s2b))
    check("auc_degenerate_nan", np.isnan(M.roc_auc(np.zeros(4), np.arange(4.0))))


def test_average_precision():
    y = np.array([1, 0, 1, 0])
    s = np.array([0.9, 0.8, 0.7, 0.6])
    check("ap_handcase", abs(M.average_precision(y, s) - (0.5 + 0.5 * 2 / 3)) < 1e-12,
          M.average_precision(y, s))
    check("ap_perfect", abs(M.average_precision(np.array([0, 0, 1, 1]),
                                               np.array([0.1, 0.2, 0.8, 0.9])) - 1.0) < 1e-12)


def test_morphology():
    m = np.zeros((5, 5), bool)
    m[2, 2] = True
    check("dilate_single", M.dilate(m, 1).sum() == 9)
    ones = np.ones((5, 5), bool)
    check("erode_border", M.erode(ones, 1).sum() == 9, M.erode(ones, 1).sum())
    check("erode_single_disappears", M.erode(m, 1).sum() == 0)
    band = M.boundary_band(ones, 1)
    check("band_is_ring", band.sum() == 16, band.sum())


def test_boundary_recall():
    gt = np.zeros((30, 30), bool)
    gt[10:20, 10:20] = True
    check("brecall_perfect", abs(M.boundary_recall(gt, gt, 2) - 1.0) < 1e-12)
    far = np.zeros((30, 30), bool)
    far[0:4, 0:4] = True  # predicted blob far from the real defect
    check("brecall_far_zero", abs(M.boundary_recall(far, gt, 2)) < 1e-12,
          M.boundary_recall(far, gt, 2))


def test_components():
    m = np.zeros((10, 10), bool)
    m[1:3, 1:3] = True
    m[6:8, 6:8] = True
    _, n4 = M.label_components(m, 4)
    check("components_two", n4 == 2)
    diag = np.zeros((5, 5), bool)
    diag[1, 1] = diag[2, 2] = True
    _, n4d = M.label_components(diag, 4)
    _, n8d = M.label_components(diag, 8)
    check("components_4conn", n4d == 2)
    check("components_8conn", n8d == 1)


def test_pro():
    gt = np.zeros((40, 40), bool)
    gt[10:20, 10:20] = True
    pred = gt.astype(np.float64)
    check("aupro_perfect", abs(M.aupro([gt], [pred]) - 1.0) < 1e-9, M.aupro([gt], [pred]))

    half = gt.copy()
    half[10:20, 15:20] = False  # only the left half of the component is predicted
    check("aupro_half", abs(M.aupro([gt], [half.astype(np.float64)]) - 0.5) < 1e-9,
          M.aupro([gt], [half.astype(np.float64)]))

    fpr, pro = M.pro_curve([gt], [pred])
    check("pro_arrays", fpr.size == pro.size and fpr.size > 10)
    # every threshold except the last (t=0, everything positive) has zero FP
    check("pro_fpr_zero_when_perfect", float(np.max(np.abs(fpr[:-1]))) < 1e-12,
          float(np.max(np.abs(fpr[:-1]))))


def test_interval():
    check("coverage_all", M.interval_coverage([0, 1, 2], [1, 2, 3], [0.5, 1.5, 2.5]) == 1.0)
    check("coverage_half", M.interval_coverage([0, 0], [1, 1], [0.5, 5]) == 0.5)


if __name__ == "__main__":
    for fn in [test_roc_auc, test_average_precision, test_morphology,
               test_boundary_recall, test_components, test_pro, test_interval]:
        fn()
    print(f"{len(PASSED)} PASS")
    for name in PASSED:
        print("  ok", name)
