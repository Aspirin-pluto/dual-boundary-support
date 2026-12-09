"""Per-class paired comparison between two official benchmark CSVs.

The official `main.py` prints one row per category plus an `Average` row.
Two runs that differ only in the interpolation we inject are paired by
category; the test is an exact two-sided sign test on the per-class
differences (never a pooled t-test: 15 classes is too few for its
normality assumption, and the differences are visibly non-normal).

    python scripts/repro/paired_sign_test.py A.csv B.csv [--label A B] [--metric "Image AUROC"]
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

METRICS = ("Image AUROC", "Pixel AUROC", "AU-PRO")


def read(path: str) -> dict[str, dict[str, float]]:
    rows: dict[str, dict[str, float]] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            cat = (row.get("Category") or "").strip()
            if not cat or cat == "Average":
                continue
            rows[cat] = {m: float(row[m]) for m in METRICS if row.get(m) not in (None, "")}
    if not rows:
        raise SystemExit(f"no category rows in {path}")
    return rows


def sign_test_p(diffs: list[float]) -> tuple[int, int, float]:
    """Exact two-sided sign test; ties are dropped (they carry no sign)."""
    pos = sum(1 for d in diffs if d > 0)
    neg = sum(1 for d in diffs if d < 0)
    n = pos + neg
    if n == 0:
        return pos, neg, 1.0
    k = min(pos, neg)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return pos, neg, min(1.0, 2 * tail)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--label", nargs=2, default=("A", "B"))
    args = ap.parse_args()

    a, b = read(args.a), read(args.b)
    shared = sorted(set(a) & set(b))
    print(f"{args.label[0]} vs {args.label[1]}: {len(shared)} shared categories")
    for m in METRICS:
        pairs = [(a[c][m], b[c][m]) for c in shared if m in a[c] and m in b[c]]
        if not pairs:
            continue
        diffs = [y - x for x, y in pairs]          # B - A
        pos, neg, p = sign_test_p(diffs)
        mean = sum(diffs) / len(diffs)
        print(f"{m:12s} n={len(diffs):2d}  mean d(B-A)={mean:+.3f}  "
              f"{args.label[1]} better in {pos:2d}, worse in {neg:2d}, p={p:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
