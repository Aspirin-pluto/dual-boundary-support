"""Summarise ablation runs into one table (mean over classes).

Every ablation run writes the official benchmark CSV with one row per class plus an
Average row; this script reads several of those files and prints a single table so
the write-up never has to hand-copy numbers between files.

Usage:
    python scripts/repro/summarize_ablation.py --baseline runs/baselines/x.csv \
        runs/baselines/a.csv runs/baselines/b.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def read_avg(path: Path) -> dict:
    rows = list(csv.DictReader(path.read_text(encoding="utf-8-sig").splitlines()))
    if not rows:
        raise SystemExit(f"empty csv: {path}")
    avg = rows[-1]
    return {
        "name": path.stem,
        "n": len(rows) - 1,
        "image": float(avg["Image AUROC"]),
        "pixel": float(avg["Pixel AUROC"]),
        "aupro": float(avg["AU-PRO"]) if avg.get("AU-PRO") not in (None, "") else float("nan"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default=None)
    ap.add_argument("csv", nargs="+")
    args = ap.parse_args()

    results = [read_avg(Path(p)) for p in args.csv]
    ref = read_avg(Path(args.baseline)) if args.baseline else results[0]

    print(f"{'run':<34}{'cls':>4}{'image':>9}{'pixel':>9}{'aupro':>9}{'d_img':>9}")
    for r in results:
        print(f"{r['name'][:33]:<34}{r['n']:>4}{r['image']:>9.4f}{r['pixel']:>9.4f}"
              f"{r['aupro']:>9.4f}{r['image'] - ref['image']:>+9.4f}")
    print(f"\nbaseline: {ref['name']}  image {ref['image']:.4f}  pixel {ref['pixel']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
