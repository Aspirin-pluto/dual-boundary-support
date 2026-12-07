"""Build a dataset index and print a summary.

Usage:
    python scripts/make_index.py --dataset mvtec --root D:/data/mvtec --out data/index/mvtec.json
    python scripts/make_index.py --dataset visa  --root D:/data/visa  --out data/index/visa.json

The summary is what you paste into the weekly report: it is the cheapest way to
prove the data is actually there and complete before you spend GPU hours.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.index import index_mvtec, index_visa, save_index, summarize  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["mvtec", "visa"], required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    root = Path(args.root)
    if not root.is_dir():
        raise SystemExit(f"dataset root not found: {root}")

    records = index_mvtec(root) if args.dataset == "mvtec" else index_visa(root)
    if not records:
        raise SystemExit("no images found -- check the directory layout (see src/index.py)")

    out = save_index(records, args.out)
    print(f"indexed {len(records)} images -> {out}")
    print(summarize(records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
