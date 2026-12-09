"""Three-way backbone comparison on the same PCA pipeline.

Why: VisA is the dataset where this method trails the leaderboard, and two very
different explanations fit the same 7-point gap -- "our backbone is smaller" and
"our pipeline differs from the paper". Running the same PCA code with two
backbones separates them; the official code's own number is the anchor.

Usage:
    python scripts/repro/compare_backbones.py runs/pca_regbase_visa12.json \
        runs/pca_giant_visa12.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

# Anchors copied from the official SubspaceAD run and the paper, both at 1-shot.
ANCHORS = [
    ("official code, ViT-B/14 @448 (2 classes)", 0.9089, 0.9841),
    ("paper, ViT-g/14 @672 (12 classes)", 0.9320, 0.9800),
]


def load(path: Path) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    rows = {r["target"]: r for r in d["rows"]}
    return {
        "name": f"{path.stem} ({d['model'].split('.')[0]}@{d['resolution']})",
        "rows": rows,
        "image": d.get("mean_image_auroc"),
        "pixel": d.get("mean_pixel_auroc"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    args = ap.parse_args()

    runs = [load(Path(p)) for p in args.runs]
    cats = sorted({c for r in runs for c in r["rows"]})

    print(f"{'class':<12}" + "".join(f"{r['name']:>22}" for r in runs))
    for c in cats:
        cells = []
        for r in runs:
            row = r["rows"].get(c)
            cells.append(f"{row['image_auroc']:.4f}/{row['pixel_auroc']:.4f}" if row else "-")
        print(f"{c:<12}" + "".join(f"{x:>22}" for x in cells))

    print("-" * (12 + 22 * len(runs)))
    print(f"{'MEAN':<12}" + "".join(f"{r['image']:.4f}/{r['pixel']:.4f}".rjust(22) for r in runs))
    print()
    print(f"{'reference':<40}{'image':>8}{'pixel':>8}")
    for name, img, pix in ANCHORS:
        print(f"{name:<40}{img:>8.4f}{pix:>8.4f}")
    print()
    print("note: anchors are not like-for-like (different class subsets);")
    print("      only the two local runs above are directly comparable.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
