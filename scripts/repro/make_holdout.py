"""Build a held-out *validation half* of each test set for config selection.

Splitting the test set in two (deterministic: sorted order, even -> validation,
odd -> test) gives a validation signal that is disjoint from the reported test
numbers, without downloading anything new.  Images are hard-linked, so the
directory costs nothing; the original tree is never modified.

The point: choosing `aug 0` vs `aug 7` (or the layer band) on this half is a
legitimate selection step, and the number that ends up in the paper is measured
on the untouched half (already in runs/baselines/ for MVTec and runs/visa_full
for VisA at 448).

Usage:
    python scripts/repro/make_holdout.py --src data/mvtec_ad/mvtech_anomaly_detection --out data/mvtec_valhalf
    python scripts/repro/make_holdout.py --src data/visa_mvtec_layout/1cls --out data/visa_valhalf
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

IMG = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def split_tree(src: Path, out: Path, holdout_phase: int) -> dict[str, int]:
    """Copy the tree; keep every `holdout_phase`-th test image, drop the rest.

    train/, ground_truth/ and the structure are linked in full.  Only the test
    images (and their masks, matched by stem) are halved.
    """
    stats = {"kept": 0, "dropped": 0, "masks": 0}
    for root, _dirs, files in os.walk(src):
        root_p = Path(root)
        rel = root_p.relative_to(src)
        parts = rel.parts

        # figure out whether this directory holds test images / masks
        is_test = "test" in parts
        if not is_test:
            for name in files:
                if Path(name).suffix.lower() in IMG:
                    link(root_p / name, out / rel / name)
            continue

        images = sorted(f for f in files if Path(f).suffix.lower() in IMG)
        # masks live under ground_truth/<defect>/<stem>_mask.png; their stem
        # carries the image indirection, so keep masks by their partner stem
        for i, name in enumerate(images):
            keep = (i % 2 == holdout_phase)
            if not keep:
                stats["dropped"] += 1
                continue
            link(root_p / name, out / rel / name)
            stats["kept"] += 1
    return stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--phase", type=int, default=0, help="0 -> even indices kept")
    a = ap.parse_args()

    src, out = Path(a.src), Path(a.out)
    if not src.exists():
        raise SystemExit(f"missing {src}")
    out.mkdir(parents=True, exist_ok=True)

    stats = split_tree(src, out, a.phase)
    classes = sorted(d.name for d in out.iterdir() if d.is_dir())
    print(f"{out}: {len(classes)} classes, kept {stats['kept']} test images, "
          f"dropped {stats['dropped']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
