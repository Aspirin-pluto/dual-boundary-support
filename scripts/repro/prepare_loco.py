"""Build an MVTec-format link tree for MVTec LOCO from the MMAD zip layout.

Source layout (MVTec-LOCO/<cat>/):
  train/good/*.png, test/good/*.png, test/logical_anomalies/*.png, test/structural_anomalies/*.png
  ground_truth/<defect>/<stem>/<stem>.png
Target layout (data/loco_mvtec/<cat>/):
  train/good, test/good, test/<defect>, ground_truth/<defect>/<stem>.png  (flat, so AnomalyDINO finds it)

Hardlinks only; no image is copied or re-encoded. The .txt caption files are skipped.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

SRC = Path("data/tools/datasets/loco_extract/MVTec-LOCO")
DST = Path("data/loco_mvtec")
DEFECTS = ("logical_anomalies", "structural_anomalies")


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        import shutil

        shutil.copy2(src, dst)


def main() -> None:
    if not SRC.is_dir():
        sys.exit(f"missing {SRC}")
    n = 0
    for cat_dir in sorted(p for p in SRC.iterdir() if p.is_dir()):
        cat = cat_dir.name
        for split in ("train/good", "test/good"):
            for p in (cat_dir / split).glob("*.png"):
                link(p, DST / cat / split / p.name)
                n += 1
        for defect in DEFECTS:
            for p in (cat_dir / "test" / defect).glob("*.png"):
                link(p, DST / cat / "test" / defect / p.name)
                n += 1
            gt = cat_dir / "ground_truth" / defect
            if not gt.is_dir():
                continue
            for sample_dir in gt.iterdir():
                if not sample_dir.is_dir():
                    continue
                mask = sample_dir / f"{sample_dir.name}.png"
                if mask.exists():
                    link(mask, DST / cat / "ground_truth" / defect / f"{sample_dir.name}.png")
                    n += 1
    print(f"linked {n} files into {DST}")


if __name__ == "__main__":
    main()
