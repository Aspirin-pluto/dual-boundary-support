"""Give VisA the layout the official SubspaceAD loader insists on.

`VisADataset` globs `train/good/*.JPG` (uppercase), while our converted root
stores `.png`.  The bytes are irrelevant to the loader (PIL sniffs the format),
so this tool *hard-links* each file under a `.JPG` name instead of re-encoding:
same volume -> instant, no extra disk.

    python scripts/repro/prepare_visa_jpg.py --src data/visa_1shot --dst data/visa_jpg
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

IMG_EXT = {".png", ".jpg", ".jpeg", ".JPG"}


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)                     # hard link: same volume, zero cost
    except OSError:
        shutil.copy2(src, dst)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/visa_1shot")
    ap.add_argument("--dst", default="data/visa_jpg")
    a = ap.parse_args()

    src, dst = Path(a.src), Path(a.dst)
    n_img = n_mask = 0
    for cls_dir in sorted(p for p in src.iterdir() if p.is_dir()):
        cls = cls_dir.name
        for split, sub in (("train", ["good"]), ("test", None)):
            base = cls_dir / split
            if not base.is_dir():
                continue
            defects = sub if sub else [d.name for d in base.iterdir() if d.is_dir()]
            for defect in defects:
                d = base / defect
                if not d.is_dir():
                    continue
                for img in d.iterdir():
                    if img.suffix not in IMG_EXT:
                        continue
                    link_or_copy(img, dst / cls / split / defect / f"{img.stem}.JPG")
                    n_img += 1
        gt = cls_dir / "ground_truth"
        if gt.is_dir():
            for mask in gt.rglob("*.png"):
                rel = mask.relative_to(cls_dir)
                # the official loader looks for "<test-stem>.png"; our masks are named
                # "<test-stem>_mask.png", so drop the suffix instead of faking a name
                stem = mask.stem[:-5] if mask.stem.endswith("_mask") else mask.stem
                link_or_copy(mask, dst / cls / rel.parent / f"{stem}.png")
                n_mask += 1
    print(f"linked {n_img} images (as .JPG) and {n_mask} masks into {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
