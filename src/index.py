"""Dataset indexing.

The only job of this module is to turn a dataset directory into a flat list of
records that every later stage consumes, so that no stage ever hard-codes a
dataset layout. Two layouts are supported out of the box:

MVTec-style::

    <root>/<category>/train/good/*.png
    <root>/<category>/test/<defect>/*.png
    <root>/<category>/ground_truth/<defect>/*_mask.png

VisA-style::

    <root>/<category>/Data/Images/Normal/*.JPG
    <root>/<category>/Data/Images/Anomaly/*.JPG
    <root>/<category>/Data/Masks/Anomaly/*.png

Record schema (one dict per image)::

    {"path": str, "mask": str | None, "label": 0 | 1,
     "category": str, "split": "train" | "test", "defect": str | None}
"""
from __future__ import annotations

import json
from pathlib import Path

__all__ = ["index_mvtec", "index_visa", "save_index", "load_index", "summarize"]

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MASK_SUFFIX = "_mask"


def _images(folder: Path):
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT)


def index_mvtec(root: str | Path) -> list[dict]:
    root = Path(root)
    records: list[dict] = []
    for cat_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        category = cat_dir.name
        for img in _images(cat_dir / "train" / "good"):
            records.append(
                dict(path=str(img), mask=None, label=0, category=category,
                     split="train", defect=None)
            )
        test_dir = cat_dir / "test"
        if not test_dir.is_dir():
            continue
        for defect_dir in sorted(p for p in test_dir.iterdir() if p.is_dir()):
            defect = defect_dir.name
            for img in _images(defect_dir):
                mask = None
                if defect != "good":
                    candidate = cat_dir / "ground_truth" / defect / f"{img.stem}{MASK_SUFFIX}.png"
                    if candidate.exists():
                        mask = str(candidate)
                    else:
                        # tolerate the common <name>.png mask naming
                        alt = cat_dir / "ground_truth" / defect / f"{img.stem}.png"
                        mask = str(alt) if alt.exists() else None
                records.append(
                    dict(path=str(img), mask=mask, label=0 if defect == "good" else 1,
                         category=category, split="test", defect=defect)
                )
    return records


def index_visa(root: str | Path) -> list[dict]:
    root = Path(root)
    records: list[dict] = []
    for cat_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        category = cat_dir.name
        images = cat_dir / "Data" / "Images"
        masks = cat_dir / "Data" / "Masks"
        for img in _images(images / "Normal"):
            records.append(dict(path=str(img), mask=None, label=0, category=category,
                                split="train", defect=None))
        for img in _images(images / "Anomaly"):
            mask = masks / "Anomaly" / f"{img.stem}.png"
            records.append(dict(path=str(img), mask=str(mask) if mask.exists() else None,
                                label=1, category=category, split="test", defect="anomaly"))
    return records


def save_index(records: list[dict], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def load_index(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def summarize(records: list[dict]) -> str:
    cats = sorted({r["category"] for r in records})
    test = [r for r in records if r["split"] == "test"]
    anom = [r for r in test if r["label"] == 1]
    with_mask = [r for r in anom if r.get("mask")]
    lines = [
        f"categories : {len(cats)} ({', '.join(cats[:8])}{' ...' if len(cats) > 8 else ''})",
        f"train imgs : {sum(1 for r in records if r['split'] == 'train')}",
        f"test  imgs : {len(test)}  (anomalous {len(anom)}, normal {len(test) - len(anom)})",
        f"anomalous with mask: {len(with_mask)}/{len(anom)}",
    ]
    if len(with_mask) != len(anom):
        lines.append("WARNING: some anomalous test images have no mask -- check ground_truth layout")
    return "\n".join(lines)
