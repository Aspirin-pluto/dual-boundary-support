"""Build a VisA index from the official split CSV (split_csv/1cls.csv).

Why: the raw VisA folder puts ALL normal images in one place. If you train and
test on that, you are testing on your training pictures -- the score is fake.
The CSV tells us which normal images are for learning (train) and which are for
examining (test).

The parser is column-name tolerant: it looks for an object/category column, a
set/split column, an image column and an optional mask column, and prints the
header it found when something is missing so the fix is one line.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

OBJ_KEYS = ("object", "object_name", "class", "category", "cls")
SET_KEYS = ("set", "split", "subset")
IMG_KEYS = ("image", "img", "image_path", "path", "filename")
MASK_KEYS = ("mask", "mask_path", "gt", "label_path")


def _pick(fieldnames, candidates):
    lowered = {f.lower().strip(): f for f in fieldnames or []}
    for c in candidates:
        if c in lowered:
            return lowered[c]
    return None


def _first_existing(cands):
    for c in cands:
        if c and Path(c).exists():
            return c
    return None


def _resolve(root: Path, category: str, field: str, kind: str):
    """Resolve a CSV path field to a real file.

    VisA's CSV stores paths relative to the dataset root already
    (e.g. ``candle/Data/Images/Normal/0836.JPG``), but some forks store only the
    file name. Try the root-relative form first, then the per-category forms.
    """
    field = field.strip().replace("\\", "/")
    cands = [root / field]
    cands += [
        root / category / "Data" / kind / field,
        root / category / "Data" / kind / "Normal" / field,
        root / category / "Data" / kind / "Anomaly" / field,
    ]
    return _first_existing(cands)


def build(csv_path: Path, root: Path) -> tuple[list[dict], list[str]]:
    problems: list[str] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        cols = reader.fieldnames or []
        c_obj, c_set = _pick(cols, OBJ_KEYS), _pick(cols, SET_KEYS)
        c_img, c_mask = _pick(cols, IMG_KEYS), _pick(cols, MASK_KEYS)
        if not (c_obj and c_set and c_img):
            problems.append(f"unrecognised CSV header: {cols}")
            return [], problems

        records: list[dict] = []
        for row in reader:
            category = (row.get(c_obj) or "").strip()
            split_raw = (row.get(c_set) or "").strip().lower()
            image = (row.get(c_img) or "").strip()
            mask = (row.get(c_mask) or "").strip() if c_mask else ""
            if not category or not image:
                continue

            img_path = _resolve(root, category, image, "Images")
            if img_path is None:
                problems.append(f"missing image: {image}")
                continue

            is_anomaly = "/anomaly/" in f"/{image.lower()}/" or bool(mask)
            mask_path = None
            if mask:
                mask_path = _resolve(root, category, mask, "Masks")
                if mask_path is None:
                    problems.append(f"missing mask: {mask}")

            split = "train" if split_raw.startswith("train") else "test"
            records.append(
                dict(
                    path=str(img_path),
                    mask=str(mask_path) if mask_path else None,
                    label=1 if (is_anomaly and split == "test") else 0,
                    category=category,
                    split=split,
                    defect="anomaly" if is_anomaly else None,
                )
            )
    return records, problems


def table(records: list[dict]) -> str:
    cats = sorted({r["category"] for r in records})
    rows = [("category", "train_norm", "test_norm", "test_anom", "masks")]
    for c in cats:
        sub = [r for r in records if r["category"] == c]
        rows.append((
            c,
            sum(1 for r in sub if r["split"] == "train"),
            sum(1 for r in sub if r["split"] == "test" and r["label"] == 0),
            sum(1 for r in sub if r["split"] == "test" and r["label"] == 1),
            sum(1 for r in sub if r["mask"]),
        ))
    widths = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(str(v).ljust(w) for v, w in zip(r, widths)) for r in rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    records, problems = build(Path(args.csv), Path(args.root))
    if not records:
        print("NO RECORDS")
        for p in problems[:5]:
            print(" ", p)
        return 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"indexed {len(records)} images -> {out}")
    print(table(records))
    if problems:
        print(f"WARN {len(problems)} problems, first 3:")
        for p in problems[:3]:
            print(" ", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
