"""Convert the VisA index into the MVTec-style layout expected by the official
PatchCore implementation (amazon-science/patchcore-inspection).

    <root>/<class>/train/good/*.JPG
    <root>/<class>/test/good/*.JPG
    <root>/<class>/test/bad/*.JPG
    <root>/<class>/ground_truth/bad/*.png

Files are hard-linked (same volume) instead of copied: zero extra disk, and the
official loader sees a plain folder tree, so no code inside third_party is
modified.

Usage:
    python scripts/repro/prepare_visa_mvtec.py \
        --index data/index/visa_1cls.json --out D:/data_mvtec_1shot \
        --classes candle,capsules,cashew,chewinggum,fryum,macaroni1,macaroni2,pipe_fryum \
        --shot 1
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path


def link(src: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def save_mask(src: str, dst: Path) -> None:
    """MVTec masks are 0/255; VisA ships 0/1, which the official loader's
    Resize(256) + ToTensor() pipeline silently turns into all-zero masks.
    Rescale to 0/255 so pixel metrics are actually defined."""
    from PIL import Image
    import numpy as np

    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    arr = np.array(Image.open(src))
    if arr.max() <= 1:
        arr = (arr > 0).astype(np.uint8) * 255
    Image.fromarray(arr).save(dst)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--classes", required=True)
    ap.add_argument("--shot", type=int, default=1)
    args = ap.parse_args(argv)

    doc = json.loads(Path(args.index).read_text(encoding="utf-8"))
    recs = doc["records"] if isinstance(doc, dict) else doc
    out = Path(args.out)
    cats = [c.strip() for c in args.classes.split(",")]

    for cat in cats:
        train = [r for r in recs if r["category"] == cat and r["split"] == "train" and r["label"] == 0]
        test = [r for r in recs if r["category"] == cat and r["split"] == "test"]
        if not train or not test:
            print(f"{cat}: skip (train={len(train)}, test={len(test)})")
            continue

        keep = train if args.shot <= 0 else train[: args.shot]
        for r in keep:
            link(r["path"], out / cat / "train" / "good" / Path(r["path"]).name)

        n_bad = 0
        for r in test:
            name = Path(r["path"]).name
            sub = "good" if r["label"] == 0 else "bad"
            link(r["path"], out / cat / "test" / sub / name)
            if r["label"] == 1:
                n_bad += 1
                if r.get("mask"):
                    save_mask(r["mask"], out / cat / "ground_truth" / "bad" / (Path(r["mask"]).name))
        print(f"{cat}: train_good={len(keep)} test_good={len(test) - n_bad} test_bad={n_bad}")

    print(f"written -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
