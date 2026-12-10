"""Build a VisA 1-shot index with BOTH test/good and test/bad.

Why: data/index/visa.json only contains anomalous test images (label=1 everywhere),
so image-level AUROC is NaN and pixel AUROC excludes normal pixels. This script
walks the official 1cls layout (train/good, test/good, test/bad, ground_truth/bad)
and writes a complete record list.

Layout expected:
    <root>/<class>/train/good/*.JPG
    <root>/<class>/test/good/*.JPG
    <root>/<class>/test/bad/*.JPG
    <root>/<class>/ground_truth/bad/<stem>.png
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(r"data/VisA_pytorch/1cls")
OUT = Path(r"data/index/visa_full.json")


def main() -> int:
    recs = []
    for cdir in sorted(p for p in ROOT.iterdir() if p.is_dir()):
        cat = cdir.name
        for p in sorted((cdir / "train" / "good").glob("*")):
            recs.append({"category": cat, "split": "train", "label": 0,
                         "path": str(p), "mask": None})
        for p in sorted((cdir / "test" / "good").glob("*")):
            recs.append({"category": cat, "split": "test", "label": 0,
                         "path": str(p), "mask": None})
        gt = cdir / "ground_truth" / "bad"
        for p in sorted((cdir / "test" / "bad").glob("*")):
            cand = gt / f"{p.stem}.png"
            recs.append({"category": cat, "split": "test", "label": 1,
                         "path": str(p), "mask": str(cand) if cand.exists() else None})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(recs, indent=0), encoding="utf-8")
    cats = sorted({r["category"] for r in recs})
    n_test = sum(1 for r in recs if r["split"] == "test")
    n_pos = sum(1 for r in recs if r["split"] == "test" and r["label"] == 1)
    print(f"wrote {OUT} | records {len(recs)} | classes {len(cats)} | test {n_test} (pos {n_pos})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
