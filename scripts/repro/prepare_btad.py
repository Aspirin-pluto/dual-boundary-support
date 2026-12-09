"""BTAD -> MVTec-style 1-shot layout.

BTAD ships as BTech_Dataset_transformed/<class>/{train/ok, test/{ok,ko}, ground_truth/ko}.
SubspaceAD's mvtec handler wants <root>/<class>/{train/good, test/good, test/bad,
ground_truth/bad/*_mask.png}, so this script streams the zip into that layout and
keeps only `--shot` training images per class (the rest are skipped, not copied).

    python scripts/repro/prepare_btad.py --zip data/external/btad.zip --out data/btad_1shot --shot 1
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
import zipfile
from pathlib import Path

CLASSES = {"01": "01", "02": "02", "03": "03"}
IMG = re.compile(r"\.(png|jpg|jpeg|bmp)$", re.IGNORECASE)


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="data/external/btad.zip")
    ap.add_argument("--out", default="data/btad_1shot")
    ap.add_argument("--shot", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)

    out = Path(a.out)
    if out.exists() and a.force:
        shutil.rmtree(out)
    counts = {}
    with zipfile.ZipFile(a.zip) as z:
        members = [n for n in z.namelist() if n.startswith("BTech_Dataset_transformed/")]
        for name in members:
            parts = name.split("/")
            if len(parts) < 4 or not IMG.search(name):
                continue
            cls, split = parts[1], parts[2]
            if cls not in CLASSES:
                continue
            dest = None
            if split == "train":
                idx = int(re.sub(r"\D", "", Path(name).stem) or 0)
                if idx < a.shot:
                    dest = out / cls / "train" / "good" / Path(name).name
            elif split == "test":
                sub = parts[3]
                folder = {"ok": "good", "ko": "bad"}.get(sub)
                if folder:
                    dest = out / cls / "test" / folder / Path(name).name
            elif split == "ground_truth":
                sub = parts[3]
                if sub == "ko":
                    stem = Path(name).stem
                    dest = out / cls / "ground_truth" / "bad" / f"{stem}_mask.png"
            if dest is None:
                continue
            # SubspaceAD's mvtec reader globs *.png only; BTAD mixes .bmp in
            # classes 01/03, so those images are re-encoded instead of copied.
            if dest.suffix.lower() != ".png":
                dest = dest.with_suffix(".png")
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                with z.open(name) as src:
                    data = src.read()
                if Path(name).suffix.lower() == ".png":
                    dest.write_bytes(data)
                else:
                    from io import BytesIO

                    from PIL import Image

                    Image.open(BytesIO(data)).convert("RGB").save(dest, format="PNG")
            counts[f"{cls}/{dest.relative_to(out / cls).as_posix()}"] = counts.get(
                f"{cls}/{dest.relative_to(out / cls).as_posix()}", 0
            ) + 1

    for cls in sorted({k.split('/')[0] for k in counts}):
        n_train = sum(v for k, v in counts.items() if k.startswith(f"{cls}/train/"))
        n_test = sum(v for k, v in counts.items() if k.startswith(f"{cls}/test/"))
        n_mask = sum(v for k, v in counts.items() if k.startswith(f"{cls}/ground_truth/"))
        print(f"{cls}: train {n_train} test {n_test} masks {n_mask}")
    print(f"written -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
