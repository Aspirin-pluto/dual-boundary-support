"""Build an 8-view dataset: every MVTec class keeps its test set and gets 8 fixed views of the
single reference image in train/good.

This makes "which views" a controlled variable: argparse-free deterministic views (identity,
hflip, vflip, rot90, rot180, bright, dark, centre crop) so a run can compare selected views
against the official random augmentation at the same budget.

    python scripts/repro/build_view_dataset.py --src data/mvtec_ad/mvtech_anomaly_detection \
        --out data/mvtec_views8
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

from PIL import Image, ImageEnhance


def views(src: Path) -> list:
    w, h = src.size
    return [
        ("v0", src),
        ("v1", src.transpose(Image.FLIP_LEFT_RIGHT)),
        ("v2", src.transpose(Image.FLIP_TOP_BOTTOM)),
        ("v3", src.rotate(90, expand=True)),
        ("v4", src.rotate(180, expand=True)),
        ("v5", ImageEnhance.Brightness(src).enhance(1.25)),
        ("v6", ImageEnhance.Brightness(src).enhance(0.8)),
        ("v7", src.crop((int(0.08 * w), int(0.08 * h), int(0.92 * w), int(0.92 * h))).resize((w, h))),
    ]


def link_or_copy(a: Path, b: Path) -> None:
    b.parent.mkdir(parents=True, exist_ok=True)
    if b.exists():
        return
    try:
        os.link(a, b)
    except OSError:
        shutil.copy2(a, b)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    src, out = Path(a.src), Path(a.out)
    classes = sorted(p.name for p in src.iterdir() if p.is_dir())
    total = 0
    for c in classes:
        s_cls, o_cls = src / c, out / c
        # test / ground_truth are shared, not copied
        for sub in ("test", "ground_truth"):
            if (s_cls / sub).exists():
                shutil.copytree(s_cls / sub, o_cls / sub, dirs_exist_ok=True)
        good = s_cls / "train" / "good"
        refs = sorted(good.glob("*.png")) + sorted(good.glob("*.jpg"))
        refs = refs[:1]
        if not refs:
            print(f"[skip] {c}: no reference image")
            continue
        base = Image.open(refs[0]).convert("RGB")
        (o_cls / "train" / "good").mkdir(parents=True, exist_ok=True)
        for name, im in views(base):
            im.save(o_cls / "train" / "good" / f"{name}.png")
        total += 1
        print(f"[ok] {c}: 8 views from {refs[0].name}")
    print(f"built {total} classes -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
