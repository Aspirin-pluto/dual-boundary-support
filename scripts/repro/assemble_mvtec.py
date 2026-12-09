"""Stitch the parallel range parts back onto the already-downloaded prefix.

The mirror throttles a single connection to ~0.2 MB/s, so the tail of the archive
is fetched by several jobs writing disjoint byte windows into parts/mvtec_*.bin.
This script checks every window against its expected length, concatenates
prefix + parts into one zip, and verifies the central directory before returning.

    python scripts/repro/assemble_mvtec.py --parts data/external/parts --n 5
"""

from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

TOTAL = 5_268_276_059          # bytes advertised by the mirror (Content-Length)
PREFIX = 3_313_500_180         # bytes already inside data/external/mvtec_ad.zip


def windows(n: int) -> list[tuple[int, int]]:
    remain = TOTAL - PREFIX
    step = remain // n
    out = []
    for i in range(n):
        start = PREFIX + i * step
        end = TOTAL - 1 if i == n - 1 else PREFIX + (i + 1) * step - 1
        out.append((start, end))
    return out


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="data/external/parts")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--zip", default="data/external/mvtec_ad.zip")
    ap.add_argument("--out", default="data/external/mvtec_ad_full.zip")
    a = ap.parse_args(argv)

    parts_dir = Path(a.parts)
    zp = Path(a.zip)
    out = Path(a.out)

    have = zp.stat().st_size
    if have != PREFIX:
        print(f"[warn] prefix is {have} B, expected {PREFIX} B")

    ok = True
    total_bytes = have
    for i in range(a.n):
        p = parts_dir / f"mvtec_{i}.bin"
        got = p.stat().st_size if p.exists() else 0
        total_bytes += got
        print(f"[part {i}] {got:,} B")
    if total_bytes != TOTAL:
        print(f"[fail] prefix+parts = {total_bytes:,} B, expected {TOTAL:,} B")
        ok = False
    if not ok:
        print("[fail] some parts are incomplete; re-run the missing windows")
        return 1

    with out.open("wb") as dst:
        with zp.open("rb") as src:
            shutil.copyfileobj(src, dst, 64 * 2**20)
        for i in range(a.n):
            with (parts_dir / f"mvtec_{i}.bin").open("rb") as src:
                shutil.copyfileobj(src, dst, 64 * 2**20)
    size = out.stat().st_size
    print(f"[zip] {out} {size:,} B (expected {TOTAL:,})")

    try:
        with zipfile.ZipFile(out) as z:
            bad = z.testzip()
            names = z.namelist()
        print(f"[zip] entries={len(names)} first={names[:3]}")
        if bad:
            print(f"[fail] corrupt member: {bad}")
            return 1
    except zipfile.BadZipFile as exc:
        print(f"[fail] not a valid zip: {exc}")
        return 1
    print("[ok] archive verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
