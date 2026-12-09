"""Download the external datasets used by the leaderboard / comparison table.

Kept separate from run_*.py: this only fetches and unpacks archives, it never
touches the model code.  Downloads go through the local HTTP proxy because the
sandbox has no direct egress.

    python scripts/repro/fetch_datasets.py --name mvtec   --out data/external
    python scripts/repro/fetch_datasets.py --name btad    --out data/external
    python scripts/repro/fetch_datasets.py --name mpdd    --out data/external
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

PROXY = os.environ.get("DBS_PROXY", "http://127.0.0.1:12450")

SOURCES = {
    "mvtec": (
        "https://hf-mirror.com/datasets/hdtech/mvtech_anomaly_detection/resolve/main/mvtech_anomaly_detection.zip",
        "mvtec_ad.zip",
    ),
    "btad": (
        "http://avires.dimi.uniud.it/papers/btad/btad.zip",
        "btad.zip",
    ),
    "mpdd": (
        "https://hf-mirror.com/datasets/meksamiao/mpdd/resolve/main/MPDD.zip",
        "mpdd.zip",
    ),
}


def _opener():
    handler = urllib.request.ProxyHandler({"http": PROXY, "https": PROXY})
    return urllib.request.build_opener(handler)


def download(url: str, dest: Path, chunk: int = 8 << 20) -> None:
    """Resumable chunked download.

    Plain streaming stalled at 0 bytes behind the proxy, so every request asks
    for an explicit byte range and the file grows monotonically; a stalled
    chunk is retried instead of restarting the whole archive.
    """
    tmp = dest.with_suffix(dest.suffix + ".part")
    have = tmp.stat().st_size if tmp.exists() else 0
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] {dest.name} already present ({dest.stat().st_size/2**20:.0f} MB)")
        return
    print(f"[get] {url} (resume at {have/2**20:.0f} MB)")
    t0 = time.time()
    attempts = 0
    while True:
        req = urllib.request.Request(
            url,
            headers={"Range": f"bytes={have}-{have + chunk - 1}", "User-Agent": "curl/8"},
        )
        try:
            with _opener().open(req, timeout=90) as r:
                buf = r.read()
        except Exception as exc:  # noqa: BLE001 - retried below
            attempts += 1
            if attempts > 8:
                raise
            print(f"  [retry {attempts}] {type(exc).__name__}: {str(exc)[:80]}")
            time.sleep(3 + 3 * attempts)
            continue
        if not buf:
            break
        with tmp.open("ab") as f:
            f.write(buf)
        have += len(buf)
        attempts = 0
        print(f"  {have/2**20:7.0f} MB  {time.time()-t0:5.0f}s", flush=True)
        if len(buf) < chunk:
            break
    tmp.replace(dest)
    print(f"[ok] {dest.name} {dest.stat().st_size/2**20:.0f} MB in {time.time()-t0:.0f}s")


def extract(zip_path: Path, out_dir: Path) -> None:
    marker = out_dir / f".{zip_path.stem}.done"
    if marker.exists():
        print(f"[skip] {zip_path.stem} already extracted")
        return
    print(f"[unzip] {zip_path.name} -> {out_dir}")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_dir)
    marker.write_text("ok", encoding="utf-8")
    print(f"[ok] extracted {zip_path.stem}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, choices=sorted(SOURCES))
    ap.add_argument("--out", default="data/external")
    ap.add_argument("--keep-zip", action="store_true")
    a = ap.parse_args(argv)

    url, fname = SOURCES[a.name]
    out_dir = Path(a.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / fname

    download(url, zip_path)
    extract(zip_path, out_dir)
    if not a.keep_zip:
        zip_path.unlink(missing_ok=True)
        print("[rm] removed archive to save space")
    return 0


if __name__ == "__main__":
    sys.exit(main())
