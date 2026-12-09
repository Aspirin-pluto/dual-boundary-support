"""Chunked HTTP download with per-request Range and resume.

The plain streaming download stalls here: the proxy drops long-lived
connections (WinError 10054) and the reader retries forever at the same offset.
Fetching a bounded chunk per request makes progress monotonic.

    python scripts/repro/fetch_range.py --url https://... --dest data/external/x.zip
"""

from __future__ import annotations

import argparse
import os
import ssl
import sys
import time
import urllib.request
from pathlib import Path

PROXY = os.environ.get("DBS_PROXY", "http://127.0.0.1:12450")


def opener():
    ctx = ssl._create_unverified_context()  # noqa: S323 - fixed local proxy
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": PROXY, "https": PROXY}),
        urllib.request.HTTPSHandler(context=ctx),
    )


def total_size(op, url: str) -> int:
    r = op.open(urllib.request.Request(url, method="HEAD"), timeout=60)
    return int(r.headers.get("Content-Length", 0))


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--chunk-mb", type=int, default=24)
    ap.add_argument("--retries", type=int, default=8)
    ap.add_argument("--start", type=int, default=None,
                    help="byte offset to start at (default: current size of --dest)")
    ap.add_argument("--end", type=int, default=None,
                    help="inclusive last byte (default: end of file)")
    a = ap.parse_args(argv)

    dest = Path(a.dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    op = opener()
    total = total_size(op, a.url)
    chunk = a.chunk_mb * 2**20
    stop = total - 1 if a.end is None else min(a.end, total - 1)
    print(f"[size] {total/2**30:.2f} GiB -> {dest}  window={a.start}:{stop}")

    t0 = time.time()
    with dest.open("ab") as fh:
        while True:
            have = dest.stat().st_size if a.start is None else a.start + dest.stat().st_size
            if have > stop:
                break
            end = min(have + chunk - 1, stop)
            req = urllib.request.Request(a.url, headers={"Range": f"bytes={have}-{end}"})
            for attempt in range(1, a.retries + 1):
                try:
                    with op.open(req, timeout=180) as r:
                        data = r.read()
                    fh.write(data)
                    fh.flush()
                    break
                except Exception as exc:  # noqa: BLE001 - network flake is expected
                    wait = min(2 ** attempt, 30)
                    print(f"  [retry {attempt}] {type(exc).__name__} at {have/2**20:.0f} MB, wait {wait}s")
                    time.sleep(wait)
            else:
                print("[fail] chunk never completed")
                return 1
            if have // (200 * 2**20) != dest.stat().st_size // (200 * 2**20):
                rate = dest.stat().st_size / 2**20 / max(time.time() - t0, 1)
                print(f"  {dest.stat().st_size/2**20:.0f} MB  {rate:.1f} MB/s")
    print(f"[ok] {dest.stat().st_size/2**20:.0f} MB in {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
