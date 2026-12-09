"""Parallel ranged downloader for a single large file.

Why: the serial fetcher moves at 0.3%/min on this link while a single Range probe
reaches 5.6 MB/s, so the bottleneck is per-connection throttling, not the link.
Several disjoint ranges therefore finish the file sooner.

Resumable: the file size on disk is the resume offset, and every chunk is written
at its absolute offset, so an interrupted run continues where it stopped.
"""
from __future__ import annotations

import argparse
import ssl
import threading
import time
import urllib.request
from pathlib import Path

CTX = ssl._create_unverified_context()
LOCK = threading.Lock()
DONE = 0


def head_size(url: str) -> int:
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8", "Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=60, context=CTX) as r:
        cr = r.headers.get("Content-Range", "")
    if "/" not in cr:
        raise RuntimeError(f"no Content-Range from server: {cr!r}")
    return int(cr.rsplit("/", 1)[1])


def worker(url: str, dest: Path, start: int, total: int, chunk: int, idx: int, n: int) -> None:
    global DONE
    fh = open(dest, "r+b")
    off = start + idx * chunk
    try:
        while off < total:
            end = min(off + chunk - 1, total - 1)
            for attempt in range(4):
                try:
                    req = urllib.request.Request(
                        url, headers={"User-Agent": "curl/8", "Range": f"bytes={off}-{end}"})
                    with urllib.request.urlopen(req, timeout=120, context=CTX) as r:
                        data = r.read()
                    if len(data) != end - off + 1:
                        raise IOError(f"short read {len(data)} != {end-off+1}")
                    fh.seek(off)
                    fh.write(data)
                    fh.flush()
                    with LOCK:
                        DONE += len(data)
                    break
                except Exception as exc:  # noqa: BLE001 - retry any transport error
                    if attempt == 3:
                        print(f"[w{idx}] give up at {off}: {type(exc).__name__}", flush=True)
                        return
                    time.sleep(1.5 * (attempt + 1))
            off += chunk * n
    finally:
        fh.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunk-mb", type=int, default=16)
    args = ap.parse_args()

    dest = Path(args.dest)
    total = head_size(args.url)
    start = dest.stat().st_size if dest.exists() else 0
    if start >= total:
        print(f"already complete: {start}/{total}")
        return 0
    if not dest.exists():
        dest.write_bytes(b"")
    with open(dest, "r+b") as fh:
        fh.truncate(start)

    chunk = args.chunk_mb * 1024 * 1024
    print(f"resume at {start/1e6:.0f} MB of {total/1e6:.0f} MB, {args.workers} workers", flush=True)
    t0 = time.time()
    threads = [threading.Thread(target=worker, args=(args.url, dest, start, total, chunk, i, args.workers))
               for i in range(args.workers)]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        time.sleep(15)
        rate = DONE / max(1e-9, time.time() - t0) / 1e6
        print(f"  {dest.stat().st_size/1e6:7.1f} MB  ({rate:4.2f} MB/s this run)", flush=True)
    for t in threads:
        t.join()
    print(f"final size {dest.stat().st_size} / {total}")
    return 0 if dest.stat().st_size == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
