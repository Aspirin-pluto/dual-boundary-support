"""Fetch a paper PDF (proxy-aware, no TLS verify) and dump lines around a keyword."""

import argparse
import os
import ssl
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data" / "tools" / "pypdf_lib"))


def fetch(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 50_000:
        return
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, context=ctx, timeout=120) as r, dst.open("wb") as f:
        f.write(r.read())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--grep", nargs="*", default=["BTAD"])
    ap.add_argument("--window", type=int, default=3)
    a = ap.parse_args()

    out = ROOT / "data" / "pdf" / f"{a.name}.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fetch(a.url, out)
    from pypdf import PdfReader

    txt = "\n".join((p.extract_text() or "") for p in PdfReader(str(out)).pages)
    lines = txt.splitlines()
    hits = [i for i, l in enumerate(lines) if any(g.lower() in l.lower() for g in a.grep)]
    seen = set()
    for h in hits:
        lo, hi = max(0, h - a.window), min(len(lines), h + a.window + 1)
        if lo in seen:
            continue
        seen.add(lo)
        print(f"--- line {h} ---")
        for l in lines[lo:hi]:
            print(l.encode("utf-8", "replace").decode("utf-8"))
    print(f"\n[{out}] pages={len(PdfReader(str(out)).pages)} hits={len(hits)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
