"""Fetch a paper PDF and grep it for a results row.

The leaderboard must be checkable: every number needs a page and a table. PDFs
cannot be fetched by the built-in web tools, so this script downloads through
the local proxy and extracts text with pypdf (unpacked under data/tools).

    set PYTHONPATH=data/tools/pypdf_lib
    python scripts/repro/verify_numbers.py --arxiv 2405.14325 --grep Dinomaly

It prints, for every page that matches, the page number and the matching lines
with their neighbours, so a row can be copied into docs/leaderboard.csv with a
real `source_locator`.
"""

from __future__ import annotations

import argparse
import os
import re
import ssl
import sys
import urllib.request
from pathlib import Path

PROXY = os.environ.get("DBS_PROXY", "http://127.0.0.1:12450")
CACHE = Path("data/papers")


def _opener():
    # the local proxy re-signs TLS, so certificate verification cannot succeed
    ctx = ssl._create_unverified_context()  # noqa: S323 - fixed local proxy
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": PROXY, "https": PROXY}),
        urllib.request.HTTPSHandler(context=ctx),
    )


def fetch_pdf(arxiv_id: str) -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    dest = CACHE / f"{arxiv_id.replace('/', '_')}.pdf"
    if dest.exists() and dest.stat().st_size > 10000:
        return dest
    url = f"https://arxiv.org/pdf/{arxiv_id}"
    print(f"[get] {url}")
    with _opener().open(urllib.request.Request(url, headers={"User-Agent": "curl/8"}), timeout=120) as r:
        dest.write_bytes(r.read())
    print(f"[ok] {dest} {dest.stat().st_size/2**20:.1f} MB")
    return dest


def page_texts(pdf: Path) -> list[str]:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf))
    return [(p.extract_text() or "") for p in reader.pages]


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--arxiv", required=True)
    ap.add_argument("--grep", default="")
    ap.add_argument("--pages", default="", help="e.g. 5-8; default: all matching pages")
    ap.add_argument("--context", type=int, default=2)
    ap.add_argument("--dump", action="store_true", help="write the whole text next to the pdf")
    a = ap.parse_args(argv)

    pdf = fetch_pdf(a.arxiv)
    texts = page_texts(pdf)
    if a.dump:
        out = pdf.with_suffix(".txt")
        out.write_text("\n".join(f"[[page {i+1}]]\n{t}" for i, t in enumerate(texts)),
                       encoding="utf-8")
        print(f"[dump] {out}")
    pat = re.compile(a.grep, re.I) if a.grep else None
    lo, hi = 1, len(texts)
    if a.pages:
        lo, hi = (int(x) for x in a.pages.split("-"))

    for i in range(lo - 1, min(hi, len(texts))):
        lines = [ln.strip() for ln in texts[i].splitlines() if ln.strip()]
        if pat is None:
            hits = range(len(lines))
        else:
            hits = [j for j, ln in enumerate(lines) if pat.search(ln)]
        if not hits:
            continue
        print(f"\n===== page {i + 1} =====")
        shown = set()
        for j in hits[:6]:
            for k in range(max(0, j - a.context), min(len(lines), j + a.context + 1)):
                if k in shown:
                    continue
                shown.add(k)
                print(("  " if k == j else "  ") + lines[k][:180])
    return 0


if __name__ == "__main__":
    sys.exit(main())

