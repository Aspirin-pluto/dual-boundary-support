"""Install wheels without pip's unpack step (the sandbox denies pip's temp dirs).

    python scripts/repro/wheel_unpack.py --dest third_party/pylibs pandas kornia

Downloads the matching wheel straight from PyPI through the local proxy and
unzips it into --dest.  Put --dest on PYTHONPATH (or drop it in site-packages).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import ssl
import sys
import urllib.request
import zipfile
from pathlib import Path

PROXY = os.environ.get("DBS_PROXY", "http://127.0.0.1:12450")


def opener():
    ctx = ssl._create_unverified_context()  # noqa: S323 - fixed local proxy
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": PROXY, "https": PROXY}),
        urllib.request.HTTPSHandler(context=ctx),
    )


def wheel_url(pkg: str) -> tuple[str, str]:
    op = opener()
    name, _, pinned = pkg.partition("==")
    api = f"https://pypi.org/pypi/{name}/{pinned}/json" if pinned else f"https://pypi.org/pypi/{name}/json"
    with op.open(api, timeout=120) as r:
        meta = json.load(r)
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    plat = "win_amd64" if platform.system() == "Windows" else "manylinux2014_x86_64"
    cands = []
    for f in meta["urls"]:
        name = f["filename"]
        if not name.endswith(".whl"):
            continue
        py3 = "py3-none-any" in name
        # cp39-abi3 / py3-none-win wheels work on 3.11 too: only the platform must match
        abi3 = "abi3" in name and plat in name
        match = (tag in name and plat in name) or abi3 or (py3 and "any" in name)
        if match:
            cands.append((py3, f["url"]))
    if not cands:
        raise SystemExit(f"no wheel for {pkg} ({tag}/{plat})")
    cands.sort(key=lambda x: x[0])  # platform-specific wheels before pure-python ones
    return meta["info"]["version"], cands[0][1]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="third_party/pylibs")
    ap.add_argument("pkgs", nargs="+")
    a = ap.parse_args(argv)
    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)

    op = opener()
    for pkg in a.pkgs:
        ver, url = wheel_url(pkg)
        whl = dest / f"_dl_{pkg}.whl"
        print(f"[get] {pkg} {ver} {url.rsplit('/', 1)[-1]}")
        with op.open(url, timeout=300) as r:
            whl.write_bytes(r.read())
        with zipfile.ZipFile(whl) as z:
            z.extractall(dest)
        whl.unlink(missing_ok=True)
        print(f"[ok] {pkg} -> {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
