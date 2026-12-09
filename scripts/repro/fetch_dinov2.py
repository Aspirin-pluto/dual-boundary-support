"""Download the DINOv2 weights/processor files that SubspaceAD needs, without huggingface_hub.

transformers' AutoImageProcessor cannot resolve through the local proxy on this box, while plain
urllib can, so the three files are fetched directly into a local directory that is then passed as
--model.

    python scripts/repro/fetch_dinov2.py --repo facebook/dinov2-base --out data/tools/dinov2-base
"""

from __future__ import annotations

import argparse
import ssl
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

FILES = ["config.json", "preprocessor_config.json", "model.safetensors"]


def download(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 1000:
        print(f"skip {dst.name} ({dst.stat().st_size/1e6:.0f} MB)")
        return
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    tmp = dst.with_suffix(dst.suffix + ".part")
    total = 0
    for attempt in range(1, 40):
        have = tmp.stat().st_size if tmp.exists() else 0
        headers = {"User-Agent": "Mozilla/5.0"}
        if have:
            headers["Range"] = f"bytes={have}-"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, context=ctx, timeout=90) as r:
                if r.status == 200:
                    total = int(r.headers.get("Content-Length", 0))
                    have = 0
                    tmp.write_bytes(b"")
                elif r.status in (206, 416):
                    cr = r.headers.get("Content-Range", "")
                    total = int(cr.split("/")[-1]) if "/" in cr else total
                with tmp.open("ab") as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
        except Exception as exc:  # noqa: BLE001
            print(f"  retry {attempt}: {type(exc).__name__} at {have/1e6:.0f} MB", flush=True)
            continue
        have = tmp.stat().st_size if tmp.exists() else 0
        if total and have >= total:
            break
    if total and have < total:
        raise RuntimeError(f"incomplete: {have}/{total}")
    tmp.replace(dst)
    print(f"ok {dst.name} {dst.stat().st_size/1e6:.1f} MB")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="facebook/dinov2-base")
    ap.add_argument("--out", default="data/tools/dinov2-base")
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        url = f"https://huggingface.co/{a.repo}/resolve/main/{name}"
        try:
            download(url, out / name)
        except Exception as exc:  # noqa: BLE001
            print(f"FAILED {name}: {exc}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
