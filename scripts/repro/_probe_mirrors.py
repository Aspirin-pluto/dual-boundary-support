"""Probe dataset mirrors from Python (the PowerShell proxy path times out)."""

import json
import ssl
import urllib.request

PROXY = "http://127.0.0.1:12450"
CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE
opener = urllib.request.build_opener(
    urllib.request.ProxyHandler({"http": PROXY, "https": PROXY}),
    urllib.request.HTTPSHandler(context=CTX),
)
urllib.request.install_opener(opener)


def get(url: str, timeout: int = 40) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


for q in ("btad", "mpdd"):
    try:
        data = json.loads(get(f"https://huggingface.co/api/datasets?search={q}&limit=8"))
        print(f"== {q}: {[d['id'] for d in data]}")
    except Exception as exc:  # noqa: BLE001
        print(f"== {q} failed: {type(exc).__name__}: {exc}")

for url in (
    "http://avires.dimi.uniud.it/papers/btad/btad.zip",
    "https://github.com/stepanje/MPDD",
):
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            print(f"{url} -> {r.status} {r.headers.get('Content-Length')}")
    except Exception as exc:  # noqa: BLE001
        print(f"{url} -> {type(exc).__name__}: {exc}")
