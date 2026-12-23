"""Stage VisA 1cls locally. Keep the manifest and masks private for evaluation."""

import csv
import os
import hashlib
import io
import json
import random
import re
import tarfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

ROOT = Path.cwd()
ARCHIVE = Path(os.environ.get("R195_VISA", "visa.tar"))
PRIVATE = ROOT / "private"
SPLIT = "a48557e6033318cb90556f706196bc9d247a776a23ea51aecee5a80dd0332995"
SEEDS = range(42, 47)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(data):
    with Image.open(io.BytesIO(data)) as im:
        return digest(data), digest(im.convert("RGB").tobytes()), im.size


def read_index(tar):
    split = tar.extractfile("split_csv/1cls.csv").read()
    if digest(split) != SPLIT:
        raise ValueError("VisA official split SHA-256 differs from R92")
    rows = list(csv.DictReader(io.StringIO(split.decode("utf-8"))))
    counts = Counter((r["split"], r["label"]) for r in rows)
    if counts != {("train", "normal"): 8659, ("test", "normal"): 962, ("test", "anomaly"): 1200}:
        raise ValueError(counts)
    groups = defaultdict(lambda: {"train": [], "test": []})
    index = {}
    for r in rows:
        product, name = r["object"], r["image"]
        folder = "Anomaly" if r["label"] == "anomaly" else "Normal"
        if not re.fullmatch("[a-z0-9_]+", product) or not re.fullmatch(
            fr"{product}/Data/Images/{folder}/[0-9]+\.JPG", name
        ):
            raise ValueError(name)
        expected = name.replace("/Images/", "/Masks/")[:-4] + ".png" if folder == "Anomaly" else ""
        if name in index or r["mask"] != expected:
            raise ValueError(r)
        groups[product][r["split"]].append(name)
        index[name] = r
    if len(groups) != 12:
        raise ValueError(list(groups))
    expected_files = set(index) | {r["mask"] for r in rows if r["mask"]}
    members = [m for m in tar.getmembers() if m.name in expected_files]
    if (len(members) != len(expected_files) or {m.name for m in members} != expected_files
            or any(not m.isfile() for m in members)):
        raise ValueError("Missing or ambiguous archive member")
    return groups, index, {m.name: m for m in members}


def scan(tar, members, index):
    # Read sequentially on the main thread. Workers never seek the shared archive.
    names = [n for n in members if n in index]
    hashes = {}
    with ThreadPoolExecutor(max_workers=10) as pool:
        for start in range(0, len(names), 120):
            batch = names[start:start + 120]
            tasks = [(n, pool.submit(fingerprint, tar.extractfile(members[n]).read())) for n in batch]
            hashes.update((n, task.result()) for n, task in tasks)
            if len(hashes) % 1200 == 0 or len(hashes) == len(names):
                print(f"VisA RGB checks {len(hashes)}/{len(names)}", flush=True)
    return hashes


def references(groups, hashes):
    train = [n for g in groups.values() for n in g["train"]]
    test = [n for g in groups.values() for n in g["test"]]
    blocked = set()
    for k, key in enumerate(("sha256", "rgb")):
        targets = {hashes[n][k] for n in test}
        collisions = [n for n in train if hashes[n][k] in targets]
        blocked.update(collisions)
        print(key, "train/test overlaps", collisions, "within-test repeats", len(test) - len(targets))
    selected = {}
    used_rgb = set()
    for product, g in sorted(groups.items()):
        paths = sorted(g["train"])
        selected[product] = []
        for seed in SEEDS:
            candidate = random.Random(seed).sample(paths, 1)[0]
            if candidate in blocked or hashes[candidate][1] in used_rgb:
                paths_shuffled = paths.copy()
                random.Random(seed).shuffle(paths_shuffled)
                candidate = next(n for n in paths_shuffled if n not in blocked and hashes[n][1] not in used_rgb)
                print("Resampled", product, seed, candidate)
            selected[product].append(candidate)
            used_rgb.add(hashes[candidate][1])
    return selected


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Refusing to overwrite changed data at {path}")
    else:
        path.write_bytes(data)


def main():
    manifest = []
    with tarfile.open(ARCHIVE, "r:") as tar:
        groups, index, members = read_index(tar)
        hashes = scan(tar, members, index)
        supports = references(groups, hashes)
        for product, g in sorted(groups.items()):
            queries = sorted(g["test"], key=lambda n: digest(n.encode("utf-8")))
            for role, names in (("support", supports[product]), ("test", queries)):
                for i, name in enumerate(names):
                    path = PRIVATE / "visa" / product / role / f"{i:04}.JPG"
                    raw, rgb, size = hashes[name]
                    data = tar.extractfile(members[name]).read()
                    if digest(data) != raw:
                        raise ValueError(name)
                    put(path, data)
                    row = index[name]
                    mask = None
                    if row["mask"]:
                        mask = PRIVATE / "visa_masks" / product / f"{i:04}.png"
                        data = tar.extractfile(members[row["mask"]]).read()
                        with Image.open(io.BytesIO(data)) as im:
                            if im.size != size or im.convert("L").getbbox() is None:
                                raise ValueError(f"Unexpected mask geometry or empty mask for {name}")
                        put(mask, data)
                    manifest.append(dict(dataset="visa", product=product, role=role, i=i, path=str(path),
                                         sha256=raw, rgb=rgb, bad=int(row["label"] == "anomaly"),
                                         mask=str(mask) if mask else None))
            print(f"{product}: 5 supports and {len(queries)} tests", flush=True)
    out = PRIVATE / "visa.json"
    payload = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
    put(out, payload)
    print(len(manifest), "images, manifest SHA-256", digest(payload))


if __name__ == "__main__":
    main()
