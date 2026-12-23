"""Build the private MVTec AD, MPDD and MVTec LOCO manifest for R195.

Read only existing local PNG files. Match them against the ZIP directories,
exclude validation, block train/test collisions, and retain every test query.
Never send this manifest or the original path names to inference workers.
"""

import argparse
import hashlib
import io
import json
import random
import zipfile
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

PRIVATE = Path.cwd() / "private"
SEEDS = range(42, 47)
# directory, original release archive, ZIP prefix, (products, train, test, anomalous, masks)
SOURCES = {
    "mvtec": ("mvtec_ad/mvtech_anomaly_detection", "external/mvtec_ad_full.zip",
              "mvtech_anomaly_detection", (15, 3629, 1725, 1258, 1258)),
    "mpdd": ("mpdd_mvtec", "tools/datasets/mpdd.zip", "mpdd", (6, 888, 458, 282, 282)),
    "loco": ("tools/datasets/loco_extract/MVTec-LOCO", "tools/datasets/MVTec-LOCO.zip",
             "MVTec-LOCO", (5, 1778, 1568, 993, 1246)),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_split(data, dataset):
    dirname, archive, prefix, expected = SOURCES[dataset]
    root = data / dirname
    files = {}
    groups = defaultdict(lambda: {"train": [], "test": []})
    masks = defaultdict(list)
    validation = 0
    with zipfile.ZipFile(data / archive) as z:
        for member in z.infolist():
            if not member.filename.lower().endswith(".png"):
                continue
            if "\\" in member.filename or ":" in member.filename or ".." in Path(member.filename).parts:
                raise ValueError("Unsafe ZIP entry")
            name = Path(member.filename).relative_to(prefix).as_posix()
            if dataset == "mpdd":
                name = name.replace("/train_good/", "/train/good/").replace("/test_good/", "/test/good/")
            path = root / name
            product, split, kind, *tail = name.split("/")
            if split == "validation" and dataset == "loco" and kind == "good":
                validation += 1
                continue
            if path in files or ".." in name.split("/"):
                raise ValueError(name)
            files[path] = (member.file_size, member.CRC, data / archive, member.filename)
            if split == "ground_truth":
                if dataset == "loco":
                    stem, instance = tail
                    query = stem + ".png"
                else:
                    if len(tail) != 1 or not tail[0].endswith("_mask.png"):
                        raise ValueError(name)
                    query = tail[0].removesuffix("_mask.png") + ".png"
                masks[root / product / "test" / kind / query].append(path)
            elif (split == "test" or (split == "train" and kind == "good")) and len(tail) == 1:
                groups[dataset, product][split].append(path)
            else:
                raise ValueError(name)
    train = [p for g in groups.values() for p in g["train"]]
    test = [p for g in groups.values() for p in g["test"]]
    anomalies = {p for p in test if p.parent.name != "good"}
    counts = len(groups), len(train), len(test), len(anomalies), sum(map(len, masks.values()))
    if counts != expected or set(masks) != anomalies or validation != (305 if dataset == "loco" else 0):
        raise ValueError((dataset, counts, validation, set(masks) ^ anomalies))
    if any(not g["train"] or not g["test"] for g in groups.values()):
        raise ValueError(dataset)
    print(dataset, counts, "validation excluded", validation, flush=True)
    return groups, files, masks


def fingerprint(item):
    path, (size, crc, archive, member) = item
    source = path
    data = path.read_bytes() if path.is_file() else b""
    if len(data) != size or zlib.crc32(data) != crc:
        # Five LOCO masks in the old extraction were binarized in place.
        # Recover the exact release bytes privately, never repair the source tree.
        with zipfile.ZipFile(archive) as z:
            data = z.read(member)
        source = PRIVATE / "original" / member
        source.parent.mkdir(exist_ok=True, parents=True)
        if source.exists():
            if source.read_bytes() != data:
                raise ValueError(f"Changed recovered file: {source}")
        else:
            source.write_bytes(data)
        print("Using original ZIP entry", member, flush=True)
    with Image.open(io.BytesIO(data)) as im:
        if "ground_truth" in path.parts:
            if im.convert("L").getbbox() is None:
                raise ValueError(f"Empty defect mask: {path}")
            return path, (None, None, im.size, source)
        return path, (digest(data), digest(im.convert("RGB").tobytes()), im.size, source)


def reserve(groups, hashes):
    train = [p for g in groups.values() for p in g["train"]]
    tests = [p for g in groups.values() for p in g["test"]]
    blocked, used = set(), set()
    for k, key in enumerate(("sha256", "rgb")):
        targets = Counter(hashes[p][k] for p in tests)
        matches = [p for p in train if hashes[p][k] in targets]
        blocked.update(matches)
        print(key, "train/test overlaps", len(matches), "within-test repeats", len(tests) - len(targets))
        for path in matches:
            print("Excluded", path)
    selected = {}
    for group, g in sorted(groups.items()):
        paths = sorted(g["train"], key=lambda p: p.as_posix().lower())
        selected[group] = []
        for seed in SEEDS:
            candidate = random.Random(seed).sample(paths, 1)[0]
            if candidate in blocked or hashes[candidate][1] in used:
                shuffled = paths.copy()
                random.Random(seed).shuffle(shuffled)
                candidate = next(p for p in shuffled if p not in blocked and hashes[p][1] not in used)
                print("Resampled", group, seed, candidate.name)
            selected[group].append(candidate)
            used.add(hashes[candidate][1])
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    data = args.data.resolve()
    groups, files, masks = {}, {}, {}
    for dataset in SOURCES:
        group, entries, truth = read_split(data, dataset)
        groups.update(group)
        files.update(entries)
        masks.update(truth)
    hashes = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for path, result in pool.map(fingerprint, files.items()):
            hashes[path] = result
            if len(hashes) % 2000 == 0 or len(hashes) == len(files):
                print(f"Checked {len(hashes)}/{len(files)} images and masks", flush=True)
    supports = reserve(groups, hashes)
    manifest = []
    for group, g in sorted(groups.items()):
        dataset, product = group
        root = data / SOURCES[dataset][0]
        queries = sorted(g["test"], key=lambda p: digest(p.relative_to(root).as_posix().encode("utf-8")))
        for role, paths in (("support", supports[group]), ("test", queries)):
            for i, path in enumerate(paths):
                raw, rgb, size, source = hashes[path]
                truth = sorted(masks.get(path, []))
                if any(hashes[m][2] != size for m in truth):
                    raise ValueError(f"Inconsistent mask size: {path}")
                names = [str(hashes[m][3]) for m in truth]
                mask = names if len(names) > 1 else names[0] if names else None
                manifest.append(dict(dataset=dataset, product=product, role=role, i=i, path=str(source),
                                     sha256=raw, rgb=rgb, bad=int(bool(truth)), mask=mask))
    payload = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
    PRIVATE.mkdir(parents=True, exist_ok=True)
    out = PRIVATE / "mv.json"
    if out.exists():
        if out.read_bytes() != payload:
            raise ValueError(f"Refusing to overwrite changed data at {out}")
    else:
        temp = out.with_suffix(".partial")
        temp.write_bytes(payload)
        temp.replace(out)
    print(len(manifest), "images, manifest SHA-256", digest(payload))


if __name__ == "__main__":
    main()
