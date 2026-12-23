"""Combine cached R195 model outputs in a fresh, annotation-free job directory."""

from pathlib import Path
import hashlib
import json

import numpy as np
from PIL import Image

from combine import merge

ROOT = Path.cwd()
CODE = ("combine.py", "replay.py")
OUTPUTS = ("bb_scores64.npy", "bb_maps.npy")


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def names(n):
    return ([f'images/support_{t:03d}.JPG' for t in range(5)] +
            [f'images/test_{i:03d}.JPG' for i in range(n)])


def preflight(root):
    if not __debug__:
        raise RuntimeError('Run without -O')
    folder = root/'inputs/impeller'
    manifest = folder/'selected.sha256'
    groups = json.loads((root/'groups.json').read_bytes())
    assert groups == {'impeller': sha(manifest)}
    rows = [x.split('  ', 1) for x in manifest.read_text('utf-8').splitlines()]
    n = len(rows)-5
    assert 1 <= n <= 800, n
    assert [r[1] for r in rows] == names(n)
    support, queries = set(), set()
    for i, (expected, rel) in enumerate(rows):
        img = folder/rel
        assert sha(img) == expected, rel
        with Image.open(img) as im:
            ident = (im.size, hashlib.sha256(im.convert('RGB').tobytes()).hexdigest())
        assert ident not in support, 'Repeated support or support/query overlap: '+rel
        (support if i < 5 else queries).add(ident)
    light = np.load(root/'light.npy', allow_pickle=False, mmap_mode='r')
    assert light.shape == (5,3,n,1024) and light.dtype == np.float32
    assert np.isfinite(light).all()
    config = dict(n=n, distinct_queries=len(queries), groups=groups,
                  light=sha(root/'light.npy'), code={k: sha(Path(__file__).with_name(k)) for k in CODE})
    print('INPUT ok', n, 'queries, repeating', n-len(queries), flush=True)
    return rows, light, config


def spans(n):
    # Keep original pair and four-query batch boundaries, including odd tails.
    # Balance lengths to avoid tiny final jobs and bound the R11 CPU working set.
    groups = (n+191)//192
    size = ((n+4*groups-1)//(4*groups))*4
    return [(i, min(size, n-i)) for i in range(0, n, size)]


def main():
    rows, light, config = preflight(ROOT)
    n = config["n"]
    giant_path = ROOT / "giant_block.npy"
    giant = np.load(giant_path, allow_pickle=False, mmap_mode="r")
    assert giant.shape == (5, n, 48, 48) and np.isfinite(giant).all()
    config["giant"] = sha(giant_path)
    if any((ROOT / f).exists() for f in (*OUTPUTS, "truth.npz", "bb_done.json")):
        raise FileExistsError("Use a fresh score-only job directory")
    scores = np.full((5, n), np.nan, dtype=np.float64)
    maps = np.lib.format.open_memmap(ROOT / "bb_maps.npy", mode="w+",
                                    shape=(5, n, 448, 448), dtype=np.float32)
    for offset, count in spans(n):
        folder = ROOT / f"native_{offset}"
        subset = rows[:5] + rows[5+offset:5+offset+count]
        expected = "".join(f"{r[0]}  {name}\n" for r, name in zip(subset, names(count)))
        actual = (folder / "inputs/impeller/selected.sha256").read_bytes()
        assert expected.encode() == actual, "Native chunk manifest mismatch"
        merge(folder, light, giant, offset, count, maps, scores)
    del maps
    assert np.isfinite(scores).all()
    np.save(ROOT / "bb_scores64.npy", scores, allow_pickle=False)
    stamp = dict(config=config, outputs={k: sha(ROOT/k) for k in OUTPUTS},
                 spans=spans(n), references=5, seeds=[42, 43, 44, 45, 46], rotation_views=30)
    (ROOT / "bb_done.json").write_text(json.dumps(stamp, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
