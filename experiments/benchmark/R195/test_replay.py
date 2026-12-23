"""Synthetic cache replay, fingerprint checks and label gating on CPU."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

from replay import names, sha
from spatial import layer, replay


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def run(folder, name, *args, check=True):
    return subprocess.run([sys.executable, "-B", str(Path(__file__).resolve().with_name(name)), *args],
                          cwd=folder, check=check, capture_output=True)


class ReplayTests(unittest.TestCase):
    def test_local_shortlist_matches_full(self):
        x = np.random.default_rng(31).normal(size=(6, 1024, 8)).astype("f")
        x /= np.linalg.norm(x, axis=2, keepdims=True)
        np.testing.assert_allclose(replay(x, 0), layer(x, 0, True)[:, 3], rtol=0, atol=1e-6)

    def test_seal_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = root / "jobs/sample"
            inp = job / "inputs/impeller"
            chunk = job / "native_0"
            src = chunk / "native/impeller"
            (inp / "images").mkdir(parents=True)
            (chunk / "inputs/impeller").mkdir(parents=True)
            src.mkdir(parents=True)
            lines = []
            for k, name in enumerate(names(2)):
                Image.new("RGB", (4, 4), (k * 30, 0, 0)).save(inp / name, "PNG")
                lines.append(f"{sha(inp/name)}  {name}\n")
            for loc in (inp, chunk / "inputs/impeller"):
                (loc / "selected.sha256").write_bytes("".join(lines).encode())
            selected = sha(inp / "selected.sha256")
            write(job / "groups.json", {"impeller": selected})
            levels = np.ones((5, 3, 2, 1024), dtype="f")
            levels[:, 0] = 3
            levels[:, 2] = 2
            np.save(job / "light.npy", levels)
            np.save(job / "giant_block.npy", np.full((5, 2, 48, 48), 4, dtype="f"))
            free = np.ones((2, 448, 448), dtype="f")
            hashes = {}
            for i in range(5):
                f = src / f"ref{i}.npz"
                np.savez(f, Base=free*3, Free=free, bias=np.ones(2))
                hashes[f.name] = sha(f)
            write(src / "done.json", dict(n=2, selected=selected, files=hashes))
            run(job, "replay.py")
            np.testing.assert_allclose(np.load(job / "bb_maps.npy"), 2)
            np.testing.assert_allclose(np.load(job / "bb_scores64.npy"), 2)
            write(root / "private/jobs.json", [dict(id="sample", n=2, dataset="mvtec",
                                                   product="test", selected=selected)])
            mask = root / "mask.png"
            Image.new("L", (3, 3), 255).save(mask)
            write(root / "private/mv.json", [dict(dataset="mvtec", product="test", role="test",
                  i=i, sha256=lines[i+5].split()[0], bad=i, mask=str(mask) if i else None)
                  for i in range(2)])
            score = job / "bb_scores64.npy"
            saved = score.read_bytes()
            score.write_bytes(b"modified")
            bad = run(root, "prepare_truth.py", "sample", check=False)
            self.assertNotEqual(bad.returncode, 0)
            self.assertFalse((job / "truth.npz").exists())
            score.write_bytes(saved)
            run(root, "prepare_truth.py", "sample")
            with np.load(job / "truth.npz") as truth:
                np.testing.assert_array_equal(truth["y"], [0, 1])
                np.testing.assert_array_equal(truth["mask"][:, 0, 0], [0, 1])


if __name__ == "__main__":
    unittest.main()
