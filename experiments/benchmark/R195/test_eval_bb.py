"""Synthetic-only checks. Run with python -B test_eval_bb.py."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import auc, roc_auc_score, roc_curve

from eval_bb import pixel_metrics


class TestBB(unittest.TestCase):
    def test_weighted_roc_oracle(self):
        # Three manually enumerated components: sizes 2 (diagonal), 1, 3.
        m = np.array([[[1, 0, 0, 1], [0, 1, 0, 0]],
                      [[1, 1, 1, 0], [0, 0, 0, 0]]], dtype=np.uint8)
        weights = np.ones_like(m, dtype=float)
        weights[m == 1] = [0.5, 1, 0.5, 1/3, 1/3, 1/3]
        rng = np.random.default_rng(5)
        with tempfile.TemporaryDirectory() as tmp:
            for k in range(24):
                scores = (rng.integers(0, 4, m.shape) if k < 12 else rng.normal(size=m.shape))
                scores = scores.astype(np.float32)
                pix, pro = pixel_metrics(scores, m, tmp)
                self.assertAlmostEqual(pix, roc_auc_score(m.ravel(), scores.ravel()), places=12)
                fp, tp, _ = roc_curve(m.ravel(), scores.ravel(), sample_weight=weights.ravel(),
                                      drop_intermediate=False)
                cut = np.searchsorted(fp, 0.30, side="right")
                expected = auc(np.r_[fp[:cut], 0.30],
                               np.r_[tp[:cut], np.interp(0.30, fp, tp)]) / 0.30
                self.assertAlmostEqual(pro, expected, places=12)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            masks = np.zeros((2, 448, 448), dtype=np.uint8)
            masks[1, :300] = 1  # more than one chunk
            np.savez_compressed(p / "truth.npz", y=np.array([0, 1], dtype=np.uint8), mask=masks)
            scores = np.array([[0, 1], [1, 0], [0, 0], [0, 1], [0, 1]], dtype=float)
            np.save(p / "bb_scores64.npy", scores)
            maps = np.stack([masks, 1-masks, masks*0, masks, masks]).astype(np.float32)
            np.save(p / "bb_maps.npy", maps)
            cmd = [sys.executable, "-B", str(Path(__file__).with_name("eval_bb.py").resolve())]
            subprocess.run(cmd, cwd=p, check=True, capture_output=True)
            rows = json.loads((p / "metrics.json").read_bytes())
            self.assertEqual([r["ref"] for r in rows], list(range(5)))
            for key in ("pixel", "auc"):
                np.testing.assert_allclose([r[key] for r in rows], [100, 0, 50, 100, 100])
            np.testing.assert_allclose([r["pro"] for r in rows], [100, 0, 15, 100, 100])
            self.assertEqual(rows[2]["ap"], 50)
            self.assertEqual(rows[2]["aupr"], 75)
            maps[0, 0, 2, 1] = np.nan
            np.save(p / "bb_maps.npy", maps)
            result = subprocess.run(cmd, cwd=p, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b"Non-finite map score", result.stderr)


if __name__ == "__main__":
    unittest.main()
