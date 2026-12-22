"""Run the standalone aggregate and algorithm checks used by the research release."""
import csv
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


class Release(unittest.TestCase):
    def test_reports(self):
        for script in ("verify_upgrade.py", "verify_decision.py"):
            subprocess.run([sys.executable, "-I", "-S", "-B", "scripts/repro/" + script],
                           cwd=ROOT, check=True)

    def test_transfer(self):
        folder = ROOT / "research/results/transfer"
        with (folder / "products.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        parts = [r for r in rows if r["product"] != "wood"]
        self.assertEqual(len(rows), 4)
        self.assertEqual({x['product'] for x in rows}, {'impeller','mbody','mhead','vad'})
        totals = {k: sum(float(r[k]) for r in parts) for k in (
            "images", "bad", "A_approved", "B_pass", "B_down", "B_short",
            "B_down_configs", "B_near_down_configs", "BB_hits", "Lift_hits",
            "FactorSlots_hits", "A_exact", "A_count", "A_factor")}
        self.assertEqual(list(totals.values()), [
            448, 237, 5, 1, 3, 1, 4, 40, 230, 230, 230, 274, 277, 275])
        with (folder / "localization.csv").open(encoding="utf-8") as f:
            all_maps = {x["arm"]: x for x in csv.DictReader(f) if x["group"] == "All"}
        self.assertAlmostEqual(float(all_maps["Raw"]["delta_pro"]), -0.5360, places=4)
        self.assertAlmostEqual(float(all_maps["Raw"]["delta_pixel"]), 0.1098, places=4)


if __name__ == "__main__":
    unittest.main()
