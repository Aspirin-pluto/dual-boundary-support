"""Published evidence must reconcile without downloads, weights or test labels."""
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]


class TestPublishedProgress(unittest.TestCase):
    def check_script(self, script):
        subprocess.run([sys.executable, "-B", str(ROOT / script)], cwd=ROOT, check=True)

    def test_audit_transfer_and_costs(self):
        self.check_script("scripts/repro/verify_r187_r193.py")

    def test_cases(self):
        self.check_script("experiments/review/R194/verify.py")

    def test_benchmark(self):
        self.check_script("scripts/repro/verify_r195.py")
        self.check_script("experiments/benchmark/R195/check_sources.py")


if __name__ == "__main__":
    unittest.main()
