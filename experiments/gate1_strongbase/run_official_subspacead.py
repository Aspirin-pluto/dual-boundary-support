"""Run the unmodified official SubspaceAD main.py with a NumPy 2.x compatibility shim.

NumPy 2.4 removed np.trapz; the pinned upstream main.py (SHA-256 recorded in the
paper artifact table) calls np.trapz in AU-PRO computation. This wrapper only
aliases np.trapz to np.trapezoid before executing the upstream file unchanged
via runpy; it does not alter model, data, metrics, or arguments.
"""
from pathlib import Path
import runpy
import sys

import numpy as np

if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid

REPO = Path(__file__).resolve().parents[2]
MAIN = REPO / "third_party" / "SubspaceAD" / "main.py"
sys.path.insert(0, str(REPO / "third_party" / "SubspaceAD" / "src"))
sys.path.insert(0, str(REPO / "third_party" / "SubspaceAD"))
sys.argv = [str(MAIN), *sys.argv[1:]]
runpy.run_path(str(MAIN), run_name="__main__")
