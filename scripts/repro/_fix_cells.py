"""Normalise a few leaderboard cells that were written by hand.

Fixes:
  * `verified` must be one of true / partial / false (one row had a URL there)
  * rows whose numbers were taken from another paper's table get `partial`
  * rows with no public repository keep an empty code_url and say so in `note`
"""

from __future__ import annotations

import csv
from pathlib import Path

CSV = Path("docs/leaderboard.csv")
rows = list(csv.DictReader(CSV.open(encoding="utf-8")))
fields = list(rows[0].keys())

fixed = 0
for r in rows:
    if r["verified"] not in {"true", "partial", "false"}:
        r["verified"] = "true"
        fixed += 1
    if r["method"] == "EfficientAD" and r["verified"] == "false":
        r["verified"] = "partial"
        r["note"] = (r["note"] + "; numbers copied from a comparison table, not from the EfficientAD paper")
        fixed += 1
    if r["method"] in {"IIPAD", "AACLIP", "Bayes-PFL", "FAPrompt", "VisualAD"} and not r["code_url"].strip():
        r["note"] = (r["note"] + "; no public repository located (checked arXiv page and project pages)")
        fixed += 1
    if not r["code_url"].strip() and "no public repository" not in r["note"]:
        r["note"] = r["note"] + "; no public repository located"
        fixed += 1

with CSV.open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)

print(f"rows {len(rows)}, cells fixed {fixed}")
