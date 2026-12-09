"""Drop superseded `venue=ours` rows, keep one authoritative row per dataset + diagnostics."""

from __future__ import annotations

import csv
from pathlib import Path

CSV = Path("docs/leaderboard.csv")
rows = list(csv.DictReader(CSV.open(encoding="utf-8")))
fields = list(rows[0].keys())

KEEP = {"SubspaceAD (ours-repro)", "ours (memory readout)"}
kept, dropped = [], []
for r in rows:
    if r["venue"] in {"ours", "ours-repro"} and r["method"] not in KEEP:
        dropped.append(r["method"])
        continue
    kept.append(r)

with CSV.open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=fields)
    w.writeheader()
    w.writerows(kept)

# rank of our MVTec row among rows that report MVTec image AUROC
vals = sorted(
    float(r["mvtec_i_auroc"]) for r in kept
    if r.get("mvtec_i_auroc") and r["mvtec_i_auroc"].strip()
)
ours = [float(r["mvtec_i_auroc"]) for r in kept if r["method"] == "SubspaceAD (ours-repro)"][0]
beat = sum(1 for v in vals if v < ours)
print(f"rows {len(rows)} -> {len(kept)}, dropped {len(dropped)}: {dropped}")
print(f"MVTec image: ours {ours:.2f} beats {beat}/{len(vals)-1} = {100*beat/(len(vals)-1):.1f}% of rows")
