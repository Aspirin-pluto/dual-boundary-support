"""Where do we stand? Beat fraction per dataset: same-track pool vs all rows."""

from __future__ import annotations

import csv
from pathlib import Path

CSV = Path("docs/leaderboard.csv")
rows = list(csv.DictReader(CSV.open(encoding="utf-8")))
COMPARABLE = {"1shot", "few", "zero"}
DATASETS = ["mvtec", "visa", "btad", "mpdd"]

print("dataset  metric   ours   same-track beat%      all-rows beat%")
for d in DATASETS:
    key = f"{d}_i_auroc"
    values = [(float(r[key]), r["track"]) for r in rows if r.get(key, "").strip()]
    mine = [
        float(r[key]) for r in rows
        if r["venue"] in {"ours", "ours-repro"} and r.get(key, "").strip()
    ]
    if not mine:
        print(f"{d:8s} image    -      (no row)")
        continue
    x = mine[0]
    same = [v for v, t in values if t in COMPARABLE]
    same_beat = sum(1 for v in same if v < x)
    all_beat = sum(1 for v, _ in values if v < x)
    print(
        f"{d:8s} image  {x:6.2f}   {100*same_beat/max(1,len(same)):5.1f}% ({same_beat}/{len(same)})"
        f"        {100*all_beat/max(1,len(values)-1):5.1f}% ({all_beat}/{len(values)-1})"
    )
