"""Generate docs/LEADERBOARD_GAPS.md: coverage per dataset/metric + protocol caveats."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

CSV = Path("docs/leaderboard.csv")
OUT = Path("docs/LEADERBOARD_GAPS.md")

DATASETS = ["mvtec", "visa", "btad", "mpdd"]
METRICS = ["i_auroc", "p_auroc", "aupro", "aupro_2"]

rows = list(csv.DictReader(CSV.open(encoding="utf-8")))

lines = ["# Leaderboard gaps", "", f"rows: {len(rows)}", ""]
lines.append("## coverage (cells with a number)")
lines.append("")
lines.append("| dataset | image AUROC | pixel AUROC | AUPRO | rows present |")
lines.append("|---|---|---|---|---|")
for d in DATASETS:
    cells = [sum(1 for r in rows if r.get(f"{d}_{m}")) for m in METRICS[:3]]
    present = sum(1 for r in rows if any(r.get(f"{d}_{m}") for m in METRICS))
    lines.append(f"| {d.upper()} | {cells[0]} | {cells[1]} | {cells[2]} | {present} |")

lines += ["", "## rows per track", ""]
for k, v in sorted(Counter(r["track"] for r in rows).items()):
    lines.append(f"- {k}: {v}")

lines += [
    "",
    "## protocol caveats (why some rows are not comparable)",
    "",
    "1. **MUAD rows** (`track=full-muad`): multi-class unified training (Dinomaly CVPR25 App. Table A13).",
    "   Numbers are 3-8 points above class-separated protocols on MVTec/VisA and are NOT directly comparable.",
    "2. **MVTec saturation**: full-shot image AUROC clusters at 99.1-99.9; 1-shot at 97.5-98.1.",
    "   Beating 70% of rows on MVTec image AUROC is therefore not evidence of a better method.",
    "3. **MPDD class-separated full-shot rows are rare** in top venues; MPDD coverage here comes from",
    "   MUAD rows plus zero-shot rows, so MPDD column mixes two protocols.",
    "4. **AUPRO is sparse**: 30-55% of rows per dataset; any AUPRO claim must state how many rows were compared.",
    "5. **backbone confound**: rows differ in backbone (WRN50 / ViT-S / ViT-B / CLIP). Our reproduction fixes ViT-S@448,",
    "   so cross-backbone comparisons are confounded and are flagged in `note`.",
    "",
]

OUT.write_text("\n".join(lines), encoding="utf-8")
print(f"written -> {OUT} ({len(lines)} lines)")
