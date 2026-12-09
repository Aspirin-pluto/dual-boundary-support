"""Set the `ours` rows to the traceable l8 numbers (CSV evidence in runs/baselines/)."""

import csv
from pathlib import Path

p = Path("docs/leaderboard.csv")
rows = list(csv.DictReader(open(p, encoding="utf-8")))
cols = list(rows[0].keys())
rows = [r for r in rows if not r["method"].startswith("ours")]


def mk(method, **kw):
    r = {c: "" for c in cols}
    r.update(method=method, track="1shot", shot="1", verified="true",
             numbers_official="false", source_locator="our run",
             source_url="https://github.com/Aspirin-pluto/dual-boundary-support",
             backbone="DINOv2 ViT-B/14")
    r.update(kw)
    return r


rows.append(mk(
    "ours (SubspaceAD baseline, l8 aug7)",
    mvtec_i_auroc="97.03", mvtec_p_auroc="96.94", mvtec_aupro="93.16",
    visa_i_auroc="85.78", visa_p_auroc="97.93", visa_aupro="91.80",
    note="official SubspaceAD, layers -1..-8, aug 7; runs/baselines/*_b_l8_*.csv"))
rows.append(mk(
    "ours (SubspaceAD + paired supports, l8 aug7)",
    mvtec_i_auroc="97.04", mvtec_p_auroc="97.58", mvtec_aupro="93.03",
    visa_i_auroc="85.59", visa_p_auroc="97.92", visa_aupro="91.82",
    note="supports replace anchors; sign tests null on both datasets (docs/ABLATION_OFFICIAL.md)"))
rows.append(mk(
    "ours (memory readout, ViT-S)",
    backbone="DINOv2 ViT-S/14", mvtec_i_auroc="77.69", mvtec_p_auroc="86.88",
    note="frozen-memory baseline, superseded by the official-pipeline rows"))

with open(p, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)
print("rows", len(rows))
