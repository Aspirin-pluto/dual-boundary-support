"""One-off: replace the stale `ours` rows with the official-pipeline numbers."""

import csv
from pathlib import Path

p = Path("docs/leaderboard.csv")
rows = list(csv.DictReader(open(p, encoding="utf-8")))
cols = list(rows[0].keys())
rows = [r for r in rows if not r["method"].startswith("ours")]


def mk(method, **kw):
    r = {c: "" for c in cols}
    r.update(
        method=method, track="1shot", shot="1", verified="true",
        numbers_official="false", source_locator="our run",
        source_url="https://github.com/Aspirin-pluto/dual-boundary-support",
    )
    r.update(kw)
    return r


rows.append(mk(
    "ours (SubspaceAD baseline, ViT-B/14, l-1..-4, aug7)",
    backbone="DINOv2 ViT-B/14", mvtec_i_auroc="96.87", mvtec_p_auroc="96.81",
    mvtec_aupro="92.89", visa_i_auroc="86.16", btad_i_auroc="94.21",
    note="official SubspaceAD code with our interpolation removed"))
rows.append(mk(
    "ours (SubspaceAD + paired supports)",
    backbone="DINOv2 ViT-B/14", mvtec_i_auroc="96.94", mvtec_p_auroc="96.72",
    mvtec_aupro="92.76",
    note="paired supports replace anchors; sign tests in docs/ABLATION_OFFICIAL.md"))
rows.append(mk(
    "ours (memory readout, ViT-S)",
    backbone="DINOv2 ViT-S/14", mvtec_i_auroc="77.69", mvtec_p_auroc="86.88",
    note="frozen-memory baseline, superseded by the official-pipeline row"))

with open(p, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)
print("rows", len(rows))
