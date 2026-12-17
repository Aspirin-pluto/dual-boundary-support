"""Aggregate per-category fusion_alpha_<dataset>_<category>.json files.

Usage: python experiments/local_subspace/summarize_fusion.py mvtec_ad|visa
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATASET = sys.argv[1]
PREFIX = {"mvtec_ad": "mvtec", "visa": "visa"}.get(DATASET, DATASET)
RUNS = REPO / "runs" / "local_subspace"
FILES = sorted(RUNS.glob(f"fusion_alpha_{PREFIX}_*.json"))
METRICS = ["image_auroc", "image_ap", "pixel_auroc", "au_pro"]

rows = {}
for f in FILES:
    j = json.loads(f.read_text())
    cat = j["category"]
    for a, r in j["results"].items():
        rows.setdefault(float(a), {})[cat] = r

print(f"dataset={DATASET} categories={len(FILES)}")
summary = {}
for a in sorted(rows):
    cats = rows[a]
    if len(cats) != len(FILES):
        print(f"WARNING alpha={a} categories={len(cats)} expected={len(FILES)}")
    means = {m: 100.0 * sum(v[m] for v in cats.values()) / len(cats) for m in METRICS}
    summary[str(a)] = {"n": len(cats), "means": means}
    print(f"alpha={a:g} n={len(cats)} " + " ".join(f"{m}={means[m]:.4f}" for m in METRICS))

base_a = min(rows)
base = rows[base_a]
print("pairwise wins vs alpha=0 (categories where higher is better):")
for a in sorted(rows):
    if a == base_a:
        continue
    cats = rows[a]
    wins = {m: sum(cats[c][m] > base[c][m] for c in cats) for m in METRICS}
    print(f"alpha={a:g} wins/ties " + " ".join(f"{m}={wins[m]}/{len(cats)}" for m in METRICS))
out = REPO / "runs" / "local_subspace" / f"fusion_summary_{DATASET}.json"
out.write_text(json.dumps({"dataset": DATASET, "n": len(FILES), "summary": summary}, indent=2), encoding="utf-8")
print(f"wrote {out}")
