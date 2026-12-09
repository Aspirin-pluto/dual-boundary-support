"""Summarise the support-augmentation runs on the official SubspaceAD base.

Reads runs/baselines/subspacead_1shot_res448L{arm}_*.csv (class rows + an
"Average" row that is excluded), writes runs/supp_aug/summary.json and a
one-screen table.
"""

from __future__ import annotations

import csv
import glob
import json
from pathlib import Path

ARMS = {"none": "Lnone", "shrink": "Lshrink", "jitter": "Ljitter"}


def load(tag: str):
    files = sorted(glob.glob(f"runs/baselines/subspacead_1shot_res448{tag}_*.csv"))
    if not files:
        raise SystemExit(f"missing results for {tag}")
    rows = [
        r for r in csv.DictReader(open(files[-1], encoding="utf-8"))
        if r["Category"] != "Average"
    ]
    for r in rows:
        for k in ("Image AUROC", "Pixel AUROC", "AU-PRO"):
            r[k] = float(r[k]) if r[k].strip() else float("nan")
    return Path(files[-1]).name, rows


def mean(rows, key):
    vals = [r[key] for r in rows if r[key] == r[key]]
    return 100.0 * sum(vals) / len(vals)


def main() -> int:
    out = {"arms": {}, "paired": {}}
    base_name, base = load(ARMS["none"])
    out["files"] = {"none": base_name}
    out["arms"]["none"] = {k: round(mean(base, k), 4) for k in ("Image AUROC", "Pixel AUROC", "AU-PRO")}

    for arm, tag in ARMS.items():
        if arm == "none":
            continue
        name, rows = load(tag)
        out["files"][arm] = name
        out["arms"][arm] = {k: round(mean(rows, k), 4) for k in ("Image AUROC", "Pixel AUROC", "AU-PRO")}
        by_cat = {r["Category"]: r for r in base}
        d = [(r["Image AUROC"] - by_cat[r["Category"]]["Image AUROC"]) for r in rows if r["Category"] in by_cat]
        dp = [(r["Pixel AUROC"] - by_cat[r["Category"]]["Pixel AUROC"]) for r in rows if r["Category"] in by_cat]
        out["paired"][arm] = {
            "n": len(d),
            "d_image": round(100 * sum(d) / len(d), 4),
            "wins_image": sum(1 for x in d if x > 0),
            "d_pixel": round(100 * sum(dp) / len(dp), 4),
        }

    p = Path("runs/supp_aug/summary.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")

    print("arm      image    pixel   aupro")
    for arm in ("none", "shrink", "jitter"):
        a = out["arms"][arm]
        print(f"{arm:8s} {a['Image AUROC']:7.2f} {a['Pixel AUROC']:7.2f} {a['AU-PRO']:7.2f}")
    for arm, v in out["paired"].items():
        print(f"paired {arm}: dimg {v['d_image']:+.3f} (wins {v['wins_image']}/{v['n']}), dpix {v['d_pixel']:+.3f}")
    print(f"written -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
