"""Aggregate any set of official-pipeline benchmark CSVs into one comparison.

Generic version of summarize_supp_aug.py: you pass the baseline CSV and any
number of `name=path` arms, and it writes per-arm means plus per-class paired
deltas against the baseline (with a two-sided sign-test p-value).

    python scripts/repro/summarize_arms.py --base runs/baselines/x_none.csv \
        --arm shrink=runs/baselines/x_shrink.csv --arm jitter=runs/baselines/x_jitter.csv \
        --out runs/arms_visa_a0.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

METRICS = ("Image AUROC", "Pixel AUROC", "AU-PRO")


def load(path: str) -> list[dict]:
    rows = []
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if r["Category"].strip().lower() == "average":
            continue
        for k in METRICS:
            r[k] = float(r[k]) if r.get(k, "").strip() else float("nan")
        rows.append(r)
    return rows


def mean(rows: list[dict], key: str) -> float:
    vals = [r[key] for r in rows if r[key] == r[key]]
    return 100.0 * sum(vals) / len(vals)


def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact sign test; ties are dropped."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--arm", action="append", default=[], help="name=csv")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    base = load(a.base)
    out = {"base": Path(a.base).name, "arms": {}, "paired": {}}
    out["arms"]["base"] = {k: round(mean(base, k), 4) for k in METRICS}

    for spec in a.arm:
        name, path = spec.split("=", 1)
        rows = load(path)
        out["arms"][name] = {k: round(mean(rows, k), 4) for k in METRICS}
        by_cat = {r["Category"]: r for r in base}
        paired = {}
        for k in METRICS:
            d = [r[k] - by_cat[r["Category"]][k] for r in rows if r["Category"] in by_cat]
            wins = sum(1 for x in d if x > 0)
            losses = sum(1 for x in d if x < 0)
            paired[k] = {
                "n": len(d),
                "delta": round(100 * sum(d) / len(d), 4),
                "wins": wins,
                "losses": losses,
                "p": round(sign_test(wins, losses), 4),
            }
        out["paired"][name] = paired

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"{'arm':10s} {'image':>7s} {'pixel':>7s} {'aupro':>7s}   paired vs base (image)")
    for name in ["base"] + [s.split("=")[0] for s in a.arm]:
        m = out["arms"][name]
        extra = ""
        if name != "base":
            p = out["paired"][name]["Image AUROC"]
            extra = f"  d={p['delta']:+.2f} {p['wins']}/{p['wins'] + p['losses']} p={p['p']}"
        print(f"{name:10s} {m['Image AUROC']:7.2f} {m['Pixel AUROC']:7.2f} {m['AU-PRO']:7.2f}{extra}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
