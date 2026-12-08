"""Aggregate the multi-seed C1 runs into the table used in the paper.

Reads runs/c1_multi/seed*.json (one file per seed, produced by run_c1.py with
--out), and reports per class and per arm the mean over seeds, plus a paired
comparison of v7 (direct anchors) against every other arm across classes x seeds.

The paired test is a t-test on the per-class mean of (v7 - arm); with n = 24
pairs (8 classes x 3 seeds) the normal approximation to the t distribution is
accurate to the third decimal, and scipy is not required.

Usage:
    python scripts/repro/aggregate_c1_seeds.py --glob "runs/c1_multi/seed*.json" \
        --out docs/c1_seeds.md --json runs/c1_multi/aggregate.json
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ARMS = ["v7", "v5line", "v7shrink", "v5line015", "v5line075", "v5shuffle", "v5"]
LABEL = {"v7": "direct anchors", "v5line": "line@0.45", "v7shrink": "shrink@0.45",
         "v5line015": "line@0.15", "v5line075": "line@0.75",
         "v5shuffle": "shuffle", "v5": "paired"}


def norm_sf(z: float) -> float:
    """P(Z > z) for the standard normal."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def load(paths):
    rows = []
    for p in paths:
        doc = json.loads(Path(p).read_text(encoding="utf-8"))
        seed = doc.get("args", {}).get("seed", 0)
        for r in doc["rows"]:
            r = dict(r)
            r["seed"] = seed
            rows.append(r)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="runs/c1_multi/seed*.json")
    ap.add_argument("--out", default="docs/c1_seeds.md")
    ap.add_argument("--json", default="runs/c1_multi/aggregate.json")
    ap.add_argument("--metric", default="pixel_ap", choices=["pixel_auroc", "pixel_ap", "image_auroc"])
    args = ap.parse_args(argv)

    paths = sorted(glob.glob(args.glob))
    if not paths:
        print(f"no files match {args.glob}")
        return 1
    rows = load(paths)
    ARMS[:] = [a for a in ARMS if any(r["arm"] == a for r in rows)]
    targets = sorted({r["target"] for r in rows})
    seeds = sorted({r["seed"] for r in rows})
    print(f"{len(paths)} seed files, {len(targets)} classes, {len(seeds)} seeds")

    # per class x arm: mean over seeds
    per_class = defaultdict(lambda: defaultdict(list))
    for r in rows:
        per_class[r["target"]][r["arm"]].append(float(r[args.metric]))

    lines = [f"# C1 across seeds ({len(targets)} classes x {len(seeds)} seeds, metric = {args.metric})", ""]
    head = "| class | " + " | ".join(f"{a} ({LABEL[a]})" for a in ARMS) + " |"
    lines += [head, "|" + "---|" * (len(ARMS) + 1)]
    for t in targets:
        cells = []
        for a in ARMS:
            v = per_class[t].get(a, [])
            cells.append(f"{np.mean(v):.4f} ± {np.std(v):.4f}" if v else "—")
        lines.append(f"| {t} | " + " | ".join(cells) + " |")

    # arm means across all classes x seeds
    lines += ["", "## Mean over classes", "", "| arm | mean | sd over classes | n |", "|---|---|---|---|"]
    summary = {}
    for a in ARMS:
        vals = [float(r[args.metric]) for r in rows if r["arm"] == a and np.isfinite(float(r[args.metric]))]
        if not vals:
            continue
        summary[a] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals)), "n": len(vals)}
        lines.append(f"| {a} ({LABEL[a]}) | {np.mean(vals):.4f} | {np.std(vals):.4f} | {len(vals)} |")

    # paired comparison against v7
    lines += ["", "## Paired comparison vs v7 (direct anchors)", "",
              "| arm | mean diff | sd of diff | t | p (normal approx.) | n pairs |", "|---|---|---|---|---|---|"]
    pair_stats = {}
    for a in ARMS:
        if a == "v7":
            continue
        diffs = []
        for t in targets:
            for s in seeds:
                v7 = [float(r[args.metric]) for r in rows if r["arm"] == "v7" and r["target"] == t and r["seed"] == s]
                va = [float(r[args.metric]) for r in rows if r["arm"] == a and r["target"] == t and r["seed"] == s]
                if v7 and va and np.isfinite(v7[0]) and np.isfinite(va[0]):
                    diffs.append(v7[0] - va[0])
        if not diffs:
            continue
        d = np.array(diffs)
        mean, sd = float(d.mean()), float(d.std(ddof=1))
        t = mean / (sd / math.sqrt(len(d))) if sd > 0 else float("inf")
        p = 2 * norm_sf(abs(t))
        pair_stats[a] = {"mean_diff": mean, "sd_diff": sd, "t": t, "p": p, "n": len(d)}
        lines.append(f"| {a} ({LABEL[a]}) | {mean:+.4f} | {sd:.4f} | {t:.2f} | {p:.3g} | {len(d)} |")

    text = "\n".join(lines) + "\n"
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    print(f"written -> {args.out}")

    if args.json:
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"metric": args.metric, "per_class": {t: dict(v) for t, v in per_class.items()},
                                 "summary": summary, "paired": pair_stats}, indent=1), encoding="utf-8")
        print(f"written -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
