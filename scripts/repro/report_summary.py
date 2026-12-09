"""Aggregate every number that the stage report quotes into one JSON.

Every value in the report is produced here from the run files, so a table cell
can always be traced back to a JSON/CSV on disk (rule A4).  Pure stdlib.

Usage:
    python scripts/repro/report_summary.py --out runs/report/summary.json
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
from collections import defaultdict
from pathlib import Path

METRICS = ("pixel_auroc", "image_auroc", "pixel_ap")
REF = "v7"


def norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def mean(v):
    v = [x for x in v if x is not None and math.isfinite(x)]
    return sum(v) / len(v) if v else float("nan")


def sd(v):
    v = [x for x in v if x is not None and math.isfinite(x)]
    if len(v) < 2:
        return float("nan")
    m = sum(v) / len(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


def load_runs(pattern: str):
    rows = []
    files = sorted(glob.glob(pattern))
    for p in files:
        doc = json.loads(Path(p).read_text(encoding="utf-8"))
        seed = doc.get("args", {}).get("seed", 0)
        for r in doc.get("rows", []):
            r = dict(r)
            r["seed"] = seed
            rows.append(r)
    return rows, files


def cell(rows, arm, target, seed, metric):
    for r in rows:
        if r["arm"] == arm and r["target"] == target and r["seed"] == seed:
            v = r.get(metric)
            return float(v) if v is not None and math.isfinite(float(v)) else None
    return None


def block(rows, files, ref=REF):
    arms = sorted({r["arm"] for r in rows}, key=lambda a: a)
    targets = sorted({r["target"] for r in rows})
    seeds = sorted({r["seed"] for r in rows})
    out = {"files": files, "arms": arms, "targets": targets, "seeds": seeds, "metrics": {}}
    for m in METRICS:
        per_arm = {}
        for a in arms:
            vals = [float(r[m]) for r in rows
                    if r["arm"] == a and r.get(m) is not None and math.isfinite(float(r[m]))]
            per_arm[a] = {"mean": round(mean(vals), 4), "sd": round(sd(vals), 4), "n": len(vals)}
        paired = {}
        wins = {}
        for a in arms:
            if a == ref:
                continue
            diffs = []
            w = l = t_ = 0
            for t in targets:
                for s in seeds:
                    v_ref = cell(rows, ref, t, s, m)
                    v_a = cell(rows, a, t, s, m)
                    if v_ref is None or v_a is None:
                        continue
                    diffs.append(v_a - v_ref)
                    if v_ref < v_a - 1e-9:
                        w += 1          # arm better than the reference
                    elif v_ref > v_a + 1e-9:
                        l += 1
                    else:
                        t_ += 1
            wins[a] = {"arm_better": w, "ref_better": l, "tie": t_}
            if len(diffs) < 2:
                continue
            d_mean = mean(diffs)
            d_sd = sd(diffs)
            t_stat = d_mean / (d_sd / math.sqrt(len(diffs))) if d_sd > 0 else float("inf")
            paired[a] = {"diff": round(d_mean, 4), "sd": round(d_sd, 4),
                         "t": round(t_stat, 2), "p": float(f"{2 * norm_sf(abs(t_stat)):.3g}"),
                         "n": len(diffs)}
        per_class = defaultdict(dict)
        for t in targets:
            for a in arms:
                vs = [cell(rows, a, t, s, m) for s in seeds]
                per_class[t][a] = round(mean([v for v in vs if v is not None]), 4)

        extra = {}
        for a1, a2 in (("v7shrink", "v7jitter"),):
            if a1 not in arms or a2 not in arms:
                continue
            d = []
            for t in targets:
                for s in seeds:
                    v1, v2 = cell(rows, a1, t, s, m), cell(rows, a2, t, s, m)
                    if v1 is not None and v2 is not None:
                        d.append(v1 - v2)
            if len(d) >= 2:
                dm, dsd = mean(d), sd(d)
                tt = dm / (dsd / math.sqrt(len(d))) if dsd > 0 else float("inf")
                extra[f"{a1}_vs_{a2}"] = {"diff": round(dm, 4), "t": round(tt, 2),
                                          "p": float(f"{2 * norm_sf(abs(tt)):.3g}"), "n": len(d)}
        out["metrics"][m] = {"per_arm": per_arm, "paired_vs_ref": paired,
                             "win_rate": wins, "extra": extra,
                             "per_class": {k: v for k, v in per_class.items()}}
    return out


def read_patchcore(path: Path):
    per, rows = {}, []
    if not path.exists():
        return {"per_class": {}, "mean_image": None, "mean_pixel": None}
    with path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            name = (row.get("Row Names") or "").strip()
            if not name.startswith("mvtec_"):
                continue
            cls = name[len("mvtec_"):]
            try:
                img = float(row["instance_auroc"])
                pix = float(row["full_pixel_auroc"])
            except (TypeError, ValueError):
                continue
            per[cls] = {"image": round(img, 4), "pixel": round(pix, 4)}
            rows.append((img, pix))
    return {"per_class": per,
            "mean_image": round(mean([r[0] for r in rows]), 4) if rows else None,
            "mean_pixel": round(mean([r[1] for r in rows]), 4) if rows else None}


def read_ours(path: Path):
    if not path.exists():
        return {"per_class": {}, "mean_image": None, "mean_pixel": None}
    doc = json.loads(path.read_text(encoding="utf-8"))
    per = {}
    for r in doc.get("rows", []):
        cls = r.get("category") or r.get("target")
        if cls is None:
            continue
        per[cls] = {"image": round(float(r["image_auroc"]), 4),
                    "pixel": round(float(r["pixel_auroc"]), 4)}
    imgs = [v["image"] for v in per.values()]
    pixs = [v["pixel"] for v in per.values()]
    return {"per_class": per, "mean_image": round(mean(imgs), 4) if imgs else None,
            "mean_pixel": round(mean(pixs), 4) if pixs else None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--c1", default="runs/c1_multi/seed*.json")
    ap.add_argument("--abl", default="runs/abl/seed*.json")
    ap.add_argument("--abl2", default="runs/abl2/seed*.json")
    ap.add_argument("--out", default="runs/report/summary.json")
    args = ap.parse_args(argv)

    out = {}
    for key, pattern in (("c1", args.c1), ("abl", args.abl), ("abl2", args.abl2)):
        rows, files = load_runs(pattern)
        out[key] = block(rows, files) if rows else None
        print(f"{key}: {len(rows)} rows from {len(files)} files")

    out["baseline"] = {
        "patchcore_1shot": read_patchcore(Path("docs/runs/patchcore/results_1shot.csv")),
        "patchcore_full": read_patchcore(Path("docs/runs/patchcore/results_full.csv")),
        "ours_1shot": read_ours(Path("runs/base/fewshot_k1_8classes.json")),
    }
    out["provenance"] = {
        "generated_at": os.popen("git log -1 --format=%H").read().strip(),
        "cwd": str(Path.cwd()),
    }
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"written -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
