"""Compare GLSF (alpha=0.05), global-only (alpha=0), and local-only (alpha=1)
on the final L-reg@448 configuration across seeds 42, 0, 1.

Inputs:
  - runs/local_subspace/fusion_lreg448_{mvtec|visa}_<category>.json (seed 42)
  - runs/local_subspace/seeds/seed0|seed1/fusion_lreg448_*.json
  - runs/local_subspace/seeds/seed42|seed0|seed1/localonly_lreg448_*.json
Output:
  - runs/local_subspace/comparison_localonly_vs_glsf_lreg448.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "runs" / "local_subspace"
METRICS = ["image_auroc", "image_ap", "pixel_auroc", "au_pro"]
SEEDS = ["42", "0", "1"]
DATASETS = {"mvtec": 15, "visa": 12}


def _get_result(results: dict, alpha: str) -> dict:
    for key in (alpha, str(float(alpha))):
        if key in results:
            return results[key]
    raise KeyError(f"alpha={alpha} missing in keys {list(results)}")


def load_fusion(seed: str, prefix: str) -> dict:
    directory = RUNS if seed == "42" else RUNS / "seeds" / f"seed{seed}"
    rows = {}
    for f in sorted(directory.glob(f"fusion_lreg448_{prefix}_*.json")):
        if "last8" in f.name:
            continue
        j = json.loads(f.read_text(encoding="utf-8"))
        rows[j["category"]] = j["results"]
    return rows


def load_localonly(seed: str, prefix: str) -> dict:
    directory = RUNS / "seeds" / f"seed{seed}"
    rows = {}
    for f in sorted(directory.glob(f"localonly_lreg448_{prefix}_*.json")):
        j = json.loads(f.read_text(encoding="utf-8"))
        rows[j["category"]] = j["results"]
    return rows


def dataset_mean(rows: dict, alpha: str) -> dict:
    return {
        m: 100.0 * sum(_get_result(r, alpha)[m] for r in rows.values()) / len(rows)
        for m in METRICS
    }


def compare(rows, a: str) -> dict:
    out = {"dataset": {}, "weighted": {}, "wins": {}}
    for prefix, expected in DATASETS.items():
        ds = rows[prefix]
        out["dataset"][prefix] = {
            "n": len(ds),
            "alpha0": dataset_mean(ds, "0"),
            "alpha005": dataset_mean(ds, "0.05"),
            "alpha1": dataset_mean(ds, "1"),
        }
    for m in METRICS:
        out["weighted"][m] = {
            "alpha0": (out["dataset"]["mvtec"]["alpha0"][m] + out["dataset"]["visa"]["alpha0"][m]) / 2,
            "alpha005": (out["dataset"]["mvtec"]["alpha005"][m] + out["dataset"]["visa"]["alpha005"][m]) / 2,
            "alpha1": (out["dataset"]["mvtec"]["alpha1"][m] + out["dataset"]["visa"]["alpha1"][m]) / 2,
        }
        out["weighted"][m]["glsf_vs_global"] = out["weighted"][m]["alpha005"] - out["weighted"][m]["alpha0"]
        out["weighted"][m]["glsf_vs_local"] = out["weighted"][m]["alpha005"] - out["weighted"][m]["alpha1"]
        out["weighted"][m]["local_vs_global"] = out["weighted"][m]["alpha1"] - out["weighted"][m]["alpha0"]
    for m in METRICS:
        for prefix, expected in DATASETS.items():
            ds = rows[prefix]
            out["wins"][f"{prefix}_{m}"] = {
                "glsf_gt_global": sum(
                    _get_result(r, "0.05")[m] > _get_result(r, "0")[m] for r in ds.values()
                ),
                "glsf_gt_local": sum(
                    _get_result(r, "0.05")[m] > _get_result(r, "1")[m] for r in ds.values()
                ),
                "local_gt_global": sum(
                    _get_result(r, "1")[m] > _get_result(r, "0")[m] for r in ds.values()
                ),
            }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--out", default=str(RUNS / "comparison_localonly_vs_glsf_lreg448.json"))
    args = ap.parse_args()

    all_rows = {s: {"mvtec": {}, "visa": {}} for s in SEEDS}
    missing = []
    for seed in SEEDS:
        for prefix, expected in DATASETS.items():
            fusion = load_fusion(seed, prefix)
            local = load_localonly(seed, prefix)
            all_rows[seed][prefix] = {
                cat: {"fusion": res, "local": local.get(cat)} for cat, res in fusion.items()
            }
            for cat in fusion:
                if cat not in local:
                    missing.append(f"{seed}/{prefix}/{cat}")
    if missing and not args.allow_partial:
        print(f"MISSING {len(missing)} local-only files; first: {missing[:5]}")
        return 2

    out = {"expected_per_seed": sum(DATASETS.values()), "seeds": {}}
    for seed in SEEDS:
        counts = {p: len(all_rows[seed][p]) for p in DATASETS}
        ready = all(len(all_rows[seed][p]) == DATASETS[p] for p in DATASETS)
        ready = ready and all(
            all(v["local"] is not None for v in all_rows[seed][p].values()) for p in DATASETS
        )
        if not ready:
            out["seeds"][seed] = {"counts": counts, "complete": False, "missing": [
                f"{seed}/{p}/{c}" for p in DATASETS for c, v in all_rows[seed][p].items()
                if v["local"] is None
            ]}
            continue
        merged = {p: {c: v["fusion"] | {"1.0": v["local"]["1.0"]} for c, v in all_rows[seed][p].items()}
                  for p in DATASETS}
        s = compare(merged, "1")
        s["counts"] = counts
        s["complete"] = True
        out["seeds"][seed] = s

    complete = [s for s in SEEDS if out["seeds"][s].get("complete")]
    out["complete_seeds"] = complete
    if complete:
        out["aggregate"] = {}
        for m in METRICS:
            out["aggregate"][m] = {}
            for key in ("alpha0", "alpha005", "alpha1", "glsf_vs_global", "glsf_vs_local", "local_vs_global"):
                if key in ("alpha0", "alpha005", "alpha1"):
                    vals = [out["seeds"][s]["weighted"][m][key] for s in complete]
                else:
                    vals = [out["seeds"][s]["weighted"][m][key] for s in complete]
                mean = sum(vals) / len(vals)
                std = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5
                out["aggregate"][m][key] = {"vals": vals, "mean": mean, "std_pop": std}
    out_path = Path(args.out)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({
        "complete_seeds": complete,
        "missing_files": len(missing),
        "seeds": {s: {"counts": out["seeds"][s].get("counts"), "complete": out["seeds"][s].get("complete")} for s in SEEDS},
    }, indent=2))
    for seed in complete:
        w = out["seeds"][seed]["weighted"]
        print(f"seed={seed}")
        for m in METRICS:
            print(
                f"  {m}: global={w[m]['alpha0']:.4f} glsf={w[m]['alpha005']:.4f} local={w[m]['alpha1']:.4f} "
                f"glsf-global={w[m]['glsf_vs_global']:+.4f} glsf-local={w[m]['glsf_vs_local']:+.4f} local-global={w[m]['local_vs_global']:+.4f}"
            )
    if out.get("aggregate"):
        print("aggregate over complete seeds (mean +/- std_pop):")
        for m in METRICS:
            a = out["aggregate"][m]
            print(
                f"  {m}: global={a['alpha0']['mean']:.4f}+/-{a['alpha0']['std_pop']:.4f} "
                f"glsf={a['alpha005']['mean']:.4f}+/-{a['alpha005']['std_pop']:.4f} "
                f"local={a['alpha1']['mean']:.4f}+/-{a['alpha1']['std_pop']:.4f} "
                f"glsf-global={a['glsf_vs_global']['mean']:+.4f} "
                f"glsf-local={a['glsf_vs_local']['mean']:+.4f}"
            )
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
