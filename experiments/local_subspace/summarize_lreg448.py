"""Summarize L-reg@448 full fusion sweep files fusion_lreg448_<mvtec|visa>_<category>.json."""
from __future__ import annotations
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "runs" / "local_subspace"
METRICS = ["image_auroc", "image_ap", "pixel_auroc", "au_pro"]
ALPHAS = ["0.0", "0.01", "0.02", "0.05"]


def load(ds: str, prefix: str) -> dict:
    rows = {}
    for f in sorted(RUNS.glob(f"fusion_lreg448_{prefix}_*.json")):
        j = json.loads(f.read_text())
        rows[j["category"]] = j["results"]
    return rows


def means(rows: dict, a: str) -> dict:
    return {m: 100.0 * sum(rows[c][a][m] for c in rows) / len(rows) for m in METRICS}


def main() -> None:
    data = {"mvtec_ad": load("mvtec_ad", "mvtec"), "visa": load("visa", "visa")}
    out = {"dataset": {}, "weighted": {}, "acceptance": {}}
    for ds, rows in data.items():
        print(f"dataset={ds} category_count={len(rows)}")
        out["dataset"][ds] = {}
        for a in ALPHAS:
            vals = means(rows, a)
            out["dataset"][ds][a] = vals
            print(f"  alpha={a} " + " ".join(f"{m}={vals[m]:.4f}" for m in METRICS))
            if a != "0.0":
                wins = {
                    m: sum(rows[c][a][m] > rows[c]["0.0"][m] for c in rows) for m in METRICS
                }
                print("    wins " + " ".join(f"{m}={wins[m]}/{len(rows)}" for m in METRICS))
                out["dataset"][ds][f"wins_{a}"] = wins
    print("WEIGHTED (equal dataset weight):")
    base_weighted = None
    for a in ALPHAS:
        vals = {}
        for m in METRICS:
            vals[m] = (means(data["mvtec_ad"], a)[m] + means(data["visa"], a)[m]) / 2.0
        out["weighted"][a] = vals
        print(f"  alpha={a} " + " ".join(f"{m}={vals[m]:.4f}" for m in METRICS))
        if a == "0.0":
            base_weighted = vals
        else:
            delta = {m: vals[m] - base_weighted[m] for m in METRICS}
            out["weighted"][f"delta_{a}"] = delta
            print("    delta " + " ".join(f"{m}={delta[m]:+.4f}" for m in METRICS))
    # Acceptance check per alpha (pre-registered validation gates).
    t1 = {"image_auroc": 92.4, "image_ap": 93.4, "pixel_auroc": 97.5, "au_pro": 92.4}
    for a in ALPHAS[1:]:
        w = out["weighted"][a]
        d = out["weighted"][f"delta_{a}"]
        checks = {
            "weighted_delta_all_positive": all(d[m] > 0 for m in METRICS),
            "both_datasets_image_not_below": all(
                out["dataset"][ds][a]["image_auroc"] >= out["dataset"][ds]["0.0"]["image_auroc"]
                and out["dataset"][ds][a]["image_ap"] >= out["dataset"][ds]["0.0"]["image_ap"]
                for ds in data
            ),
            "weighted_absolute_ge_t1_baseline": all(w[m] >= t1[m] for m in METRICS),
            "mvtec_wins_ge_9_of_15": all(
                out["dataset"]["mvtec_ad"][f"wins_{a}"][m] >= 9 for m in METRICS
            ),
            "visa_wins_ge_7_of_12": all(
                out["dataset"]["visa"][f"wins_{a}"][m] >= 7 for m in METRICS
            ),
        }
        out["acceptance"][a] = checks
        print(f"acceptance alpha={a}: " + " ".join(f"{k}={v}" for k, v in checks.items()))
    out_path = RUNS / "fusion_summary_lreg448.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
