"""Summarize seeds 42 (existing full run), 0, 1 for final L-reg@448 layers -12..-18 config."""
from __future__ import annotations
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "runs" / "local_subspace"
METRICS = ["image_auroc", "image_ap", "pixel_auroc", "au_pro"]
ALPHAS = ["0.0", "0.01", "0.02", "0.05"]
T1 = {"image_auroc": 92.4, "image_ap": 93.4, "pixel_auroc": 97.5, "au_pro": 92.4}


def load_dir(d: Path) -> dict:
    rows = {}
    for prefix in ("mvtec", "visa"):
        rows[prefix] = {}
        for f in sorted(d.glob(f"fusion_lreg448_{prefix}_*.json")):
            j = json.loads(f.read_text(encoding="utf-8"))
            rows[prefix][j["category"]] = j["results"]
    return rows


def means(rows: dict, a: str) -> dict:
    return {m: 100.0 * sum(r[a][m] for r in rows.values()) / len(rows) for m in METRICS}


def summarize_seed(rows: dict) -> dict:
    out = {"dataset": {}, "weighted": {}}
    for ds, cats in rows.items():
        out["dataset"][ds] = {}
        for a in ALPHAS:
            out["dataset"][ds][a] = means(cats, a)
            if a != "0.0":
                out["dataset"][ds][f"wins_{a}"] = {
                    m: sum(cats[c][a][m] > cats[c]["0.0"][m] for c in cats) for m in METRICS
                }
    for a in ALPHAS:
        out["weighted"][a] = {
            m: (out["dataset"]["mvtec"][a][m] + out["dataset"]["visa"][a][m]) / 2.0 for m in METRICS
        }
        if a != "0.0":
            out["weighted"][f"delta_{a}"] = {
                m: out["weighted"][a][m] - out["weighted"]["0.0"][m] for m in METRICS
            }
    out["ge_t1_count_alpha005"] = sum(out["weighted"]["0.05"][m] >= T1[m] for m in METRICS)
    return out


def main() -> None:
    data = {
        "42": load_dir(RUNS),
        "0": load_dir(RUNS / "seeds" / "seed0"),
        "1": load_dir(RUNS / "seeds" / "seed1"),
    }
    out = {"seeds": {}}
    for seed, rows in data.items():
        s = summarize_seed(rows)
        out["seeds"][seed] = s
        w = s["weighted"]["0.05"]
        d = s["weighted"]["delta_0.05"]
        print(f"seed={seed} n_mvtec={len(rows['mvtec'])} n_visa={len(rows['visa'])}")
        print("  weighted a=.05 " + " ".join(f"{m}={w[m]:.4f}" for m in METRICS))
        print("  delta a=.05 " + " ".join(f"{m}={d[m]:+.4f}" for m in METRICS))
        print(f"  ge_t1_count={s['ge_t1_count_alpha005']}/4")
    # aggregate over the 3 seeds at alpha=0.05
    out["aggregate_alpha005"] = {}
    for m in METRICS:
        vals = [out["seeds"][s]["weighted"]["0.05"][m] for s in ("42", "0", "1")]
        mean = sum(vals) / len(vals)
        std = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5
        out["aggregate_alpha005"][m] = {"vals": vals, "mean": mean, "std_pop": std}
        print(f"agg {m}: vals={[round(v, 4) for v in vals]} mean={mean:.4f} std={std:.4f}")
    (RUNS / "fusion_summary_multiseed_lreg448.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
