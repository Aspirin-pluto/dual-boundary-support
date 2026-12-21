"""Audit the published evidence and rebuild the R13–R18 comparison. Standard library only."""
import argparse
import csv
import gzip
import io
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "research" / "results"
METRICS = ("image_auroc", "image_ap", "pixel_auroc", "au_pro")
SIZES = {"development": 10, "history": 3, "transfer": 4}
ARMS = {13: 23, 14: 18, 15: 9, 16: 7, 17: 15, 18: 7}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def close(actual, expected, where, tol=1e-6):
    check(abs(actual - float(expected)) <= tol, f"{where}: {actual} != {expected}")


def image_metrics(pairs):
    """AUROC with half credit for ties, non-interpolated AP, FPR at recall >= 90%."""
    pos = [s for s, label in pairs if label]
    neg = [s for s, label in pairs if not label]
    check(pos and neg and all(math.isfinite(s) for s, _ in pairs), "Invalid score sample")
    auc = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))
    ap = mean(sum(p >= a for p in pos) / sum(s >= a for s, _ in pairs) for a in pos)
    threshold = sorted(pos)[-math.ceil(0.9 * len(pos))]
    return 100 * auc, 100 * ap, 100 * sum(b >= threshold for b in neg) / len(neg)


def audit_table():
    rows = read(DATA / "T1/cells.csv")
    check(len({(r["method"], r["dataset"], r["metric"]) for r in rows}) == 96, "T1 keys")
    counts = Counter(r["source"] for r in rows)
    check(counts == dict(literature=42, missing=22, official_rerun=16, local_baseline=16), counts)
    table = (ROOT / "docs/tables/T1_big_table.md").read_text(encoding="utf8")
    cells = [line.split("|")[4:-1] for line in table.splitlines()
             if line.startswith("|") and len(line.split("|")) == 11
             and not any(tag in line for tag in ("Domain", "Average", "---"))]
    methods = ("PromptAD", "AnomalyDINO", "UniVAD", "INP-Former", "SubspaceAD", "PCA baseline")
    datasets = ("mvtec", "visa", "mpdd", "loco")
    check(len(cells) == 16, "T1 layout changed")
    for row in rows:
        i = 4 * METRICS.index(row["metric"]) + datasets.index(row["dataset"])
        raw = cells[i][methods.index(row["method"])]
        check(re.sub(r"[^0-9.]", "", raw) == row["percent"], ("Markdown mismatch", row))
        check(("†" in raw) == (row["source"] == "official_rerun"), ("Source mismatch", row))
        kind = row["source"]
        if kind == "missing":
            check(not row["percent"], row)
            continue
        check(row["locator"] and 0 <= float(row["percent"]) <= 100, row)
        if kind == "literature":
            continue
        src = DATA / "T1" / row["locator"]
        i = METRICS.index(row["metric"])
        if src.suffix == ".json":
            names = ("mean_classification_au_roc", "mean_classification_ap",
                     "mean_segmentation_au_roc", "mean_au_pro")
            value = json.loads(src.read_bytes())[names[i]]
        else:
            names = ("Image AUROC", "Image AUPR", "Pixel AUROC", "AU-PRO")
            avg, = [v for v in read(src) if v["Category"] == "Average"]
            value = avg[names[i]]
        close(100 * float(value), row["percent"], row, 0.051)
    print("T1: 32 local cells verified, 42 citation entries, 22 gaps")


def audit_history():
    rows = read(DATA / "glsf/seed_category.csv")
    keys = {(r["seed"], r["dataset"], r["category"], r["alpha"]) for r in rows}
    check(len(keys) == len(rows) == 405, "GLSF duplicates or gaps")
    target = json.loads((DATA / "glsf/means.json").read_bytes())
    for metric in METRICS:
        for alpha, arm in [(0, "alpha0"), (0.05, "alpha005"), (1, "alpha1")]:
            by_dataset = defaultdict(list)
            for r in rows:
                if float(r["alpha"]) == alpha:
                    by_dataset[r["seed"], r["dataset"]].append(float(r[metric]))
            check(sorted(map(len, by_dataset.values())) == [12] * 3 + [15] * 3, arm)
            close(mean(map(mean, by_dataset.values())), target[metric][arm]["mean"], (metric, arm))
    lots = read(DATA / "R10/lots.csv")
    check(len(lots) == 26, "R10 lots")
    for k, n in dict(base=474, screened=416, stratified=407, exact=325, repair=342, go=1).items():
        check(sum(int(r[k]) for r in lots) == n, k)
    print("GLSF: 405 rows, 12 macro means verified. R10: 26 lots, 474 -> 325")


def audit_round(number, labels):
    path = DATA / f"R{number}"
    full = number in (13, 14, 17)
    score = "recomputed" if full else "score"
    prefix = "re_" if full else ""
    protocol = "full" if full else ("small" if number == 15 else "fused-image_small-map")
    stages = list(SIZES)[:2 if number == 13 else 3]
    samples = defaultdict(dict)
    with gzip.open(path / "images.csv.gz", "rt", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            stage, product, ref, arm = (r[k] for k in ("stage", "product", "ref", "arm"))
            idx = int(r["i"])
            key = stage, product, ref, arm
            label = int(r["bad"])
            check(labels[stage, product, idx] == label, (key, idx, "label"))
            check(idx not in samples[key], (key, idx, "duplicate"))
            samples[key][idx] = float(r[score]), label
    metrics = read(path / "metrics.csv")
    check(len(metrics) == len(samples) == sum(SIZES[s] for s in stages) * 5 * ARMS[number], path)
    grouped = defaultdict(lambda: defaultdict(dict))
    for r in metrics:
        stage, product, ref, arm = key = tuple(r[k] for k in ("stage", "product", "ref", "arm"))
        sample = samples.pop(key)
        check(sample.keys() == set(range(64)), key)
        auc, ap, fpr = image_metrics(list(sample.values()))
        for field, v in zip(("auc", "ap", "fpr90"), (auc, ap, fpr)):
            close(v, r[prefix + field], (number, key, field))
        grouped[stage, arm][product][ref] = auc, ap, float(r["pixel"]), float(r["pro"]), fpr
    for stage in stages:
        summaries = read(path / stage / "summary.csv")
        check(len(summaries) == ARMS[number], (number, stage))
        for r in summaries:
            arm = r["arm"]
            groups = grouped.pop((stage, arm))
            check(len(groups) == SIZES[stage], (stage, arm))
            check(all(set(x) == set("01234") for x in groups.values()), arm)
            values = [v for refs in groups.values() for v in refs.values()]
            avgs = [mean(col) for col in zip(*values)]
            avgs.append(mean(min(t[0] for t in refs.values()) for refs in groups.values()))
            fields = (prefix + "auc", prefix + "ap", "pixel", "pro", prefix + "fpr90", prefix + "worst")
            for k, v in zip(fields, avgs):
                close(v, r[k], (number, stage, arm, k))
            yield [f"R{number}", protocol, stage, arm, *[f"{v:.8f}" for v in avgs]]
    check(not grouped, "Unmatched summaries")
    print(f"R{number}: {len(metrics)} groups, {64 * len(metrics):,} scores verified")


def rebuild(write):
    audit_table()
    audit_history()
    labels = {(x["stage"], x["product"], int(x["i"])): int(x["bad"])
              for x in read(DATA / "cohorts.csv") if x["role"] == "query"}
    check(len(labels) == 1088, "Cohort size")
    rows = [row for number in ARMS for row in audit_round(number, labels)]
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["round", "protocol", "stage", "arm", *METRICS[:3],
                     "aupro_0_01", "fpr90", "worst_reference_auroc"])
    writer.writerows(rows)
    out = DATA / "summary.csv"
    if write:
        out.write_bytes(buf.getvalue().encode())
    else:
        check(out.read_text(encoding="utf8") == buf.getvalue(), "Stale summary.csv. Run with --write.")
    print(f"OK: {len(rows)} comparisons. Pixel metrics aggregated from frozen measurements.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate research/results/summary.csv")
    rebuild(parser.parse_args().write)
