"""Verify the public BB snapshot and render its benchmark without accessing test images."""
import argparse
import csv
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "research/results/R195"
TABLES = ROOT / "docs/tables"
PAGE = TABLES / "Table_1_BB.md"
SETS = {"mvtec": ("MVTec AD", 15, 1725), "visa": ("VisA", 12, 2162),
        "mpdd": ("MPDD", 6, 458), "loco": ("MVTec LOCO", 5, 1568)}
METHODS = ["PromptAD", "AnomalyDINO", "UniVAD", "INP-Former", "SubspaceAD"]
KEYS = {"image_auroc": ("Image AUROC", "auc"), "image_ap": ("Image AP / AUPR", "ap"),
        "pixel_auroc": ("Pixel AUROC", "pixel"), "au_pro": ("AU-PRO", "pro")}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def percent(x):
    v = Decimal(x)
    assert v.is_finite() and 0 <= v <= 100
    return v


def verify():
    status = json.loads((DATA / "snapshot.json").read_bytes())
    for name in ("Table_1_BB.pdf", "Table_1_BB.xlsx"):
        assert sha256((TABLES / name).read_bytes()).hexdigest() == status[name]
    for kind in ("sha256", "rgb"):
        assert status[kind + "_train_selected_vs_test_overlap"] == 0
    old = {(r["method"], r["dataset"], r["metric"]): r
           for r in read(DATA.parent / "T1/cells.csv") if r["method"] in METHODS}
    vals, reruns = {}, set()
    for r in read(DATA / "sources.csv"):
        key = r["method"], r["dataset"], r["metric"]
        assert key not in vals and old[key]["source"] == r["source"]
        vals[key] = percent(r["percent"]) if r["percent"] else None
        assert vals[key] == (percent(old[key]["percent"]) if old[key]["percent"] else None)
        if r["source"] == "official_rerun":
            assert (DATA / r["evidence"]).is_file()
            reruns.add(key)
    assert len(vals) == 80 and len(reruns) == 16
    assert sum(v is None for v in vals.values()) == 22

    cases, by_ref = {}, defaultdict(dict)
    for r in read(DATA / "classes.csv"):
        key = r["dataset"], r["product"]
        assert key[0] in SETS and key not in cases
        assert r["references"] == "5" and int(r["test_images"]) > 0
        assert 0 <= int(r["evaluated"]) <= int(r["sealed"]) <= int(r["cpu_ready"]) <= 1
        cases[key] = r
    for r in read(DATA / "metrics.csv"):
        key = r["dataset"], r["product"]
        ref = int(r["ref"])
        assert key in cases and ref in range(5) and ref not in by_ref[key]
        by_ref[key][ref] = {k: percent(r[k]) for k in ("auc", "ap", "pixel", "pro", "aupr")}
    assert all(len(by_ref[k]) == 5 * int(r["evaluated"]) for k, r in cases.items())

    done, counts = [], Counter()
    for d, (_, n, tests) in SETS.items():
        keys = [k for k in cases if k[0] == d]
        assert len(keys) == n and sum(int(cases[k]["test_images"]) for k in keys) == tests
        counts[d] = sum(int(cases[k]["evaluated"]) for k in keys)
        if counts[d] == n:
            done.append(d)
            for metric, (_, col) in KEYS.items():
                vals["BB", d, metric] = sum(sum(v[col] for v in by_ref[k].values()) / 5 for k in keys) / n
    assert sorted(done) == status["datasets_complete"]
    cpu = sum(int(r["cpu_ready"]) for r in cases.values())
    return status["as_of_cst"], cpu, counts, vals, reruns


def render():
    t, cpu, counts, values, reruns = verify()
    lines = [
        "# Table 1 · 单参考工业异常检测与定位（%）",
        "",
        "[PDF](Table_1_BB.pdf) · [Excel](Table_1_BB.xlsx) · [逐格来源](../../research/results/R195/sources.csv) · [评测协议](../../research/R195.md) · [早期 PCA 表](T1_big_table.md)",
        "",
        f"**BB 进度 · {t[:10]} {t[11:16]} 北京时间**　CPU 特征完成 {cpu}/38 类，完整评分 {sum(counts.values())}/38 类。"
        "每类 5 次独立单参考。整套数据的类别和参考都齐全后才填分。",
        "",
        "Average 仅对 MVTec AD 与 VisA 等权平均。† 为本项目运行官方代码的结果，其他对照沿用文献值。"
        "横线表示缺报，待测表示尚未完成评测。",
        "",
        "| 指标 | 数据集 | " + " | ".join(METHODS) + " | **Ours · BB** |",
        "|---|---|" + "---:|" * 6,
    ]
    for metric, (label, _) in KEYS.items():
        for d in [*SETS, "average"]:
            avg = d == "average"
            row = [label, "**Average**" if avg else SETS[d][0]]
            for method in METHODS + ["BB"]:
                if avg:
                    a, b = (values.get((method, k, metric)) for k in ("mvtec", "visa"))
                    val = (a + b) / 2 if None not in (a, b) else None
                else:
                    val = values.get((method, d, metric))
                if val is None:
                    cell = "待测" if method == "BB" else "–"
                else:
                    cell = str(val.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
                    if (method, d, metric) in reruns:
                        cell += "†"
                row.append(cell)
            lines.append("| " + " | ".join(row) + " |")
    lines.extend(["", "BB 采用 AP 与 AU-PRO@30%。PromptAD、SubspaceAD 的对应图像指标为 AUPR。"
                  "LOCO 掩码范围及不同论文的评测流程有差异，表中不做跨协议排名。"
                  "开发样本上的 AU-PRO@1% 不进入本表。", ""])
    return "\n".join(lines)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so that all evidence checks execute.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate the Markdown table")
    args = parser.parse_args()
    page = render()
    if args.write:
        PAGE.write_text(page, encoding="utf-8", newline="\n")
    assert PAGE.read_text(encoding="utf-8") == page, "Stale table, inspect the snapshot before regenerating"
    print(page.splitlines()[4])
