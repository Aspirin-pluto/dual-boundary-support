"""Reconcile R194 public rows without images, model weights, or third-party packages."""
import argparse
import csv
import math
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parents[3] / "research/results/R194"


def read(name):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify():
    if not __debug__:
        raise RuntimeError("Run without -O to enable checks")
    pairs = read("pairs.csv")
    scores = read("scores.csv")
    assert len(pairs) == 100 and len(scores) == 200
    queries, references = set(), set()
    joint, coverage, branches, ff = Counter(), Counter(), Counter(), Counter()
    for index, row in enumerate(pairs):
        a, b = scores[2 * index:2 * index + 2]
        assert row["编号"] == a["id"] == b["id"] == f"{index + 1:03}"
        for key in ("dataset", "product", "panel", "reference_index", "reference_file", "n", "cutoff"):
            assert a[key] == b[key]
        assert row["数据集"] == a["dataset"] and row["正常参考"] == a["reference_file"]
        n, ref = int(a["n"]), int(a["reference_index"])
        assert n == int(row["批量"]) and n % 2 == 0 and 1 <= ref <= 5
        references.add((a["product"], a["reference_file"]))
        ranks = []
        for label, q in enumerate((a, b)):
            tag = ("误报", "漏检")[label]
            assert int(q["label"]) == label and q["side"] == ("FP", "FN")[label]
            assert row[tag + "图"] == q["query_file"]
            queries.add((q["product"], q["query_type"], q["query_file"]))
            score, cut = float(q["BB"]), float(q["cutoff"])
            assert math.isclose(score, math.sqrt(float(q["L"]) * float(q["G"])), rel_tol=1e-12)
            assert row[tag + "分"] == f"{score:.5f}" and row["复核线"] == f"{cut:.5f}"
            r = [int(q[f"rank_{i}"]) for i in range(1, 6)]
            assert all(1 <= k <= n for k in r)
            assert r[ref-1] == int(q["rank"]) == int(row[tag + "名次"])
            assert score != cut and (score > cut) == (r[ref-1] <= n // 2) == (label == 0)
            assert (float(q["FF"]) > float(q["FF_cutoff"])) == (int(q["FF_rank"]) <= n // 2)
            ranks.append(r)
        k = sum(i <= n // 2 < j for i, j in zip(*ranks))
        assert k == int(row["同时出错次数_共5次"]) and k > 0
        joint[k] += 1
        branches[tuple(float(a[t]) > float(b[t]) for t in ("L", "G"))] += 1
        value = float(b["defect_coverage_pct"])
        assert 0 <= value <= 100 and row["缺陷覆盖率_pct"] == f"{value:.2f}"
        coverage["high" if value >= 50 else "partial" if value else "zero"] += 1
        ff[(int(a["FF_rank"]) > n // 2, int(b["FF_rank"]) <= n // 2)] += 1
    assert len(queries) == 200 and len(references) == 56
    assert len({q["product"] for q in scores}) == 15
    assert Counter(r["数据集"] for r in pairs) == {"MVTec AD": 23, "VisA": 77}
    assert joint == {1: 31, 2: 15, 3: 28, 4: 10, 5: 16}
    assert coverage == {"high": 78, "partial": 19, "zero": 3}
    assert branches == {(True, True): 66, (True, False): 17, (False, True): 17}
    assert ff == {(False, False): 93, (True, False): 3, (False, True): 2, (True, True): 2}
    print("R194 OK | 100 pairs | 200 queries | 56 references | 15 products")
    print("Joint errors across five references:", dict(sorted(joint.items())))
    print("Top 1% coverage:", dict(coverage))
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--form", type=Path, help="Write a new local review form, no overwrites")
    args = parser.parse_args()
    scores = verify()
    if args.form:
        keys = ["id", "product", "reference_file", "query_type", "query_file", "side"]
        with args.form.open("x", encoding="utf-8-sig", newline="") as target:
            writer = csv.writer(target)
            writer.writerow(keys + ["原图可见差异", "假设支持或反驳", "其他解释", "新版本", "新排名", "是否纠正"])
            for q in scores:
                writer.writerow([q[k] for k in keys] + [""] * 6)
