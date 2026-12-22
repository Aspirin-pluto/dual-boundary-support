"""Check R182–185 public evidence and exhaustively test both queue optimizers."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from random import Random
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "research/results/decision"
CODE = ROOT / "experiments/decision"


def records(name):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_tables():
    for entry in records("manifest.csv"):
        blob = (ROOT / entry["path"]).read_text(encoding="utf-8").encode()
        assert hashlib.sha256(blob).hexdigest() == entry["sha256"], entry["path"]
    old = {(r["dataset"], r["rule"]): r for r in records("r182_summary.csv")}
    reuse = {(r["dataset"], r["rule"]): r for r in records("r184_summary.csv")}
    for sample, extra, overlap in [("legacy", 22, 45), ("external", 0, 4)]:
        a, b = old[sample, "Move"], old[sample, "Width"]
        c = reuse[sample, "Move24"]
        assert int(b["cost"]) - int(a["cost"]) == extra
        assert int(b["go"]) - int(a["go"]) == int(sample == "legacy")
        assert c["audit"] == a["cost"] and c["go"] == a["go"]
        assert int(c["audit"]) - int(c["extra"]) == int(c["overlap"]) == overlap
        assert int(c["routine"]) + int(c["extra"]) == int(c["union"])
    assert all(float(r["hits"]) == float(r["baseline_hits"]) for r in records("r182_all_queues.csv"))
    for r in records("r184_queues.csv"):
        assert float(r["hits"]) - float(r["bb_hits"]) == float(r["new"]) - float(r["lost"])
    summaries = {(r["sample"], r["method"]): r for r in records("r185_summary.csv")}
    checks = records("r185_checks.csv")
    assert len(checks) == 30
    for group, prior, count in [("History", "r183_summary.csv", 15), ("A", "r183_external_summary.csv", 11)]:
        for prev in records(prior):
            repeated = summaries[group, prev["method"]]
            for field in ("pair_lb", "net_pairs", "after", "refill_after", "auc", "worst"):
                assert abs(float(prev[field]) - float(repeated[field])) < 1e-9
        rr = [r for r in checks if r["sample"] == group]
        assert sum(int(r["gain2"]) > int(r["max_simple2"]) for r in rr) == count
        assert all(int(r["gain2"]) == int(r["pair_cap2"]) >= int(r["max_simple2"]) for r in rr)
        for method, field in [("DP185", "gain2"), ("Pick185", "pick_gain2"), ("DP", "dp183_gain2")]:
            r = summaries[group, method]
            assert float(r["pair_lb"]) * 2 == sum(int(x[field]) for x in rr)
            assert float(r["net_pairs"]) == float(r["net_incident_to_known"]) + float(r["refill_pair_delta"])
        dp, pick = summaries[group, "DP185"], summaries[group, "Pick185"]
        assert dp["after"] == pick["after"] and dp["refill_after"] == pick["refill_after"]
        assert int(dp["both"]) == sum(float(x["hit_cap"]) >= 0 for x in rr)
        print(group, count, "strict margin wins out of", len(rr), "changed queues")


def check_optimizers():
    sys.path.insert(0, str(CODE))
    import frontier
    import solver183 as old

    print("R183", old.test())
    rng = Random(185)
    tests = 0
    for n in range(2, 9):
        for _ in range(21):
            bb = old.ranks([rng.randrange(n) for _ in range(n)])
            raw = [rng.randrange(4) for _ in range(n)]
            chains = [old.blocks(range(j, n, 3), raw) for j in range(3)]
            row = dict(BB=bb, target=[rng.randrange(2*n) for _ in range(n)])
            known = {i: rng.randrange(2) for i in range(n) if rng.randrange(2)}

            def all_paths(path):
                remaining = [j for j, c in enumerate(chains) if path.count(j) < len(c)]
                if not remaining:
                    yield old.measure(row, old.render(chains, path), known)
                for j in remaining:
                    yield from all_paths(path + [j])

            values = list(all_paths([]))
            z, stats = frontier.solve(chains, row, known)
            old.assert_order(chains, z)
            best = max(values, key=lambda x: (min(0, x[0]), x[1], x[0], -x[2]))
            assert old.measure(row, z, known) == best
            assert stats["pair_cap2"] == max(x[0] for x in values)
            tests += 1
    result = subprocess.check_output(
        [sys.executable, "-I", "-S", "-B", str(CODE / "separation.py"), "--crosscheck"],
        text=True,
    )
    witness = json.loads(result)
    assert witness["paths"] == 70 and witness["minimax_regret"] == 64
    print("R185", tests, "exhaustive cases, 70 interleavings, minimax gap 64")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    check_tables()
    check_optimizers()
