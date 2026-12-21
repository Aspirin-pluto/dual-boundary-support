"""Check the 60 repair traces and enumerate every completion for new approvals.

python3 verify_repair.py [--source /path/to/R9] [--rescue /path/to/rescue]
Use --write to regenerate repair.json. Python standard library only.
Shares the archive reader with audit.py. No decision or repair code is imported.
"""
import argparse
import json
import os
from collections import Counter
from fractions import Fraction as Q
from functools import lru_cache
from pathlib import Path

from audit import HERE, PANELS, data_for_lot, index, pair_check, rank_path, read, require, rows


def endpoints_and_cells(data):
    """Re-sort affine scores directly at both endpoints, every tie, and each gap."""
    denominator = max(z.denominator for triple in data.values() for z in triple)
    grid = {k: tuple(int(z*denominator) for z in v) for k, v in data.items()}
    cuts = {Q(0), Q(1)}
    for r in range(5):
        for i in range(32):
            _, h, m = grid[r, i]
            for j in range(i):
                _, g, n = grid[r, j]
                if m != n:
                    t = Q(h-g, m-n)
                    if 0 < t < 1:
                        cuts.add(t)
    cuts = sorted(cuts)
    gaps = sorted(((b-a, (a+b)/2) for a, b in zip(cuts, cuts[1:])), reverse=True)
    preference = [Q(1), Q(0)] + [mid for _, mid in gaps] + cuts[-2:0:-1]

    def ranked(t):
        def row(r):
            v = [f if t is None else h*t.denominator-m*t.numerator
                 for f, h, m in (grid[r, i] for i in range(32))]
            ordered = sorted(v)
            return tuple(2*ordered.index(x)+ordered.count(x)-1 for x in v)
        return tuple(row(r) for r in range(5))
    states = {}
    for t in preference:
        states.setdefault(ranked(t), t)
    if len(states) == 1:
        states[next(iter(states))] = Q(0)
    return ranked(None), {t: state for state, t in states.items()}


def enumerate_prefix(trace, base, states, chosen, mask):
    """Each vector position represents the same completion in every ranking."""
    fixed = dict(trace)
    free = [i for i in range(32) if i not in fixed]
    ones = [i for i in fixed if fixed[i]]

    def sums(v):
        values = [sum(v[i] for i in ones)]
        for i in free:
            values += [x+v[i] for x in values]
        return values

    counts = sums([1]*32)
    legal = [i for i, p in enumerate(counts) if 0 < p < 32]
    denominators = [p*(32-p) for p in counts]
    old = [sums(v) for v in base]
    baseline = list(map(min, zip(*old)))
    threshold = [u+(d+49)//50 for u, d in zip(baseline, denominators)]

    # A mask passes iff all five deployed rows pass for all completions.
    # Evaluate each unique (row, reference) once. Try every mask explicitly.
    @lru_cache(None)
    def passes(r, v):
        a = sums(v)
        return all(a[i] >= threshold[i] and a[i] >= old[r][i] for i in legal)
    valid = []
    for t, state in states.items():
        ok = [(passes(r, base[r]), passes(r, state[r])) for r in range(5)]
        for m in range(32):
            if all(ok[r][(m >> r) & 1] for r in range(5)):
                valid.append((t, m))
    new = [sums(states[chosen][r]) if mask & (1 << r) else old[r] for r in range(5)]
    gains, paired = [], []
    for i in legal:
        scale = Q(50, denominators[i])
        gains.append(scale*(min(v[i] for v in new)-baseline[i]))
        paired.append([scale*(a[i]-b[i]) for a, b in zip(new, old)])
    fail = [g < 1 or min(d) < 0 for g, d in zip(gains, paired)]
    result = dict(labels=len(trace), completions=len(legal), certified_state_mask_pairs=len(valid),
                  chosen_failures=sum(fail), chosen_gain_failures=sum(g < 1 for g in gains),
                  chosen_paired_failures=sum(min(d) < 0 for d in paired),
                  min_W=str(min(gains)), min_R=str(min(map(min, paired))),
                  min_change_by_reference=[str(min(v)) for v in zip(*paired)])
    return result, valid


def verify_new(data, y, rec, key):
    base, states = endpoints_and_cells(data)
    t, mask = Q(rec["t"]), rec["mask"]
    require(t in states, ("coefficient", key))
    previous, prior = enumerate_prefix(rec["trace"][:-1], base, states, t, mask)
    current, valid = enumerate_prefix(rec["trace"], base, states, t, mask)
    # Any earlier certificate would remain valid one observation before GO.
    require(not prior and valid and valid[0] == (t, mask), ("first preferred action", key))
    require(current["chosen_failures"] == 0 and previous["chosen_failures"] > 0, key)
    p = sum(y)
    def auc(row):
        return Q(50*(sum(x*v for x, v in zip(row, y))-p*(p-1)), p*(32-p))
    before = list(map(auc, base))
    after = [auc(states[t][r]) if mask & (1 << r) else before[r] for r in range(5)]
    delta = [b-a for a, b in zip(before, after)]
    w, r = min(after)-min(before), min(delta)
    require((w, r) == pair_check(data, y, rec, key), ("pair count", key))
    return dict(start=rec["original"]["cost"], labels=rec["cost"], states=len(states),
                t=str(t), mask=mask, changed=[i+1 for i in range(5) if mask & (1 << i)],
                W=str(w), R=str(r), baseline_by_reference=list(map(str, before)),
                change_by_reference=list(map(str, delta)), previous=previous, approved=current)


def verify_queries(rec, y, order, key):
    start, cost = rec["original"]["cost"], rec["cost"]
    trace = rec["trace"]
    require(start <= cost <= 24 and len(trace) == cost == len({i for i, _ in trace}), key)
    require(all(0 <= i < 32 and y[i] == v for i, v in trace), ("unknown or repeated label", key))
    require([i for i, _ in trace[:start]] == order[:start], ("initial order", key))
    j = start
    for p in rec["plans"]:
        add, guesses = p["add"], p["bits"]
        require(j == p["k"] and j+len(add) == p["size"] <= 24, ("plan length", key))
        require(add and len(add) == len(guesses) and set(guesses) <= {0, 1}, key)
        require(add == [i for i in order if i in add] and not set(add) & set(dict(trace[:j])), key)
        for i, bit in zip(add, guesses):
            require(j < cost and trace[j][0] == i, ("unrecorded query", key))
            j += 1
            if (j == cost and rec["decision"] == "GO") or trace[j-1][1] != bit:
                break
        else:
            raise ValueError(f"Plan matched without approval on {key}")
    require(j == cost, ("unbilled response", key))


def audit(source, rescue):
    baseline = {(r["panel"], r["product"], r["lot"]): r for r in rows(HERE / "lots.csv")}
    ledger = rows(rescue / "lots.csv")
    keys = [(r["panel"], r["product"], r["lot"]) for r in ledger]
    require(len(keys) == len(set(keys)) == sum(PANELS.values()) and set(keys) == set(baseline), "cohort")
    require({f.stem for f in (rescue / "trace").glob("*.json")} == {"_".join(k) for k in keys}, "traces")
    horizon = {p: index(read(source / f"horizon/{p}.json"), "select") for p in ("main", "extension")}
    totals = {p: Counter() for p in PANELS}
    new = {}
    for key, row in zip(keys, ledger):
        panel, product, lot = key
        raw, y, data = data_for_lot(source, panel, (product, lot))
        original = raw["early"]["select"] if panel == "external" else horizon[panel][product, lot]
        rec = read(rescue / "trace" / ("_".join(key)+".json"))
        require(all(original[k] == v for k, v in rec["original"].items()), ("starting record", key))
        verify_queries(rec, y, rank_path(data)[2], key)
        start, cost = original["cost"], rec["cost"]
        old, go = original["terminal"] == "GO", rec["decision"] == "GO"
        ref = baseline[key]
        require(start == int(ref["exact"]) and old == bool(int(ref["go"])), ("exact ledger", key))
        actual = dict(start=start, cost=cost, extra=cost-start, plans=len(rec["plans"]),
                      reason=rec["reason"], go=int(go), mask=rec["mask"], t=rec["t"] or "")
        require(all(str(v) == row[k] for k, v in actual.items()), ("repair ledger", key))
        if old:
            require(go and rec["reason"] == "unchanged" and not rec["plans"] and
                    all(rec[k] == original[k] for k in ("cost", "t", "mask")), ("lost action", key))
        elif go:
            require(rec["reason"] == "recovered" and cost > start and int(ref["feasible"]), key)
            new["/".join(key)] = verify_new(data, y, rec, key)
        else:
            require(rec["decision"] == "KEEP" and rec["mask"] == 0 and rec["t"] is None, key)
        wr = pair_check(data, y, rec, key) if go else (Q(0), Q(0))
        require(wr == (Q(row["W"]), Q(row["R"])), ("outcome", key))
        totals[panel].update(lots=1, original_labels=int(ref["original"]), exact_labels=start,
                             repair_labels=cost, extra_labels=cost-start, extra_lots=int(cost > start),
                             extra_on_new_go=cost-start if go else 0,
                             extra_on_keep=cost-start if not go else 0,
                             preserved_go=int(old), new_go=int(go and not old), final_go=int(go))
    require(len(new) == 3 and sum(r["preserved_go"] for r in totals.values()) == 12, "GO counts")
    return dict(units="AUROC percentage points. References 1 to 5. First GO tested on the realized query order.",
                panels=totals, recovered=new)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=os.environ.get("R9_DIR"))
    parser.add_argument("--rescue", type=Path, default=HERE.parent / "rescue")
    parser.add_argument("--write", action="store_true", help="regenerate repair.json")
    args = parser.parse_args()
    candidates = [HERE.parent/"R9", HERE.parent.parent/"R9", HERE.parent]
    source = args.source or next((p for p in candidates if (p/"diagnosis/schedule.csv").is_file()), None)
    if not source:
        parser.error("Supply the evidence directory with --source")
    result = audit(source, args.rescue)
    dest = HERE / "repair.json"
    if args.write:
        dest.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    else:
        require(result == read(dest), "repair.json")
    for key, r in result["recovered"].items():
        print(key, "GO", r["labels"], "W", r["W"], "lower bound", r["approved"]["min_W"])
    print("PASS. All 60 traces, 12 preserved approvals, 3 new approvals and their preceding prefixes.")


if __name__ == "__main__":
    main()
