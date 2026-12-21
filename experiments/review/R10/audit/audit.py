"""Cross-check the archived lot records, actions, and 128 paired schedule draws.

Run python3 audit.py [--source /path/to/R9] to check both published outputs.
Use --write to regenerate them here. No third-party libraries or input writes.
Rebuild the rank path, query order, feasibility on truth, and screening boundary.
Compare stored branch-search records without rerunning that search. Independently
score each approved action on full truth by pair counting.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from collections import defaultdict
from fractions import Fraction as Q
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
DRAWS = 128
PANELS = {"main": 30, "extension": 12, "external": 18}


def require(condition, detail):
    if not condition:
        raise ValueError(f"Inconsistent evidence: {detail}")


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def index(records, mode=None):
    out = {}
    for r in records:
        if mode and r["mode"] != mode:
            continue
        key = (r["product"], r["lot"])
        require(key not in out, ("duplicate", key))
        out[key] = r
    return out


def data_for_lot(root, panel, key):
    product, lot = key
    if panel == "extension":
        pair, half = divmod(int(lot[1:]) - 1, 2)
        folder = root / "extension" / f"pair{pair}"
        raw = read(root / "extension/results" / f"{product}_{pair}.json")
        require(raw["product"] == product and raw["shard"] == pair, key)
        actions = raw["records"][half]
    else:
        half = "AB".index(lot)
        if panel == "external":
            folder = root / "external"
            actions = read(folder / "actions" / f"{product}.json")[half]
        else:
            folder = root
            raw = read(root / "results/actions" / f"{product}.json")
            require(raw["product"] == product, key)
            actions = raw[lot]
    manifest = read(folder / "acquire/data" / product / "manifest.json")
    labels = [r["bad"] for r in manifest["test"]][32*half:32*(half+1)]
    require(len(labels) == 32 and set(labels) == {0, 1}, key)
    data = {}
    with gzip.open(folder / "full/evidence" / product / f"{product}.csv.gz", "rt", newline="") as f:
        for r in csv.DictReader(f):
            ref, view = int(r["ref"]), int(r["view"]) - 32*half
            if 0 <= view < 32:
                require((ref, view) not in data, key)
                data[ref, view] = tuple(Q(float(r[k])) for k in ("F", "H", "med_x"))
    require(len(data) == 160, key)
    return actions, labels, data


def rank_path(data):
    """Sweep rational pair events. Simultaneous crossings share one tie state."""
    def ranks(row):
        return tuple(sum(2*(x > y)+(x == y) for y in row)-1 for x in row)
    # Binary denominators are powers of two.
    scale = max(v.denominator for triple in data.values() for v in triple)
    grid = {k: tuple(v.numerator*(scale//v.denominator) for v in xyz) for k, xyz in data.items()}
    events, base, current = defaultdict(list), [], []
    for r in range(5):
        f, h, m = zip(*(grid[r, i] for i in range(32)))
        base.append(ranks(f))
        current.append(ranks(h))
        for i in range(32):
            for j in range(i):
                if m[i] == m[j]:
                    continue
                t = Q(h[i]-h[j], m[i]-m[j])
                if 0 <= t <= 1:
                    events[t].append((r, i, j) if m[i] > m[j] else (r, j, i))
    path, starts = [tuple(current)], [Q(0)]
    for t, swaps in sorted(events.items()):
        for _ in range(1 if t in (0, 1) else 2):
            updates = {r: list(current[r]) for r, _, _ in swaps}
            for r, down, up in swaps:
                updates[r][down] -= 1
                updates[r][up] += 1
            for r, new in updates.items():
                current[r] = tuple(new)
            path.append(tuple(current))
            starts.append(t)
    spans = [(float(b-a), s) for a, b, s in zip(starts, starts[1:]+[Q(1)], path) if b > a]
    def priority(i):
        return math.fsum(width*sum((v[i]-u[i])**2 for u, v in zip(base, state))
                         for width, state in spans)
    order = sorted(range(32), key=lambda i: (-priority(i), i))
    return base, path, order


def verify_screen(data, y, trace, k, ceiling, key):
    base, path, order = rank_path(data)
    require([[i, y[i]] for i in order[:len(trace)]] == trace, ("order", key))
    pos = [i for i in order if y[i]]
    def total(row):
        return sum(row[i] for i in pos)
    old = list(map(total, base))
    best = max(min(max(b, total(a)) for b, a in zip(old, state)) for state in path)
    require(Q(50*(best-min(old)), len(pos)*(32-len(pos))) == ceiling, ("ceiling", key))

    @lru_cache(None)
    def tails(row):
        out = [0]
        for i in order[24:]:
            out += [v+row[i] for v in out]
        return out
    outside = list(zip(*(tails(row) for row in base)))

    def survives(j):
        known = [i for i in order[:j] if y[i]]
        free = order[j:24]
        def floor(p):
            return (p*(32-p)+49)//50
        needed = [min(floor(p), floor(p+len(free))) for p in
                  (len(known)+sum(map(int, bin(z)[2:])) for z in range(256))]

        @lru_cache(None)
        def allowed(row, ref):
            upper = [sum(row[i]-b[i] for i in known) +
                     sum(max(0, row[i]-b[i]) for i in free) for b in base]
            if upper[ref]+sum(min(0, row[i]-base[ref][i]) for i in order[24:]) < 0:
                return False
            for a, b, q in zip(tails(row), outside, needed):
                if q and all(u-v < q-a for u, v in zip(upper, b)):
                    return False
            return True
        required = [r for r, v in enumerate(base) if not allowed(v, r)]
        return any(all(allowed(s[r], r) for r in required) for s in path)

    # Fixing a scheduled bit only tightens the bound. If the original decision
    # precedes failure of the screen, it is the common stopping condition.
    require(k == 0 or survives(k-1), ("premature screen", key))
    require(k == len(trace) or not survives(k), ("surviving screen", key))


def pair_check(scores, labels, action, key):
    """Read binary64 values as exact rationals and count doubled pair wins."""
    t, mask = Q(action["t"]), action["mask"]
    require(0 <= t <= 1 and 1 <= mask <= 31, key)
    data = {(ref, i): (f, h-t*m if mask & (1 << ref) else f)
            for (ref, i), (f, h, m) in scores.items()}
    pos = [i for i, v in enumerate(labels) if v]
    neg = [i for i, v in enumerate(labels) if not v]
    def wins(r, j):
        u = [data[r, i][j] for i in range(32)]
        return sum((u[a] > u[b])*2 + (u[a] == u[b]) for a in pos for b in neg)
    before, after = ([wins(r, j) for r in range(5)] for j in (0, 1))
    scale = Q(50, len(pos)*len(neg))
    gain = scale * (min(after)-min(before))
    worst = scale * min(b-a for a, b in zip(before, after))
    require(gain >= 1 and worst >= 0, ("full-truth check", key))
    return gain, worst


def check_action(old, early, check, labels, scores, key):
    k, e = old["cost"], early["cost"]
    go = old["decision"] == "GO"
    require(old["decision"] in ("GO", "STOP", "DEFER") and 0 <= e <= k <= 24, key)
    require(old["decision"] != "DEFER" or k == 24, key)
    require(len(old["trace"]) == len({i for i, _ in old["trace"]}) == k, key)
    require(all(0 <= i < 32 and labels[i] == b for i, b in old["trace"]), key)
    require(check["verified"] and check["original_cost"] == k and check["cost"] == e
            and check["decision"] == old["decision"], key)
    require(early["terminal"] == ("GO" if go else "KEEP"), key)
    require((old["t"], old["mask"]) == (early["t"], early["mask"]), key)
    if go:
        require(e == k and early["witness"] is None and
                (old["t"], old["mask"]) == (check["t"], check["mask"]), key)
        return pair_check(scores, labels, old, key)
    require((old["t"], old["mask"]) == (None, 0), key)
    require(check["excluded_state_suffix_pairs"] == check["states"] * 2**(24-e), key)
    if e:
        require(check["predecessor"] and early["witness"][:e-1] ==
                [v for _, v in old["trace"][:e-1]], key)
    return Q(0), Q(0)


def summarize(lots, draws):
    target = {k for k, r in lots.items() if r["go"]}
    labels = sum(r["exact"] for r in lots.values())
    samples = [(sum(v[0][i] for v in draws.values()),
                {k for k, v in draws.items() if i in v[1]}) for i in range(DRAWS)]
    costs = [n for n, _ in samples]
    counts = [len(s) for _, s in samples]
    comparisons = {
        "same_count": lambda s: len(s) == len(target),
        "same_lots": lambda s: s == target,
        "more_approvals": lambda s: len(s) > len(target),
        "at_least_as_many": lambda s: len(s) >= len(target),
    }
    rand = dict(mean_labels=sum(costs)/DRAWS, min_labels=min(costs), max_labels=max(costs),
                mean_go=sum(counts)/DRAWS, min_go=min(counts), max_go=max(counts),
                fewer_labels=sum(c < labels for c in costs),
                no_more_labels=sum(c <= labels for c in costs))
    for name, pred in comparisons.items():
        rand[name] = sum(pred(s) for _, s in samples)
        rand[name+"_and_no_more_labels"] = sum(pred(s) and c <= labels for c, s in samples)
    rand["nonempty_matches_or_better_counts"] = [
        dict(draw=i, labels=c, gained=sorted("/".join(k) for k in s-target),
             lost=sorted("/".join(k) for k in target-s))
        for i, (c, s) in enumerate(samples) if s and len(s) >= len(target)]
    result = {field: sum(r[field] for r in lots.values()) for field in
              ("feasible", "go", "original", "screen", "exact")}
    result.update(lots=len(lots), preserved_go=len(target),
                  original_stop=sum(r["decision"] == "STOP" for r in lots.values()),
                  original_defer=sum(r["decision"] == "DEFER" for r in lots.values()),
                  screen_to_exact_lots=sum(r["exact"] < r["screen"] for r in lots.values()),
                  missed_feasible={"/".join(k): r["random_go"] for k, r in lots.items()
                                   if r["feasible"] and not r["go"]}, random=rand)
    return result


def audit_panel(root, panel, n, schedule, diagnostics):
    ext = panel == "external"
    sched = index(r for r in schedule if r["panel"] == panel)
    table = index(rows(root / ("external/lots.csv" if ext else f"tables/{panel}.csv")), "select")
    lengths = index(read(root / ("external/shortest.json" if ext else f"tables/lengths_{panel}.json")), "select")
    require(len(sched) == n and sched.keys() == table.keys(), panel)
    if ext:
        records = read(root / "external/verified.json")
    else:
        cert = read(root / f"horizon/{panel}_verified.json")
        history = root / f"horizon/{panel}.json"
        require(cert["verified"] and cert["sha256"] == hashlib.sha256(history.read_bytes()).hexdigest(), panel)
        records = cert["records"]
        horizon = {m: index(read(history), m) for m in ("all", "select")}
        screen = index((r for r in diagnostics if r["panel"] == panel), "select")
        fixed = index(read(root / f"tables/value_{panel}.json"))
        require(screen.keys() == fixed.keys() == table.keys(), panel)
    checks = {m: index(records, m) for m in ("all", "select")}
    require(checks["all"].keys() == checks["select"].keys() == table.keys(), panel)
    lots, draws = {}, {}
    uniform = 0
    for key in sorted(table, key=lambda x: (x[0], x[1].zfill(3))):
        action, y, scores = data_for_lot(root, panel, key)
        r, s = table[key], sched[key]
        for mode in ("all", "select"):
            old = action["original"][mode] if ext else action[mode]
            early = action["early"][mode] if ext else horizon[mode][key]
            w, regret = check_action(old, early, checks[mode][key], y, scores, key)
            if mode == "all":
                uniform += old["decision"] == "GO"
        # Only the selective arm has a paired schedule experiment.
        go = int(old["decision"] == "GO")
        original, exact = old["cost"], early["cost"]
        diag = r if ext else screen[key]
        bound = int(diag["screened"])
        require(old["decision"] == r["decision"] == diag["decision"], key)
        require((old["t"] or "", old["mask"]) == (r["t"], int(r["mask"])), key)
        require(original == int(diag["original"]) == int(r["original" if ext else "label_cost"]), key)
        require(exact == int(diag["early" if ext else "exact"]) == int(s["planned"]), key)
        require(go == int(s["approved"]) and exact <= bound <= original, key)
        verify_screen(scores, y, old["trace"], bound, Q(r["ceiling"]), key)
        require((w, regret) == (Q(r["W" if ext else "W_exact"]), Q(r["R" if ext else "R_exact"])), key)
        if ext:
            require(bound == action["screen"]["select"] and int(r["positives"]) == sum(y), key)
        else:
            require(int(diag["saved_by_screen"]) == original-bound and
                    int(diag["additional_saved_by_exact"]) == bound-exact, key)
            require(go == (fixed[key]["certified"]["decision"] == "GO"), key)
        feasible = int(Q(r["ceiling"]) >= 1)
        require(go <= feasible and (not feasible or old["decision"] != "STOP"), key)
        if ext:
            require(feasible == int(r["feasible"]), key)
        minimum = None
        if feasible:
            a = lengths[key]
            minimum = a["upper"]
            require(a["status"] == "exact" and a["lower"] == minimum == len(set(a["known"])), key)
            require(not go or minimum <= original, key)
        elif key in lengths:
            require(lengths[key]["status"] == "impossible", key)
        costs = list(map(int, s["costs"].split()))
        hits = list(map(int, s["successes"].split()))
        require(len(costs) == DRAWS and sum(costs) == int(s["shuffled_sum"])
                and all(0 <= v <= 24 for v in costs), key)
        require(len(hits) == len(set(hits)) == int(s["hits"]) and
                all(feasible and 0 <= i < DRAWS and costs[i] >= minimum for i in hits), key)
        if not ext:
            require(hits == fixed[key]["random_hits"], key)
        draws[key] = costs, set(hits)
        lots[key] = dict(panel=panel, product=key[0], lot=key[1], defects=sum(y),
                         feasible=feasible, shortest=minimum, decision=old["decision"], go=go,
                         original=original, screen=bound, exact=exact, t=old["t"], mask=old["mask"],
                         W_pp=str(w), R_pp=str(regret), random_go=len(hits),
                         random_mean_labels=sum(costs)/DRAWS)
    summary = summarize(lots, draws)
    summary["uniform_go_also_checked"] = uniform
    return summary, list(lots.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="R9 evidence root")
    parser.add_argument("--write", action="store_true", help="regenerate local outputs")
    args = parser.parse_args()
    roots = [HERE.parent / "R9", HERE.parent.parent / "R9", HERE.parent]
    root = args.source or next((d for d in roots if (d/"diagnosis/schedule.csv").is_file()), None)
    if root is None:
        parser.error("Supply the evidence directory with --source")
    schedules = rows(root / "diagnosis/schedule.csv")
    diagnostics = rows(root / "diagnosis/diagnostics.csv")
    require(len(schedules) == sum(PANELS.values()), "schedule size")
    report = dict(arm="select", draws_per_panel=DRAWS, draw_index_base=0,
                  comparison="Within each panel, random schedules versus exact stopping on the prescribed order. "
                             "Same lots does not imply the same actions. Missed lots list random approval counts.")
    output = []
    for panel, n in PANELS.items():
        report[panel], lots = audit_panel(root, panel, n, schedules, diagnostics)
        output.extend(lots)
    require(sum(len(report[p]["missed_feasible"]) for p in PANELS) == 5, "missed opportunities")
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(output[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(output)
    for filename, text in (("lots.csv", buf.getvalue()), ("summary.json", json.dumps(report, indent=2)+"\n")):
        dest = HERE / filename
        if args.write:
            dest.write_bytes(text.encode("utf-8"))
        else:
            require(dest.read_bytes() == text.encode("utf-8"), filename)
    print(f"PASS. {len(output)} lots, {len(output)*DRAWS} order replays, "
          f"{sum(r['go'] for r in output)} selective and "
          f"{sum(report[p]['uniform_go_also_checked'] for p in PANELS)} uniform approvals verified.")


if __name__ == "__main__":
    main()
