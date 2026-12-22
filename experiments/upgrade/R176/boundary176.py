"""Post-seal, paired image ranking audit. No model or threshold selection.

python -B R176/boundary176.py --validate   # R174 archive only, no output files
python -B R176/boundary176.py              # R176/boundary/

Pairs always share panel, product and single reference. Count each reference,
give ties half credit and never treat repeated pairs as independent trials.
For each comparator use its own log margin in bp to define the boundary.
Difficulty always uses BB within class, product, panel and reference. The top
floor(n/4) normal scores and bottom floor(n/4) defect scores are hard. Easy
reverses these choices. The middle retains every remaining item.

Counts and mean log changes pool pairs. AUROC contributions weight products
equally, using ALL pairs of a configuration as denominator even in a subset.
Thus the nine difficulty cells sum to their band and both bands sum to all.
macro12 first averages repeat products across panels. Dropping one product
there removes both panels of a repeated product. Endpoint contributions are
the mean of the two orders of changing the scores, a scale-sensitive accounting
identity, not causal attribution. Positive delta means better defect ranking.
"""
from collections import defaultdict
from pathlib import Path
import argparse
import csv
import hashlib
import json
import numpy as np

if not __debug__:
    raise RuntimeError("Keep assertions enabled")
HERE = Path(__file__).resolve().parent
HIST = HERE.parent / "R174"
LABELS = HIST / "analysis/labels_eval_only.csv"
LABEL_HASH = "6ee3319a9c4477f539633e7d2ce157743b0d10f2b00b3d284325e811b364ac26"
REVIEW_HASH = "333516c45e06108aabfab3fd107a67e9e87a4be5b1799a1fe828672870a81ac8"
META_HASH = "781a44d02a029ca60251d2f3b6181cea1d3adbfb3a4efa18e1a431d79d22d260"
CONTROLS = ("BB", "Dual", "Transport", "Swap", "Mixed")
HISTORY = [("Transport", "BB"), ("Dual", "BB"), ("Transport", "Dual"), ("Solo", "BB")]
BANDS = ("all", "under100", "rest")
LEVELS = ("hard", "middle", "easy")
CELLS = [(a, b) for a in LEVELS for b in LEVELS]
PANELS = ("62", "94")
EPS = 1e-9


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        assert len(set(reader.fieldnames)) == len(reader.fieldnames)
        return list(reader)


def inputs(src, runs):
    path = src / "predictions.csv"
    seal = json.loads((src / "seal.json").read_bytes())["frozen"]["predictions.csv"]
    assert sha(path) == seal and sha(LABELS) == LABEL_HASH
    groups = defaultdict(dict)
    for r in read(path):
        key = r["panel"], r["product"], int(r["ref"])
        i = int(r["i"])
        assert i not in groups[key] and key[0] in PANELS and 0 <= key[2] < 5
        groups[key][i] = r
    assert len(groups) == 90 and sum(map(len, groups.values())) == 5760
    # Pin BB and both historical branches before joining any labels.
    prior = HIST / "predictions.csv"
    assert sha(prior) == "ed96264762f2f9b66c87905bfd8d29efb05c7d06cdd07e69ed8826d6f7893e51"
    for r in read(prior):
        q = groups[r["panel"], r["product"], int(r["ref"])][int(r["i"])]
        assert all(float(q[m]) == float(r[m]) for m in ("BB", "Dual", "Transport"))
    rows = read(LABELS)
    labels = {(r["panel"], r["product"], int(r["i"])): int(r["bad"]) for r in rows}
    assert len(labels) == len(rows) == 1152 and set(labels.values()) == {0, 1}
    methods = {"BB"} | {m for test in runs for m in test}
    data = {}
    for (p, c, t), group in sorted(groups.items()):
        ids = range(len(group))
        y = np.array([labels[p, c, i] for i in ids], bool)
        assert y.sum() * 2 == len(y) and y.sum() >= 4
        vals = {m: np.array([float(group[i][m]) for i in ids]) for m in methods}
        assert all(np.isfinite(a).all() and (a > 0).all() for a in vals.values())
        data[p, c, t] = {m: (a[y], a[~y]) for m, a in vals.items()}
    return data, seal


def difficulty(x, defect):
    order = np.argsort(x if defect else -x, kind="stable")
    q = len(x) // 4
    code = np.ones(len(x), dtype=int)
    code[order[:q]], code[order[-q:]] = 0, 2
    return code


def credit(pos, neg):
    return (pos[:, None] > neg) + .5 * (pos[:, None] == neg)


def pair_block(v, method, base):
    a, n = v[base]
    b, m = v[method]
    u = 1e4 * np.log(a[:, None] / n)
    w = 1e4 * np.log(b[:, None] / m)
    before, after = credit(a, n), credit(b, m)
    net = after - before
    defect = .5 * (credit(b, n) - before + after - credit(a, m))
    dd, dn = 1e4 * np.log(b / a), 1e4 * np.log(m / n)
    assert np.allclose(dd[:, None] - dn, w - u, atol=EPS, rtol=0)
    ab, nb = v["BB"]
    cell = difficulty(ab, True)[:, None] * 3 + difficulty(nb, False)
    # All columns are additive. The change in each endpoint is repeated over
    # its actual pairs to preserve conditional means even in the narrow band.
    raw = dict(pairs=np.ones_like(u), up=w > u, old_wrong=u < 0, old_correct=u > 0,
               old_tied=u == 0, new_tied=w == 0, fixed=np.maximum(net, 0),
               new=np.maximum(-net, 0), net=net, defect_endpoint=defect,
               normal_endpoint=net-defect, margin_bp=u, change_bp=w-u,
               abs_change_bp=np.abs(w-u), defect_shift_bp=dd[:, None],
               normal_shift_bp=dn)
    result = {}
    for band, mask in zip(BANDS, (np.ones_like(u, bool), np.abs(u) < 100, np.abs(u) >= 100)):
        totals = {k: np.bincount(cell[mask], weights=np.broadcast_to(x, u.shape)[mask], minlength=9)
                  for k, x in raw.items()}
        for j, cell_name in enumerate(CELLS):
            result[band, *cell_name] = {k: x[j] for k, x in totals.items()}
        result[band, "all", "all"] = {k: x.sum() for k, x in totals.items()}
    for r in result.values():
        r["setting_up_pct"] = 100*r["up"]/r["pairs"] if r["pairs"] else 0
        r["settings"] = int(r["pairs"] > 0)
        for field in ("fixed", "new", "net", "defect_endpoint", "normal_endpoint"):
            r[field+"_pp"] = 100*r[field]/u.size
    return result


def combine(rows, repeated=False):
    # Raw counts never change weight. Product/setting contributions are means.
    # A duplicate product gets one half weight per panel in macro12.
    weights = defaultdict(int)
    for p, c, t in rows:
        weights[c] += 1
    assert all(n in ((5, 10) if repeated else (5,)) for n in weights.values())
    out = defaultdict(float)
    for (p, c, t), row in rows.items():
        for k, v in row.items():
            out[k] += v/(len(weights)*weights[c]) if k.endswith("_pp") else v
    n = int(out["pairs"])
    assert n == out["old_correct"] + out["old_wrong"] + out["old_tied"]
    assert out["net"] == out["fixed"] - out["new"]
    assert abs(out["net_pp"]-out["defect_endpoint_pp"]-out["normal_endpoint_pp"]) < EPS
    d = dict(pairs=n, products=len(weights), up=int(out["up"]),
             up_pct=100*out["up"]/n if n else "",
             mean_equal_setting_up_pct=out["setting_up_pct"]/out["settings"] if n else "",
             nonempty_settings=int(out["settings"]))
    for k in ("old_wrong", "old_correct", "old_tied", "new_tied"):
        d[k] = int(out[k])
    for k in ("fixed", "new", "net", "fixed_pp", "new_pp", "defect_endpoint_pp", "normal_endpoint_pp"):
        d[k] = out[k]
    d["delta_auc_contrib"] = out["net_pp"]
    for k in ("margin_bp", "change_bp", "abs_change_bp", "defect_shift_bp", "normal_shift_bp"):
        d["mean_"+k] = out[k]/n if n else ""
    return d


def audit(data, runs):
    out = {table: [] for table in ("panels", "products", "leave_one_out",
                                    "quartiles", "quartile_products")}
    for method, base in runs:
        blocks = {k: pair_block(v, method, base) for k, v in data.items()}
        for p in (*PANELS, "macro12"):
            pooled = p == "macro12"
            keys = [k for k in blocks if pooled or k[0] == p]
            products = sorted({k[1] for k in keys})
            assert len(products) == (12 if pooled else 9)
            for band in BANDS:
                tag = dict(panel=p, method=method, baseline=base, band=band)
                for defect, normal in [("all", "all"), *CELLS]:
                    split = defect != "all"
                    label = dict(defect=defect, normal=normal) if split else {}
                    rows = {k: blocks[k][band, defect, normal] for k in keys}
                    whole = combine(rows, pooled)
                    out["quartiles" if split else "panels"].append(dict(**tag, **label, **whole))
                    for c in products:
                        sub = combine({k: r for k, r in rows.items() if k[1] == c}, pooled)
                        item = dict(**tag, product=c, **label, **sub)
                        out["quartile_products" if split else "products"].append(item)
                        if not split:
                            left = combine({k: r for k, r in rows.items() if k[1] != c}, pooled)
                            assert left["net"] == whole["net"] - sub["net"]
                            assert abs(left["delta_auc_contrib"]*(len(products)-1)
                                       + sub["delta_auc_contrib"]
                                       - whole["delta_auc_contrib"]*len(products)) < EPS
                            out["leave_one_out"].append(dict(**tag, dropped=c, **left))
    for table, grouping in (("panels", ()), ("products", ("product",)),
                            ("leave_one_out", ("dropped",)), ("quartiles", ("defect", "normal")),
                            ("quartile_products", ("product", "defect", "normal"))):
        bands = defaultdict(dict)
        for r in out[table]:
            key = tuple(r[f] for f in ("method", "baseline", "panel", *grouping))
            bands[key][r["band"]] = r
        for d in bands.values():
            for field in ("pairs", "fixed", "new", "net", "delta_auc_contrib"):
                assert abs(d["all"][field]-d["under100"][field]-d["rest"][field]) < EPS
    for total, cells in (("panels", "quartiles"), ("products", "quartile_products")):
        def group(r):
            return (r["method"], r["baseline"], r["panel"], r.get("product"), r["band"])
        strata = defaultdict(list)
        for r in out[cells]:
            strata[group(r)].append(r)
        for r in out[total]:
            entries = strata.pop(group(r))
            assert len(entries) == 9
            for field in ("pairs", "fixed", "new", "net", "up", "delta_auc_contrib"):
                assert abs(r[field]-sum(x[field] for x in entries)) < EPS
            if r["band"] == "all":
                assert all(x["pairs"] > 0 for x in entries)
        assert not strata
    return out


def validate(out):
    ref = HIST / "review/margin_replay.csv"
    assert sha(ref) == REVIEW_HASH
    key = lambda r: (r["panel"], r["method"], r["baseline"], r["band"])
    saved = {key(r): r for r in read(ref) if r["run"] == "R174"}
    assert len(saved) == 24
    for row in out["panels"]:
        if row["panel"] == "macro12":
            continue
        for field, v in saved.pop(key(row)).items():
            if field not in ("run", "method", "baseline", "band", "panel") and v:
                assert abs(float(v)-row[field]) < EPS, field
    assert not saved
    meta_path = HIST / "analysis/analysis_checks.json"
    assert sha(meta_path) == META_HASH
    pins = json.loads(meta_path.read_bytes())["outputs_sha256"]
    for table, name, field in (("products", "contrasts_product", "product"),
                               ("leave_one_out", "leave_one_out", "dropped"),
                               ("panels", "macro12", None)):
        path = HIST / "analysis" / (name+".csv")
        assert sha(path) == pins[name]
        old = {(r.get("panel", "macro12"), r["method"], r["control"], r.get(field)): r for r in read(path)}
        for r in out[table]:
            if r["band"] != "all" or (r["panel"] == "macro12") != (field is None):
                continue
            h = old[r["panel"], r["method"], r["baseline"], r.get(field)]
            assert abs(float(h["delta_auc"])-r["delta_auc_contrib"]) < EPS
            if field:
                assert all(float(h[k]) == r[j] for k, j in (("fixed", "fixed"), ("introduced", "new"), ("net", "net")))
    print("PASS R174 24 margin rows, product and leave-one-out contrasts, paired macro12.")


def main(validate_only):
    src = HIST if validate_only else HERE
    runs = HISTORY if validate_only else [("Surface", b) for b in CONTROLS]
    data, seal = inputs(src, runs)
    out = audit(data, runs)
    if validate_only:
        validate(out)
        return
    assert sha(src / "predictions.csv") == seal and sha(LABELS) == LABEL_HASH
    dest = HERE / "boundary"
    dest.mkdir(exist_ok=True)
    hashes = {}
    for table, rows in out.items():
        path = dest / (table+".csv")
        tmp = path.with_suffix(".part")
        with tmp.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(path)
        hashes[path.name] = sha(path)
    info = dict(code_sha256=sha(Path(__file__)), predictions_sha256=seal,
                labels_sha256=LABEL_HASH, outputs_sha256=hashes, threshold_bp=100,
                controls=CONTROLS, definitions=__doc__)
    (dest / "checks.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    for r in out["panels"]:
        if r["panel"] == "macro12":
            print(r["baseline"], r["band"], r["fixed"], r["new"], r["net"],
                  "macro12 delta contribution", round(r["delta_auc_contrib"], 6))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true", help="R174-only in-memory regression")
    main(parser.parse_args().validate)
