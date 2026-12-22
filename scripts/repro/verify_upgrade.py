"""Verify the R19–180 archive and recompute the R170, R179 and R180 counts."""
import ast
import csv
import hashlib
import io
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "research/results/upgrade"


def rows(name):
    with (DATA / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check(got, expected, label):
    if got != expected:
        raise ValueError(f"{label}: {got!r} != {expected!r}")


def totals(records, fields):
    return [sum(int(r[f]) for r in records) for f in fields.split()]


def main():
    manifest = rows("manifest.csv")
    for entry in manifest:
        p = ROOT / entry["path"]
        text = p.read_text(encoding="utf-8")
        b = text.encode()
        check(hashlib.sha256(b).hexdigest(), entry["sha256"], p)
        check(len(b), int(entry["bytes"]), p)
        if p.suffix == ".csv":
            check(len(list(csv.reader(io.StringIO(text)))) - 1, int(entry["rows"]), p)
        elif p.suffix == ".py":
            ast.parse(text)
    print(f"{len(manifest)} files verified")
    ranking = runpy.run_path(str(ROOT / "experiments/upgrade/R179/queues/freeze.py"))
    check(ranking["test"](), 243, "R179 projection tests")
    history = [r for r in rows("R170/summary.csv") if r["group"] == "all"]
    check(totals(history, "lots GO full count hull exact"), [75,13,25,1445,1318,1312], "R170")
    queues = {r["rule"]: r for r in rows("R179/queues/summary.csv") if r["panel"] == "All"}
    for method, lost in [("Raw",7), ("Slots",1), ("Lift",0), ("ScorePAVA",0)]:
        check(totals([queues[method]], "changed down"), [19,lost], method)
    batches = rows("R180/audit/comparison/batches.csv") + rows("R180/audit/m2/comparison/batches.csv")
    check(len({(r["product"], r["lot"]) for r in batches}), 10, "unique lots")
    check(totals(batches, "full_go exact_go miss wrong_go count hull exact factor same_action"),
          [6,4,2,0,186,184,183,185,10], "R180 audit")
    check(totals(batches, "Near_neg_refs Exact_neg_refs Exact_positive_refs"), [21,0,9], "paired signs")
    panel = rows("R180/validation.csv")
    check(totals(panel, "images defects slots BB_hit Lift_hit Slots_hit"), [320,175,165,165,165,165], "review")
    for r in panel:
        print(r["product"], " ".join(f"{m}={float(r[m+'_auc']):.3f}" for m in ("BB","Lift","Slots","Free")))
    for audit, method, expected in [("Exact","Lift",[183,6,189]), ("Factor","Slots",[185,0,185])]:
        bill = [r for r in rows("R180/delivery/bill.csv") if (r["audit"],r["method"]) == (audit,method)]
        check(totals(bill,"audit_labels extra total"), expected, (audit,method))
    print("R170 / R179 / R180 reconciled")


if __name__ == "__main__":
    main()
