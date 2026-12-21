#!/usr/bin/env python3
"""Replay Select under a shared remaining-positive count. Only R9 data are read."""
import argparse
from collections import defaultdict
import csv
import ctypes
from fractions import Fraction
import io
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
N, H, M = 32, 24, 5
OUT = ((np.arange(1 << (N-H))[:, None] >> np.arange(N-H)) & 1).astype(np.int32)
OUT_COUNT = OUT.sum(axis=1, dtype=np.int32)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def midranks(scores):
    a, b = scores[:, :, None], scores[:, None, :]
    return (2*(a>b).sum(axis=2) + (a==b).sum(axis=2) - 1).astype(np.int32)


def make_panel(folder, product, half):
    columns = slice(half*N, (half+1)*N)
    with np.load(folder/"full"/"scores"/(product+".npz"), allow_pickle=False) as file:
        h, m, f = [file[k][:, columns] for k in ("H", "M", "F")]
    check(h.shape == m.shape == f.shape == (M, N) and
          all(np.isfinite(x).all() for x in (h, m, f)), "Invalid scores")
    # Stored binary values share an exact dyadic denominator.
    den = max(float(x).as_integer_ratio()[1] for x in np.r_[h, m].ravel())
    h, m = (np.array([[int(float(x)*den) for x in row] for row in a], dtype=object)
            for a in (h, m))
    events = defaultdict(list)
    for r in range(M):
        for i in range(N):
            for j in range(i):
                dm = m[r,i] - m[r,j]
                if dm:
                    t = Fraction(h[r,i] - h[r,j], dm)
                    if 0 <= t <= 1:
                        events[t].append((r,i,j) if dm > 0 else (r,j,i))
    states, left = [midranks(h)], [Fraction(0)]
    for t in sorted(events):
        # Moving into or out of a tie changes each doubled rank by one.
        for _ in range(1 if t in (0,1) else 2):
            ranks = states[-1].copy()
            for r, down, up in events[t]:
                ranks[r,down] -= 1
                ranks[r,up] += 1
            states.append(ranks)
            left.append(t)
    base, path = midranks(f), np.stack(states)
    check(np.array_equal(path[-1], midranks(h-m)) and
          (path.sum(2)==N*(N-1)).all(), "Bad crossing path")
    widths = [float(y-x) for x, y in zip(left, left[1:]+[Fraction(1)])]
    weights = [math.fsum(w*int(v) for w,v in zip(widths, row))
               for row in ((path-base)**2).sum(axis=1).T]
    order = sorted(range(N), key=lambda i: (-weights[i], i))
    return base[:,order], path[:,:,order], order, h[:,order], m[:,order]


def q(count):
    return (count*(N-count)+49)//50


class Screens:
    """At each prefix either test uses only the known answers and frozen scores."""
    def __init__(self, base, path):
        rows, loc = np.unique(np.vstack((base, path.reshape(-1,N))),
                              axis=0, return_inverse=True)
        loc = loc.ravel()
        self.keep = loc[:M]
        self.change = loc[M:].reshape(-1,M)
        self.diff = rows[:,None,:] - base[None,:,:]
        self.tail = self.diff[:,:,H:] @ OUT.T
        self.worst = np.minimum(self.diff[:,:,H:], 0).sum(2, dtype=np.int32)

    def passes(self, bound, required):
        # A single row option must work for every outside assignment. Its
        # favorable comparison row can depend on that outside assignment.
        gain = ((bound[:,:,None] + self.tail).max(axis=1) >= required).all(axis=1)
        paired = bound + self.worst >= 0
        switched = gain[self.change] & paired[self.change, np.arange(M)]
        return bool((switched | gain[self.keep]).all(axis=1).any())

    def at_prefix(self, answers):
        k = len(answers)
        p = int(answers.sum()) + OUT_COUNT
        initial = self.diff[:,:,:k] @ answers
        free = self.diff[:,:,k:H]
        # The existing one-node screen uses separate unrestricted assignments
        # and the smaller threshold at the two extreme counts.
        ceiling = initial + np.maximum(free,0).sum(axis=2, dtype=np.int32)
        screen = self.passes(ceiling, np.minimum(q(p), q(p+H-k)))
        # Every comparison now uses exactly j favorable scheduled positives.
        # Negative increments are retained if j requires them.
        descending = np.sort(free, axis=2)[:,:,::-1]
        best = initial.copy()
        for j in range(H-k+1):
            if j:
                best += descending[:,:,j-1]
            if self.passes(best, q(p+j)):
                check(screen, "A positive stratum violated the older bound")
                return screen, j
        return screen, None

    def replay(self, trace):
        # Replay the common original policy's first terminal verdict. Only
        # a failed screen can shorten it. Each comparison stops separately.
        answers, count_time, loose_time = [], None, None
        kmax = len(trace)
        for k in range(kmax+1):
            loose, j = self.at_prefix(np.asarray(answers, dtype=np.int32))
            if count_time is not None:
                check(j is None, "Feasibility returned after count-screen failure")
            if count_time is None and j is None:
                count_time = k
            if not loose or k == kmax:
                loose_time = k
                break
            answers.append(trace[k][1])
        return loose_time, kmax if count_time is None else count_time, count_time is None


def compile_verifier(source, folder):
    # Use R9's independent verifier only for the exact lower-bound check.
    so = Path(folder)/"verify.so"
    env = dict(os.environ, TMPDIR=str(folder))
    subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC",
                    str(source/"horizon/verify_horizon.cpp"), "-o", str(so)],
                   cwd=folder, env=env, check=True)
    audit = ctypes.CDLL(str(so)).audit_horizon
    array = lambda dtype: np.ctypeslib.ndpointer(dtype=dtype, flags="C_CONTIGUOUS")
    audit.argtypes = [ctypes.c_int]*5 + [array(np.int16), array(np.int16),
                     array(np.int8), array(np.uint64), ctypes.c_double]
    audit.restype = ctypes.c_int
    return audit


def verify_action(base, h, m, prefix, action):
    # Direct enumeration, chunked. For a GO prefix this checks all completions.
    # For a hypothetical 24-answer witness it checks all 256 outside labelings.
    t, mask = Fraction(action["t"]), int(action["mask"])
    check(0<=t<=1 and 0<mask<1<<M, "Invalid archived action")
    at_t = midranks(h*t.denominator-m*t.numerator)
    chosen = np.array([(mask>>i)&1 for i in range(M)], dtype=bool)
    deployed = np.where(chosen[:,None], at_t, base)
    k = len(prefix)
    total = 1<<(N-k)
    for offset in range(0, total, 32768):
        ids = np.arange(offset,min(offset+32768,total),dtype=np.int32)
        labels = np.empty((len(ids),N), dtype=np.int32)
        labels[:,:k] = prefix
        labels[:,k:] = (ids[:,None] >> np.arange(N-k,dtype=np.int32)) & 1
        old, new = labels @ base.T, labels @ deployed.T
        check((new>=old).all() and
              (new.min(axis=1)>=old.min(axis=1)+q(labels.sum(1))).all(),
              "Action failed a compatible completion")


def cases(root, group):
    if group == "external":
        rows = csv_rows(root/"external/lots.csv")
        verified = read_json(root/"external/verified.json")
    else:
        rows = [r for r in csv_rows(root/"diagnosis/diagnostics.csv") if r["panel"]==group]
        verified = read_json(root/"horizon"/(group+"_verified.json"))["records"]
        early = {(r["product"],r["lot"]):r for r in read_json(root/"horizon"/(group+".json"))
                 if r["mode"]=="select"}
    checks = {(r["product"],r["lot"]):r for r in verified if r["mode"]=="select"}
    for row in rows:
        if row["mode"]!="select":
            continue
        product, lot = row["product"], row["lot"]
        key = (product, lot)
        if group == "external":
            folder = root/"external"
            half = "AB".index(lot)
            act = read_json(folder/"actions"/(product+".json"))[half]
            old, exact = act["original"]["select"], act["early"]["select"]
            check(int(row["screened"])==act["screen"]["select"], "Screen record mismatch")
        elif group == "main":
            folder, half = root, "AB".index(lot)
            old = read_json(root/"results/actions"/(product+".json"))[lot]["select"]
            exact = early[key]
        else:
            pair, half = divmod(int(lot[1:])-1,2)
            folder = root/"extension"/f"pair{pair}"
            old = read_json(root/"extension/results"/f"{product}_{pair}.json")["records"][half]["select"]
            exact = early[key]
        yield row, folder, half, old, exact, checks[key]


def run_one(audit, group, row, folder, half, old, exact, verified):
    product, lot = row["product"], row["lot"]
    base, path, order, h, m = make_panel(folder,product,half)
    trace = old["trace"]
    labels = [bit for i,bit in trace]
    original = len(trace)
    check([i for i,bit in trace] == order[:original] and set(labels)<={0,1} and
          original<=H and original==int(row["original"])==old["cost"]==verified["original_cost"],
          "Bad original trace or schedule")
    loose, count, live = Screens(base,path).replay(trace)
    lower = int(row["early" if group=="external" else "exact"])
    check(verified["verified"] and lower==exact["cost"]==verified["cost"] and
          row["decision"]==old["decision"]==verified["decision"] and
          loose==int(row["screened"]) and lower<=count<=loose<=original,
          f"Bounds or replay mismatch on {group} {product} {lot}")
    if old["decision"]=="GO":
        check(live and exact["terminal"]=="GO" and lower==original and
              all(old[k]==exact[k]==verified[k] for k in ("t","mask")),
              "Approval changed")
        verify_action(base,h,m,labels,old)
    else:
        check(exact["terminal"]=="KEEP" and verified["states"]==len(path),
              "Inconsistent negative endpoint")
        if lower>0:
            witness = exact["witness"]
            check(len(witness)==H and set(witness)<={0,1} and
                  witness[:lower-1]==labels[:lower-1] and
                  witness[lower-1]!=labels[lower-1], "Bad predecessor witness")
            verify_action(base,h,m,witness,verified["predecessor"])
        stats = np.zeros(5, dtype=np.uint64)
        result = audit(N,H,lower,1,len(path),np.ascontiguousarray(path,np.int16),
                       np.ascontiguousarray(base,np.int16),np.asarray(labels[:lower],np.int8),
                       stats,300.)
        check(result==-1 and int(stats[2])==len(path)*(1<<(H-lower)),
              "Incomplete exact exclusion or timeout")
    return dict(panel=group,product=product,lot=lot,mode="select",
                decision=old["decision"], original=original, screened=loose,
                stratified=count, exact=lower, saved_vs_screen=loose-count,
                extra_saved_by_exact=count-lower, mask=old["mask"],t=old["t"] or "",
                verified=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE.parents[1]/"R9")
    parser.add_argument("--write", action="store_true", help="Regenerate the two local outputs")
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    check(HERE!=source and source not in HERE.parents,"Keep output separate from input")
    all_rows, panels = [], []
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        audit = compile_verifier(source,tmp)
        for group,n in (("main",30),("extension",12),("external",18)):
            rows = [run_one(audit,group,*case) for case in cases(source,group)]
            check(len(rows)==len({(r["product"],r["lot"]) for r in rows})==n,
                  "Wrong panel or duplicate lot")
            sums = {k:sum(r[k] for r in rows) for k in ("original","screened","stratified",
                    "exact","saved_vs_screen","extra_saved_by_exact")}
            summary = dict(panel=group,lots=n,approvals=sum(r["decision"]=="GO" for r in rows),
                           **sums, stratified_shorter_lots=sum(r["saved_vs_screen"]>0 for r in rows),
                           exact_shorter_lots=sum(r["extra_saved_by_exact"]>0 for r in rows))
            print(summary,flush=True)
            panels.append(summary)
            all_rows.extend(rows)
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out,fieldnames=list(all_rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(all_rows)
    for name,data in (("lots.csv",out.getvalue()),("summary.json",json.dumps(panels,indent=2)+"\n")):
        target = HERE/name
        if args.write:
            target.write_bytes(data.encode())
        else:
            check(target.read_bytes()==data.encode(),f"Replay does not match {target}")
    print("All 60 Select records verified.")


if __name__=="__main__":
    main()
