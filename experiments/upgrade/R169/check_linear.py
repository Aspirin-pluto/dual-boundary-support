"""Check the submitted positive evidence without SciPy, a solver, or any search over label vectors.
Also check one concrete counterexample per single deletion. For global minimality see verify.py.
"""
from pathlib import Path
import csv, json, hashlib
from fractions import Fraction as F
from math import lcm
from collections import Counter
if not __debug__: raise ValueError("Assertions required")
base=Path(__file__).resolve().parent
raw=(base/"proofs.json").read_bytes()
assert hashlib.sha256(raw).hexdigest()=="583c3a6af858cdfae582ebc037fdb5f67887e6bce53746fbfef592ef72455557"
records=json.loads(raw)
def read(name):
    with (base/name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))
def at_low(a,fixed,free,k):
    return sum(a[i] for i in fixed)+sum(sorted(a[i] for i in free)[:k])
def wins2(row,y):
    return sum(2*(row[i]>row[j])+(row[i]==row[j]) for i,x in enumerate(y) if x for j,z in enumerate(y) if not z)
def pair_floor(B,V,h):
    return min(sum((w-v)*h[i] if i in h else min(0,w-v) for i,(v,w) in enumerate(zip(old,new)))
               for old,new in zip(B,V))
certs=read("anchor_detail.csv")
lookup={(r["key"],int(r["ref"]),int(r["p"])):r for r in certs}
checks=read("mip_check.csv")
verdicts={(r["key"],int(r["drop"])):r for r in checks}
assert len(lookup)==len(certs) and len(verdicts)==len(checks)
for obj in records:
    Q=dict(obj["Q"]); known={i:Q[i] for i in obj["chosen"]}
    ones=[i for i in known if known[i]];free=[i for i in range(32) if i not in known]
    B,V=obj["B"],obj["V"]
    assert pair_floor(B,V,known)>=0
    for r,new in enumerate(V):
        M=[[a-b for a,b in zip(new,old)] for old in B]
        for k in range(len(free)+1):
            p=len(ones)+k
            if not 0<p<32:continue
            ct=lookup.pop((obj["key"],r,p))
            q=(p*(32-p)+49)//50
            assert q==int(ct["q"])
            bounds=[at_low(row,ones,free,k) for row in M]
            assert max(bounds)==int(ct["best_minimum"])
            proof=json.loads(ct["proof"])
            if ct["kind"]=="anchor":
                assert len(proof)==1 and 0<=proof[0]<5 and bounds[proof[0]]>=q
            else:
                assert ct["kind"]=="mixture" and max(bounds)<q
                w=list(map(F,proof))
                assert len(w)==5 and min(w)>=0 and sum(w)==1
                scale=lcm(*(a.denominator for a in w))
                coeff=[int(scale*a) for a in w]
                diff=[sum(a*b for a,b in zip(coeff,col)) for col in zip(*M)]
                assert at_low(diff,ones,free,k)>scale*(q-1)
    assert verdicts.pop((obj["key"],-1))["result"]=="certified"
    for i in known:
        a=verdicts.pop((obj["key"],i))
        y=list(map(int,a["witness"]))
        assert len(y)==32 and set(y)=={0,1}
        assert [j for j in known if y[j]!=Q[j]]==[i]
        old,new=[list(wins2(row,y) for row in m) for m in (B,V)]
        bad_pair=any(v<b for v,b in zip(new,old))
        bad_floor=50*(min(new)-min(old))<sum(y)*(32-sum(y))
        assert bad_pair or bad_floor
        assert a["result"]==("R_violation" if bad_pair else "W_violation")
assert not lookup and not verdicts
print(Counter(r["kind"] for r in certs),Counter(r["result"] for r in checks))
print("Validated all positive certificates and all single-deletion counterexamples.")
