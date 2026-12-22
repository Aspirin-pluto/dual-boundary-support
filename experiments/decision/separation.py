"""Finite example with two answer histories and the same two chains."""
from itertools import combinations,product
from fractions import Fraction as Q
from pathlib import Path
import json,sys
assert __debug__
def example(m):
    base='bauxyvht'
    ca,cb='avxu','byht'
    # Eight separate tie groups, m parts per group. Every path is feasible.
    def rank(s):return {g:2*i*m+m-1 for i,g in enumerate(s)}
    b=rank(base)
    target={**b,**{g:b[g]+rank(ca)[g]-rank('auxv')[g] for g in ca}}
    scores={g:i+1 for i,g in enumerate(base)}
    near={**scores,'v':Q(9,4),'x':Q(5,2)}
    assert all(near[g]<=scores[g] for g in base) and ''.join(sorted(ca,key=near.get))==ca
    paths=[]
    for ix in combinations(range(8),4):
        a,c=iter(ca),iter(cb)
        paths.append(''.join(next(a) if i in ix else next(c) for i in range(8)))
    assert len(paths)==70
    out=[];regrets=[]
    for x in [0,1]:
        known=dict(b=0,u=1,v=0,x=x,y=1-x,h=1)
        truths=[]
        for i,j in product(range(m+1),repeat=2):
            labels=dict(a=i,t=j,**{g:k*m for g,k in known.items()})
            assert sum((target[g]-b[g])*labels[g] for g in ca)==4*m*m
            truths.append(labels)
        lower=[]
        for path in paths:
            r=rank(path)
            p=min(sum((r[g]-b[g])*y[g] for g in base)//2 for y in truths)
            # Top ceil(8m/10) never exceeds one group. Ties have equal weight.
            h=min(Q((8*m+9)//10,m)*(y[path[-1]]-y['t']) for y in truths)
            lower.append((min(0,p),h,p,-m*sum(abs(r[g]-target[g]) for g in base)))
        opt=max(lower)
        assert opt[:3]==(0,0,(3+x)*m*m)
        winners=[a for a,k in zip(paths,lower) if k[:3]==opt[:3]]
        out.append(dict(x=x,y=1-x,lower=opt[2],hit_floor=str(opt[1]),winners=winners))
        regrets.append([opt[2]-k[2] for k in lower])
        if '--crosscheck' in sys.argv:
            sys.path.insert(0,str(Path(__file__).resolve().parent))
            from frontier import solve
            keys=[g for g in base for _ in range(m)]
            chains=[[tuple(i for i,k in enumerate(keys) if k==g) for g in c] for c in (cb,ca)]
            row=dict(BB=[b[g] for g in keys],target=[target[g] for g in keys])
            z,s=solve(chains,row,{i:known[g] for i,g in enumerate(keys) if g in known})
            assert s['gain2']==2*opt[2] and Q(s['hit_cap'])==0
    regret=min(map(max,zip(*regrets)))
    assert regret==m*m
    return dict(m=m,paths=70,distinct_count_pairs=(m+1)**2,worlds=out,minimax_regret=regret)
if __name__=='__main__':
    for i in (1,2,4):example(i)
    print(json.dumps(example(8)))
