"""Fixed-gate robust queue optimization, integer pair gains and rational hit gains."""
from fractions import Fraction as Q
from itertools import accumulate, groupby, product
from math import prod


def priority(obj):
    gain,hit,cost=obj
    return min(gain,0),hit,gain,-cost


def _membership(bb,k):
    n=len(bb)
    gate=sorted(bb)[n-k]
    share=Q(k-sum(x>gate for x in bb),bb.count(gate))
    return [int(x>gate) if x!=gate else share for x in bb]


def solve(chains,row,known):
    """Return doubled midranks and certificate statistics. Chains low to high.
    Inputs: disjoint non-splittable tie blocks, doubled BB and target ranks,
    and a dictionary mapping queried zero-based image indices to binary answers.
    """
    bb,goal=row['BB'],row['target']
    n=len(bb)
    chains=[c for c in chains if c]
    assert n and sorted(i for c in chains for g in c for i in g)==list(range(n))
    assert all(g for c in chains for g in c)
    assert all(0<=i<n and v in (0,1) for i,v in known.items())
    k=(n+9)//10
    boundary=n-k
    before=_membership(bb,k)

    def hit(group,w):
        result=0
        for i in group:
            h=w-before[i]
            result+=known[i]*h if i in known else min(h,0)
        return result

    counts=[list(accumulate(map(len,c),initial=0)) for c in chains]
    dims=list(map(len,counts))
    stride=[prod(dims[j+1:]) for j in range(len(dims))]
    size=prod(dims)
    # Per-chain contribution when the first t blocks have been excluded.
    by_chain=[]
    for c in chains:
        v=[sum(hit(g,1) for g in c)]
        for g in c:
            v.append(v[-1]+hit(g,0)-hit(g,1))
        by_chain.append(v)
    # A state is a tuple of prefix sizes. Mixed-radix offsets give a topological order.
    out=[[] for _ in range(size)]
    left=[None]*size
    prev=[None]*size
    left[0]=(0,0)
    edges=0
    for src,state in enumerate(product(*(range(d) for d in dims))):
        pos=sum(counts[j][t] for j,t in enumerate(state))
        hnode=sum(by_chain[j][t] for j,t in enumerate(state))
        for j,t in enumerate(state):
            if t==len(chains[j]):
                continue
            g=chains[j][t]
            dst=src+stride[j]
            end=pos+len(g)
            rank=pos+end-1
            gain=cost=0
            for i in g:
                d=rank-bb[i]
                gain+=known[i]*d if i in known else min(d,0)
                cost+=abs(rank-goal[i])
            h=None
            if pos<=boundary<end:
                h=hnode-hit(g,1)+hit(g,Q(end-boundary,len(g)))
            out[src].append((dst,g,rank,gain,cost,h))
            edges+=1
            val=(left[src][0]+gain,left[src][1]-cost)
            if left[dst] is None or val>left[dst]:
                left[dst]=val
                prev[dst]=(src,g,rank)
    right=[None]*size
    succ=[None]*size
    right[-1]=(0,0)
    for src in range(size-2,-1,-1):
        for dst,g,rank,gain,cost,h in out[src]:
            val=(right[dst][0]+gain,right[dst][1]-cost)
            if right[src] is None or val>right[src]:
                right[src]=val
                succ[src]=(dst,g,rank)
    assert left[-1]==right[0]
    best=None
    cuts=0
    for src,links in enumerate(out):
        for dst,g,rank,gain,cost,h in links:
            if h is None:
                continue
            cuts+=1
            pair=left[src][0]+gain+right[dst][0]
            dist=cost-left[src][1]-right[dst][1]
            score=priority((pair,h,dist))
            if best is None or score>best:
                best=score
                center=(src,dst,g,rank)
    assert best is not None and best[0]==min(0,left[-1][0])
    z=[None]*n
    src,dst,g,r=center
    for i in g:
        z[i]=r
    for u,links in ((src,prev),(dst,succ)):
        while links[u] is not None:
            u,g,r=links[u]
            for i in g:
                assert z[i] is None
                z[i]=r
    assert sum(z)==n*(n-1)
    assert edges==sum((d-1)*(size//d) for d in dims)
    return z,dict(pair_cap2=left[-1][0],hit_cap=str(best[1]),gain2=best[2],
                  cost=-best[3],states=size,edges=edges,cuts=cuts)
