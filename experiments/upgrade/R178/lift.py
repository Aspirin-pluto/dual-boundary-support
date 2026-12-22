from fractions import Fraction as Q
from itertools import product, groupby, accumulate
from collections import defaultdict

def chain(ids,z):
    return [tuple(g) for _,g in groupby(sorted(ids,key=z.__getitem__),key=z.__getitem__)]
def ranks(x):
    r=[0]*len(x);i=0
    for group in chain(range(len(x)),x):
        for k in group:r[k]=2*i+len(group)-1
        i+=len(group)
    return r
def interleave(chains,goal):
    # Blocks of ties must be taken together. Positions and ranks in half units.
    chains=[a for a in chains if a]
    lens=[list(accumulate(map(len,a),initial=0)) for a in chains]
    start=(0,)*len(lens)
    dp={start:(0,0,-1)}
    for state in product(*(range(len(x)) for x in lens)):
        if state==start:continue
        total=sum(x[j] for x,j in zip(lens,state))
        best=None
        for k,num in enumerate(state):
            if not num:continue
            prev=state[:k]+(num-1,)+state[k+1:]
            block=chains[k][num-1]
            mid=2*total-len(block)-1
            a,b,_=dp[prev]
            # Singletons dominate, avoid repeated allocations.
            for i in block:
                e=mid-goal[i];a+=abs(e);b+=e*e
            value=a,b,k
            if best is None or value<best:best=value
        dp[state]=best
    pos=[len(a) for a in chains]
    cost=dp[tuple(pos)][0]
    result=[None]*len(goal);n=len(goal)
    while n:
        k=dp[tuple(pos)][-1];pos[k]-=1
        block=chains[k][pos[k]]
        for i in block:result[i]=2*n-len(block)-1
        n-=len(block)
    assert ranks(result)==result and sum(abs(x-y) for x,y in zip(result,goal))==cost
    return result,len(dp)
def build(bb,raw,active):
    base=ranks(bb);z=ranks(raw)
    assert len(set(bb))==len(bb)
    if not active:
        assert base==z
        return dict(BB=base,Raw=z,Slots=base,Lift=base,target=base,states=0)
    keep=[i for i in range(len(bb)) if i//32 not in active]
    slot=bb.copy();target=base.copy()
    chains=[chain(keep,bb)]
    for j in sorted(active):
        lo=j*32
        a=ranks(bb[lo:lo+32]);b=ranks(raw[lo:lo+32])
        for i in range(32):target[i+lo]+=b[i]-a[i]
        blocks=chain(range(lo,lo+32),raw)
        val=sorted(bb[lo:lo+32]);u=0
        for g in blocks:
            avg=sum(val[u:u+len(g)])/len(g)
            for i in g:slot[i]=avg
            u+=len(g)
        chains.append(blocks)
    s=ranks(slot)
    y,n=interleave(chains,target)
    for x in (s,y):
        assert ranks([x[k] for k in keep])==ranks([bb[k] for k in keep])
        for j in active:assert ranks(x[j*32:j*32+32])==ranks(raw[j*32:j*32+32])
    return dict(BB=base,Raw=z,Slots=s,Lift=y,target=target,states=n)
