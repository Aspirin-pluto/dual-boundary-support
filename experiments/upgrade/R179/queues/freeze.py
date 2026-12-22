from fractions import Fraction as Q
from itertools import product, groupby, accumulate
from collections import defaultdict

def blocks(ids,values):
    return [tuple(g) for _,g in groupby(sorted(ids,key=values.__getitem__),key=values.__getitem__)]
def ranks(z):
    r=[0]*len(z);lo=0
    for group in blocks(range(len(z)),z):
        for i in group:r[i]=2*lo+len(group)-1
        lo+=len(group)
    return r
def pava(chain,values):
    pools=[]
    for block in chain:
        pools.append((sum((Q(values[i]) for i in block),Q(0)),len(block)))
        while len(pools)>1:
            a,n=pools[-2];b,m=pools[-1]
            if a*m<=b*n:break
            pools[-2:]=[(a+b,n+m)]
    return [s/n for s,n in pools for _ in range(n)]
def projection(chains,values):
    keys=[None]*len(values)
    for c,chain in enumerate(chains):
        fit=pava(chain,values)
        j=0
        for b,block in enumerate(chain):
            for i in block:
                keys[i]=(fit[j],c,b)
                j+=1
    assert all(v is not None for v in keys)
    return ranks(keys)
def bound(r,g):
    return sum(abs(x-y) for x,y in zip(r,g))
def check_lift(chains,goal,actual):
    # Independent forward shortest path: append an intact tie group, no backtrace.
    counts=[list(accumulate(map(len,c),initial=0)) for c in chains]
    dims=tuple(map(len,chains))
    best={(0,)*len(chains):(0,0)}
    for node in product(*(range(d+1) for d in dims)):
        i=sum(s[a] for s,a in zip(counts,node))
        for k,a in enumerate(node):
            if a==dims[k]:continue
            dest=node[:k]+(a+1,)+node[k+1:]
            block=chains[k][a]
            err=[2*i+len(block)-1-goal[j] for j in block]
            x,y=best[node]
            score=x+sum(map(abs,err)),y+sum(v*v for v in err)
            best[dest]=min(best.get(dest,score),score)
    assert best[dims]==(bound(actual,goal),sum((v-u)**2 for v,u in zip(actual,goal)))
def test():
    # All fitted partitions of short chains. Fixed input ties must be indivisible.
    cnt=0
    for chain in [[(0,),(1,),(2,),(3,)],[(1,2),(0,),(3,)],[(0,),(1,2,3)]]:
        for v in product(range(3),repeat=4):
            costs=[]
            for breaks in product([False,True],repeat=len(chain)-1):
                parts=[list(chain[0])]
                for br,block in zip(breaks,chain[1:]):
                    if br:parts.append([])
                    parts[-1].extend(block)
                vals=[Q(sum(v[i] for i in part),len(part)) for part in parts]
                if vals==sorted(vals):
                    costs.append(sum((v[i]-x)**2 for x,part in zip(vals,parts) for i in part))
            fit=pava(chain,v)
            assert sum((v[i]-x)**2 for i,x in zip(sum(chain,()),fit))==min(costs)
            assert blocks(range(4),projection([[],chain],v))==chain
            cnt+=1
    assert projection([[(0,)],[(1,),(2,3)]],[1,3,0,0])==[0,2,5,5]
    return cnt
