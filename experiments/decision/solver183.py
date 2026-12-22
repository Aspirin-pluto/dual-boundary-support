"""Exact robust interleaving by prefix states and a single review boundary."""
from fractions import Fraction as Q
from itertools import product, accumulate, groupby
from heapq import heappush, heappop
from math import prod
from random import Random


def blocks(ids, values):
    return [tuple(g) for _, g in groupby(sorted(ids, key=values.__getitem__), key=values.__getitem__)]


def ranks(values):
    ans = [0]*len(values)
    pos = 0
    for group in blocks(range(len(values)), values):
        for i in group:
            ans[i] = 2*pos + len(group)-1
        pos += len(group)
    return ans


def select(z, k):
    w = [0]*len(z)
    for g in reversed(blocks(range(len(z)), z)):
        if k <= 0:
            break
        a = 1 if k >= len(g) else Q(k,len(g))
        for i in g:
            w[i] = a
        k -= len(g)
    return w


def lower(v, known):
    return sum(known[i]*x if i in known else min(x,0) for i,x in enumerate(v))


def measure(row, z, known):
    bb = row['BB']
    k = (len(z)+9)//10
    gain = lower([r-b for r,b in zip(z,bb)], known)
    hit = lower([r-b for r,b in zip(select(z,k),select(bb,k))], known)
    cost = sum(abs(r-g) for r,g in zip(z,row['target']))
    return gain,hit,cost


def priority(obj):
    gain,hit,cost = obj
    return min(gain,0),hit,-cost,gain


def assert_order(chains,z):
    assert z == ranks(z)
    assert sum(len(c) for c in chains) == len(set(z))
    for c in chains:
        assert blocks(sum(c,()),z) == c


def make_chains(row):
    active = row['active']
    keep = [i for i in range(len(row['BB'])) if i//32 not in active]
    return [blocks(keep,row['BB'])]+[blocks(range(32*j,32*j+32),row['Raw']) for j in active]


def render(chains,path):
    n = sum(len(g) for c in chains for g in c)
    out = [None]*n
    counts = [0]*len(chains)
    pos = 0
    for j in path:
        g = chains[j][counts[j]]
        for i in g:
            out[i] = 2*pos + len(g)-1
        counts[j] += 1
        pos += len(g)
    assert pos == n
    return out


def solve(chains,row,known):
    bb,goal = row['BB'],row['target']
    n = len(bb)
    k = (n+9)//10
    cut = n-k
    original = select(bb,k)
    prefix = [list(accumulate(map(len,c),initial=0)) for c in chains]
    dims = list(map(len,prefix))
    stride = [prod(dims[j+1:]) for j in range(len(dims))]
    size = prod(dims)
    edges = [[] for _ in range(size)]
    neg,inf = -(10*n*n+1),10*n*n+1
    left = [neg]*size
    left[0] = 0
    # Enumerate the unique crossing edge [pos, end) containing zero-based index n-k.
    for src,state in enumerate(product(*(range(d) for d in dims))):
        pos = sum(t[p] for t,p in zip(prefix,state))
        for j,num in enumerate(state):
            if num == len(chains[j]):
                continue
            dst = src+stride[j]
            group = chains[j][num]
            end = pos+len(group)
            mid = pos+end-1
            pair = cost = 0
            for i in group:
                d = mid-bb[i]
                pair += known[i]*d if i in known else min(d,0)
                cost += abs(mid-goal[i])
            left[dst] = max(left[dst],left[src]+pair)
            hit = None
            if pos <= cut < end:
                weight = Q(end-cut,len(group))
                weights = [1]*n
                for chain,t in zip(chains,state):
                    for g in chain[:t]:
                        for i in g:
                            weights[i] = 0
                for i in group:
                    weights[i] = weight
                hit = lower([a-b for a,b in zip(weights,original)],known)
            edges[src].append((dst,j,pair,cost,hit))
    right = [neg]*size
    right[-1] = 0
    floor = min(0,left[-1])
    best_hit = -n-1
    cut_count = 0
    for src in range(size-2,-1,-1):
        for dst,j,pair,cost,hit in edges[src]:
            right[src] = max(right[src],pair+right[dst])
            if hit is not None and left[src]+pair+right[dst] >= floor:
                best_hit = max(hit,best_hit)
                cut_count += 1
    assert cut_count and right[0] == left[-1]
    # Independent optimistic bounds on gain and cost among surviving suffixes.
    cap = [neg]*size
    dist = [inf]*size
    cap[-1] = dist[-1] = 0
    for src in range(size-2,-1,-1):
        for dst,j,pair,cost,hit in edges[src]:
            if cap[dst] == neg or (hit is not None and hit != best_hit):
                continue
            cap[src] = max(cap[src],pair+cap[dst])
            dist[src] = min(dist[src],cost+dist[dst])
    assert cap[0] >= floor
    # Best-first search. Consistent lower cost bound and upper gain bound imply
    # first terminal is globally cheapest and has greatest gain among cost ties.
    todo = [(dist[0],-cap[0],0,0,0,b'')]
    front = {}
    while todo:
        _,_,src,spent,gain,path = heappop(todo)
        # At this node prefixes are popped in non-decreasing spent, then decreasing gain.
        if gain <= front.get(src,neg):
            continue
        front[src] = gain
        if src == size-1:
            z = render(chains,path)
            assert_order(chains,z)
            assert measure(row,z,known) == (gain,best_hit,spent)
            return z,dict(pair_cap2=left[-1],hit_cap=str(best_hit),states=size,
                          feasible_cuts=cut_count,visited=len(front))
        for dst,j,pair,cost,hit in edges[src]:
            if cap[dst] == neg or (hit is not None and hit != best_hit):
                continue
            new = gain+pair
            if new+cap[dst] < floor or new <= front.get(dst,neg):
                continue
            total = spent+cost
            heappush(todo,(total+dist[dst],-new-cap[dst],dst,total,new,path+bytes([j])))
    raise AssertionError('No feasible path')


def test():
    rng = Random(183)
    tests = impossible = ties = 0
    for n in range(3,9):
        for _ in range(24):
            bb = ranks([rng.randrange(n) for i in range(n)])
            raw = [rng.randrange(3) for i in range(n)]
            chains = [blocks(range(j,n,3),raw) for j in range(3)]
            row = dict(BB=bb,target=[rng.randrange(2*n) for i in range(n)])
            known = {i:rng.randrange(2) for i in range(n) if rng.randrange(2)}
            def all_paths(path):
                moves = [j for j,c in enumerate(chains) if path.count(j)<len(c)]
                if not moves:
                    yield render(chains,path)
                for j in moves:
                    yield from all_paths(path+[j])
            vals = [measure(row,z,known) for z in all_paths([])]
            z,stats = solve(chains,row,known)
            assert measure(row,z,known) == max(vals,key=priority)
            assert stats['pair_cap2'] == max(v[0] for v in vals)
            impossible += stats['pair_cap2'] < 0
            ties += len(set(z)) < n
            tests += 1
    return dict(tests=tests,impossible=impossible,ties=ties)
