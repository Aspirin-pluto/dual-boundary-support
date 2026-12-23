"""Lift the frozen Move policy to an unresolved set of at most six answers."""
from functools import lru_cache
from itertools import product
from collections import Counter

CONT = ('ASK',None,0)
KEEP = ('KEEP',None,0)
RULES = {'Pair':2,'Reverse':6,'Tree':6, 'Greedy':6}

@lru_cache(maxsize=4096)
def split(table):
    """Fixed-depth subproblem. Return sum of costs, max cost, reversed bit index."""
    if all(x == table[0] for x in table):
        return 0,0,None
    w = len(table).bit_length()-1
    assert len(table) == 1<<w
    choices = []
    for j in range(w):
        left=tuple(v for i,v in enumerate(table) if not (i>>j)&1)
        right=tuple(v for i,v in enumerate(table) if (i>>j)&1)
        if left == right:
            continue
        L,R = split(left), split(right)
        choices.append((len(table)+L[0]+R[0],1+max(L[1],R[1]),j))
    return min(choices)

def gini(table):
    # Both children have the same size; max sum of squared counts = min impurity.
    choices=[]
    for j in range(len(table).bit_length()-1):
        c=Counter(((i>>j)&1,v) for i,v in enumerate(table))
        choices.append((-sum(t*t for t in c.values()),j))
    return 0,0,min(choices)[1]

def classify(order,decide,ask,rule):
    """Ask by index via ask(i). decide(bits) returns CONT, KEEP or ('GO', t, mask).

    The caller supplies the same deterministic prefix policy for every rule.
    The result records the virtual stopping depth and the paid inquiry trace.
    """
    values=[]
    paid=[]
    mixed=0
    peak=1
    while True:
        gap=[i for i,v in enumerate(values) if v is None]
        assert len(gap)<=RULES[rule] and len(values)<=24
        labels=[]
        for bits in product((0,1),repeat=len(gap)):
            seq=values.copy()
            for i,b in zip(gap,bits):
                seq[i]=b
            labels.append(decide(tuple(seq)))
        peak=max(peak,len(labels))
        if all(y==labels[0] for y in labels):
            dec,t,mask=labels[0]
            if dec!='ASK':
                return dict(decision=dec,t=t,mask=mask,cost=len(paid),depth=len(values),
                            trace=paid,mixed=mixed,peak=peak,
                            skipped=[int(order[i]) for i in gap])
            if len(gap)<RULES[rule]:
                values.append(None)
                continue
            at=gap[0]
        else:
            mixed+=1
            if rule in ('Tree', 'Greedy'):
                choose = split if rule == 'Tree' else gini
                at=gap[-1-choose(tuple(labels))[2]]
            else:
                at=gap[-1]
        i=int(order[at])
        b=ask(i)
        assert values[at] is None and b in (0,1)
        values[at]=b
        paid.append([i,b])
