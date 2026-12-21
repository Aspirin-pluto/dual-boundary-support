"""Exact parameter cells; H,M are treated as the stored binary scores."""
from pathlib import Path
from fractions import Fraction as F
import numpy as np
P=Path(__file__).resolve().parents[1]
def doubled(a):
    r=np.asarray(a)
    return np.array([[sum(1+(x>y)-int(x<y) for y in row)-1 for x in row] for row in r.tolist()],np.int16)
def curve(H,M):
    assert H.shape==M.shape and H.shape[0]==5 and np.isfinite(H+M).all()
    exps=[float(x).as_integer_ratio()[1] for x in np.r_[H,M].ravel()]
    l=max(exps)
    B,C=[[[int(float(x)*l) for x in row] for row in v] for v in (H,M)]
    e={}
    n=H.shape[1]
    for r,(b,c) in enumerate(zip(B,C)):
        for i in range(n):
            for j in range(i):
                d=c[i]-c[j];v=b[i]-b[j]
                if d==0:continue
                if d<0:d,v=-d,-v; pair=(r,i,j)
                else:pair=(r,j,i)
                if 0<=v<=d:e.setdefault(F(v,d),[]).append(pair)
    ranks=doubled(np.array(B,dtype=object))
    out=[ranks.copy()];starts=[F(0)];side=[0]
    for t,events in sorted(e.items()):
        for k in (0,1):
            if (not k and t==0) or (k and t==1):continue
            for r,i,j in events:
                ranks[r,i]+=1;ranks[r,j]-=1
            out.append(ranks.copy());starts.append(t);side.append(k)
    end=doubled(np.array(B,dtype=object)-np.array(C,dtype=object))
    assert np.array_equal(ranks,end)
    pts=[]
    for z,(t,k) in enumerate(zip(starts,side)):
        if k:pts.append((t+(starts[z+1] if z+1<len(starts) else F(1)))/2)
        elif t==0 and F(0) not in e:pts.append((starts[1] if len(starts)>1 else F(1))/2)
        else:pts.append(t)
    A=np.asarray(out)
    assert np.all(A.sum(axis=-1)==n*(n-1))
    # Choose a representative of a whole open interval when possible.
    return A,pts,starts,side
def ray(c):
    import sys
    sys.path.insert(0,str(P/'curve'))
    import replay
    d=replay.load(P/'curve'/f'{c}.npz')
    tr=list(replay.states(d))
    starts=[p[0] for p in tr];side=[p[1] for p in tr]
    pts=[(t+(starts[k+1] if k+1<len(starts) else t+2))/2 if s else t for k,(t,s,a) in enumerate(tr)]
    return np.array([v[2] for v in tr]),pts,starts,side
def count_hits(A,y):
    return (A@y.astype(np.int32)).min(axis=1)
def actual_grid(H,M,y):
    # integer-fraction comparison for the 11 decimal grid values
    l=max(float(x).as_integer_ratio()[1] for x in np.r_[H,M].ravel())
    a,b=[np.array([[int(float(x)*l) for x in row] for row in v],dtype=object) for v in (H,M)]
    return [int((doubled(10*a-i*b)@y.astype(np.int32)).min()) for i in range(11)]
