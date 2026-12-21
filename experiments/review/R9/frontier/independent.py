"""Post-seal independent audit for 24-answer maximin decisions.

Only the three score matrices, ordered query IDs and their observed answers
are inputs to the calculation. No held-out label or production model is read.
All 32 masks are tested at every distinct rational parameter state. The
finite minimum over the 256 binary suffixes and the five references commutes,
so computing the two choices per row first is exact.
"""
import importlib.util
import math
from fractions import Fraction as Q
from pathlib import Path

_path=Path(__file__).resolve().parents[1]/'check'/'verify9.py'
_spec=importlib.util.spec_from_file_location('_independent_r9_events',_path)
_check=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_check)
np=_check.np
BITS=((np.arange(32)[:,None]>>np.arange(5))&1).astype(bool)
BITS.flags.writeable=False
SUFFIX=((np.arange(256)[:,None]>>np.arange(8))&1).astype(np.int64)
SUFFIX.flags.writeable=False


def _schedule(z):
    """Sort dyadic scores directly, merging only equal adjacent rank states."""
    H,M,F=z
    assert all(x.shape==(5,32) and x.dtype.kind=='f' and x.itemsize<=8 for x in z)
    runs=_check.lines(H,M)
    raw,points,_=_check.family(runs)
    base=_check.ranks(_check.lines(F,np.zeros_like(F)),Q(0))
    # Odd representatives are open intervals. Even indices are singletons.
    # A singleton endpoint with no event has the same rank as its neighbor.
    keep=np.r_[True,(raw[1:]!=raw[:-1]).any((1,2))]
    A=raw[keep]
    ts=[]
    widths=[]
    for j,(t,split) in enumerate(zip(points,keep)):
        width=points[j+1]-points[j-1] if j%2 else Q(0)
        if split:
            ts.append(t)
            widths.append(width)
        else:
            widths[-1]+=width
    assert sum(widths)==1 and ts[0]==0
    if len(ts)>1:ts[-1]=Q(1)
    order=sorted(range(len(ts)),key=lambda j:(widths[j],ts[j]),reverse=True)
    priority=list(dict.fromkeys([len(ts)-1,0]+order))
    # Rebuild the frozen ordering of query IDs. Floating point is confined
    # to this existing tie convention. All lower bounds use integers.
    width_float=list(map(float,widths))
    changes=np.square(A-base).sum(1)
    weights=[math.fsum(d*int(a) for d,a in zip(width_float,col)) for col in changes.T]
    indices=sorted(range(32),key=lambda i:(-weights[i],i))[:24]
    return A,base,ts,priority,indices


def _answers(idx,y24,expected):
    ix=np.asarray(idx)
    observed=np.asarray(y24)
    assert ix.shape==observed.shape==(24,) and ix.dtype.kind in 'iu'
    assert len(set(ix.tolist()))==24 and np.all((ix>=0)&(ix<32))
    if expected is not None:
        assert ix.tolist()==expected,'query prefix differs from the score-only schedule'
    assert np.isin(observed,[0,1]).all()
    free=np.ones(32,dtype=bool)
    free[ix]=False
    p=SUFFIX.sum(1)+int(observed.sum())
    valid=(p>0)&(p<32)
    pairs=p[valid]*(32-p[valid])
    scale=math.lcm(*map(int,np.unique(pairs)))
    # Doubled wins vary by at most twice the number of positive-negative
    # pairs. This also bounds all intermediate scaled integer products.
    assert 100*scale<2**63
    return ix,observed.astype(np.int64),np.flatnonzero(free),SUFFIX[valid],scale,(scale//pairs)*50


class Audit:
    def __init__(self,z,idx,y24,check_order=True):
        A,B,self.ts,self.priority,order=_schedule(z)
        ix,y,free,X,self.den,factor=_answers(idx,y24,order if check_order else None)
        self.count=len(X)
        self.loc={t:j for j,t in enumerate(self.ts)}
        def values(rows):
            return (rows[...,ix]@y)[...,None]+rows[...,free]@X.T
        base=values(B)
        floor=base.min(0)
        keep=((base-floor)*factor).min(-1)
        W=np.empty((len(A),5),dtype=np.int64)
        R=np.empty_like(W)
        for j in range(0,len(A),128):
            q=slice(j,j+128)
            updated=values(A[q])
            W[q]=((updated-floor)*factor).min(-1)
            R[q]=((updated-base)*factor).min(-1)
        self.W=np.where(BITS[None,:,:],W[:,None,:],keep).min(-1)
        self.R=np.where(BITS[None,:,:],R[:,None,:],0).min(-1)
        assert np.all(self.W[:,0]==0) and np.all(self.R[:,0]==0)

    def selected(self,action):
        """Evaluate an already fixed action under the same 24 observations."""
        t=action['t']
        m=int(action['mask'])
        if t is None:
            assert m==0
            return dict(t=None,mask=0,guarantee='0',R='0')
        j=self.loc[Q(t)]
        assert 0<m<32
        return dict(t=str(self.ts[j]),mask=m,guarantee=str(Q(int(self.W[j,m]),self.den)),
                    R=str(Q(int(self.R[j,m]),self.den)))

    def winner(self,mode):
        assert mode in ('all','select')
        allowed=self.R>=0
        if mode=='all':allowed[:,:31]=False
        eligible=allowed&(self.W>=self.den)
        if not eligible.any():
            return self.selected(dict(t=None,mask=0))
        optimum=self.W[eligible].max()
        attain=eligible&(self.W==optimum)
        j=next(i for i in self.priority if attain[i].any())
        masks=list(map(int,np.flatnonzero(attain[j])))
        m=min(masks,key=lambda u:(u.bit_count(),u))
        # A row whose baseline misses the guaranteed floor is mandatory.
        # Every other row can safely remain unchanged, hence a unique least mask.
        assert all((mask&m)==m for mask in masks)
        return self.selected(dict(t=str(self.ts[j]),mask=m))

    def check(self,rec):
        out=dict(completions=self.count,states=len(self.ts))
        for mode in ('all','select'):
            actual=rec[mode]
            expected=self.winner(mode)
            assert type(actual['mask'])==int
            assert actual['mask']==expected['mask'],(mode,'mask mismatch',actual,expected)
            assert Q(actual['guarantee'])==Q(expected['guarantee']),(mode,'W mismatch',actual,expected)
            if expected['t'] is None:
                assert actual['t'] is None
            else:
                assert isinstance(actual['t'],str) and Q(actual['t'])==Q(expected['t']),(
                    mode,'state or tie-break mismatch',actual,expected)
            out[mode]=expected
        assert Q(out['select']['guarantee'])>=Q(out['all']['guarantee'])
        return out


def verify(z,idx,y24,rec):
    """Assert the winning parameter, minimum mask and exact W in each mode."""
    return Audit(z,idx,y24).check(rec)


def measure(z,idx,y24,actions):
    """Re-evaluate first-approved actions at 24 answers without reselection."""
    audit=Audit(z,idx,y24)
    return {name:audit.selected(actions[name]) for name in ('all','select')}


def verify_at(z,idx,y24,rec):
    """Check both optima at 24 distinct supplied IDs without prescribing order."""
    return Audit(z,idx,y24,check_order=False).check(rec)
