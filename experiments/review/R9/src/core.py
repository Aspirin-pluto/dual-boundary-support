"""One-shot reference comparisons. Operational functions receive scores and a label callback only."""
from paths6 import doubled,curve,np
from interface import call
from fractions import Fraction as Q
from pathlib import Path
import math,ctypes as C
CAP=24
def library(name,symbol):
    f=getattr(C.CDLL(str(Path(__file__).resolve().with_name(name+'.so'))),symbol)
    dp=np.ctypeslib.ndpointer
    f.argtypes=[C.c_int,C.c_int,dp(np.int16,flags='C_CONTIGUOUS'),dp(np.int16,flags='C_CONTIGUOUS'),dp(np.int8,flags='C_CONTIGUOUS'),C.c_double]
    f.restype=C.c_int;return f
some={'all':library('noloss','exists_strict'),'select':library('choice','possible_selection')}
def bits(v):return int(sum((1<<j) for j,a in enumerate(v) if a))
def rows(m):return np.array([bool((m>>j)&1) for j in range(5)])
def mandatory(B,z):
    return np.array([not call(B,np.repeat(b[None,:],5,axis=0)[None],z,0,2)[0] for b in B],bool)
def qualify(B,A,z):
    # Exact paired no-loss across all completions
    d=A.astype(np.int32)-B
    bound=d[:,:,z==1].sum(-1)+np.minimum(d[:,:,z<0],0).sum(-1)
    return (bound>=0).all(1)
def exact_at(H,M,t):
    t=Q(t)
    return doubled(np.array([[Q(float(x))-t*Q(float(y)) for x,y in zip(h,m)] for h,m in zip(H,M)],dtype=object))
class PathModel:
    def __init__(self,H,M,F):
        assert H.shape==M.shape==F.shape and H.shape[0]==5 and 2<=H.shape[1]<=512
        assert all(np.isfinite(a).all() for a in (H,M,F))
        A,ts,lo,side=curve(H,M)
        B=doubled(F)
        width=[(lo[j+1] if j+1<len(lo) else Q(1))-l for j,l in enumerate(lo)]
        assert sum(width)==1
        ts[0]=Q(0)
        if len(A)>1:ts[-1]=Q(1)
        assert np.array_equal(A[0],doubled(H)) and np.array_equal(A[-1],exact_at(H,M,Q(1)))
        # Exact event locations. Floating summation for priority only.
        energy=((A.astype(np.int64)-B)**2).sum(1)
        w=[float(x) for x in width]
        self.weight=[math.fsum(wj*int(v) for wj,v in zip(w,col)) for col in energy.T]
        self.order=sorted(range(len(self.weight)),key=lambda i:(-self.weight[i],i))
        self.seq=list(dict.fromkeys([len(A)-1,0]+sorted(range(len(A)),key=lambda j:(-width[j],-ts[j]))))
        self.A=A;self.B=B;self.ts=ts
    def best(self,z,mode,ends_only=False):
        B,A=self.B,self.A
        # For any proposed t, only the mandatory rows need to change.
        d=np.ones(5,bool) if mode=='all' else mandatory(B,z)
        assert d.any()
        selected=A.copy()
        selected[:,~d,:]=B[~d,:]
        good=qualify(B,selected,z)
        ids=[i for i in self.seq if good[i] and (not ends_only or i in {0,len(A)-1})]
        if not ids:return None
        # The first certified state in the declared ordering. A block search can skip
        # regions without a possible universal verdict, then refine before its hit.
        hit=-1
        while ids:
            ok,log=call(B,selected[ids],z,0,2)
            if not ok:break
            hit=ids[log['hit']]
            ids=ids[:log['hit']]
        return (str(self.ts[hit]),bits(d)) if hit>=0 else None
    def decision(self,z,mode):
        assert mode in some and z.dtype==np.int8 and set(z.tolist())<={-1,0,1}
        if not (np.any(z!=0) and np.any(z!=1)):raise ValueError('No compatible two-class labeling.')
        sol=self.best(z,mode)
        if sol:return 'GO',*sol
        yes=some[mode](len(z),len(self.A),self.B,self.A,z,300.)
        if yes<0:raise TimeoutError('Unresolved')
        return ('ASK' if yes else 'STOP'),None,0
    def run(self,mode,answer,cap=CAP):
        assert cap<len(self.order)
        z=np.full(len(self.order),-1,'i1');tr=[]
        for k in range(cap+1):
            a,t,mask=self.decision(z,mode)
            if a!='ASK' or k==cap:
                return dict(decision=a if a!='ASK' else 'DEFER',cost=k,t=t,mask=mask,trace=tr)
            i=self.order[k]
            lab=int(answer(i));assert lab in (0,1) and z[i]<0
            tr.append([i,lab]);z[i]=lab
    def narrow(self,record,answer,cap=CAP):
        # Transfer variant. No coefficient change. Stop at one remaining mandatory row.
        snap=dict(record,trace=[a[:] for a in record['trace']])
        if record['decision']!='GO':return snap
        z=np.full(len(self.order),-1,'i1')
        for i,y in snap['trace']:z[i]=y
        assert bits(mandatory(self.B,z))==snap['mask']
        while snap['cost']<cap and snap['mask'].bit_count()>1:
            i=self.order[snap['cost']];v=int(answer(i));assert v in (0,1) and z[i]<0
            z[i]=v;snap['trace'].append([i,v]);snap['cost']+=1
            mask=bits(mandatory(self.B,z));assert mask and not (mask&~snap['mask'])
            snap['mask']=mask
        return snap
    def both(self,answer,cap=CAP):
        d={mode:self.run(mode,answer,cap) for mode in ['all','select']}
        a,b=d['all'],d['select']
        if a['decision']=='GO':assert b['decision']=='GO' and b['cost']<=a['cost']
        if b['decision']=='STOP':assert a['decision']=='STOP' and a['cost']<=b['cost']
        k=min(a['cost'],b['cost']);assert a['trace'][:k]==b['trace'][:k]
        return d
def action_values(h,m,f,y,d):
    y=np.asarray(y,dtype='i')
    p=int(y.sum());n=len(y);assert 0<p<n and set(y.tolist())<={0,1}
    b=doubled(f)@y
    a=b.copy()
    if d['decision']=='GO':
        a=np.where(rows(d['mask']),exact_at(h,m,d['t'])@y,b)
    z=Q(50,p*(n-p))
    base=[z*(int(v)-p*(p-1)) for v in b]
    delta=[z*int(v) for v in a-b]
    W=z*int(a.min()-b.min());R=min(delta)
    state='KEEP' if d['decision']!='GO' else 'HARM' if R<0 else 'SHORT' if W<1 else 'PASS'
    return dict(positives=p,F=list(map(float,base)),delta=list(map(float,delta)),W=float(W),R=float(R),
                exact_W=str(W),exact_R=str(R),status=state)
def ceiling(model,y):
    A,B=model.A,model.B;y=np.asarray(y,dtype='i')
    old=B@y;new=A@y;p=int(y.sum());n=len(y)
    scale=Q(50,p*(n-p))
    allrows=new.min(1)-old.min()
    chosen=np.maximum(new,old).min(1)-old.min()
    safe=(new>=old).all(1)
    def maximum(g,ok):
        return None if not ok.any() else str(int(g[ok].max())*scale)
    endpoint=np.zeros(len(new),bool);endpoint[0]=endpoint[-1]=True
    out=dict(states=len(new),all=maximum(allrows,safe),select=str(int(chosen.max())*scale),
             endpoint_all=maximum(allrows,safe&endpoint),endpoint_select=maximum(chosen,endpoint))
    return out
