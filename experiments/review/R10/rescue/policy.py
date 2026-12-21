"""A label oracle is the only interface to answers. Never certify a hypothetical prefix."""
from pathlib import Path
import sys, os, ctypes as ct, numpy as np
HERE=Path(__file__).resolve().parent
P=Path(os.environ.get('R9_DIR',HERE.parents[1]/'R9')).resolve()
sys.path[:0]=[str(P/'horizon'),str(P/'src')]
from run import audit,PathModel
from core import some,bits
def bind(path):
    f=ct.CDLL(str(path)).conditioned
    f.argtypes=[ct.c_int,np.ctypeslib.ndpointer('i2',flags='C_CONTIGUOUS'),
           np.ctypeslib.ndpointer('i2',flags='C_CONTIGUOUS'),ct.c_uint32,ct.c_uint32,
           np.ctypeslib.ndpointer('i8',flags='C_CONTIGUOUS')]
    f.restype=ct.c_int
    return f
def conjectures(b,z):
    known=z>=0
    err={}
    for v in [b.sum(0),*b]:
        for a in [*sorted(set(v)),v.max()+1]:
            x=(v>=a).astype(np.int8)
            loss=int(np.count_nonzero(x[known]!=z[known]))
            x[known]=z[known]
            if x.min()==x.max():continue
            code=bits(x)
            if code not in err:err[code]=loss
            err[code]=min(loss,err[code])
    return err
def propose(m,z,engine):
    prefix=bits(z>=0)
    err=conjectures(m.B,z)
    choices=[]
    for pos,(code,loss) in enumerate(err.items()):
        out=np.zeros(12,'i8')
        ok=engine(len(m.A),m.B,m.A,code,prefix,out)
        if ok<0:raise ArithmeticError('No conclusion returned.')
        if not ok:continue
        lo,hi,idx,mask,known=map(int,out[:5])
        if lo!=hi:raise RuntimeError('minimum certificate unresolved')
        if lo>24:continue
        assert known&prefix==prefix and hi==known.bit_count() and hi>prefix.bit_count()
        choices.append((hi,loss,pos,code,known))
    if not choices:return None
    size,loss,pos,code,known=min(choices)
    add=[i for i in m.order if (known&~prefix)>>i&1]
    test=z.copy()
    for i in add:test[i]=(code>>i)&1
    assert m.best(test,'select') is not None
    return dict(add=add,bits=[(code>>i)&1 for i in add],size=size,loss=loss,hypotheses=len(err),options=len(choices))
def decide(m,read,engine):
    z=np.full(32,-1,'i1');seen=[];plans=[]
    def ask(i):
        i=int(i)
        assert len(seen)<24 and z[i]==-1
        b=int(read(i))
        assert b in (0,1)
        z[i]=b;seen.append([i,b])
        return b
    start=audit(m,'select',ask)
    def ret(why,sol=None):
        return dict(original=start,trace=seen,plans=plans,decision='GO' if sol else 'KEEP',cost=len(seen),
                    t=sol[0] if sol else None,mask=sol[1] if sol else 0,reason=why)
    if start['terminal']=='GO':return ret('unchanged',(start['t'],start['mask']))
    while len(seen)<24:
        pos=some['select'](32,len(m.A),m.B,m.A,z,300.)
        if pos<0:raise TimeoutError()
        if not pos:return ret('impossible')
        plan=propose(m,z,engine)
        if not plan:return ret('no_proposal')
        plans.append(dict(k=len(seen),**plan))
        for i,guess in zip(plan['add'],plan['bits']):
            real=ask(i)
            answer=m.best(z,'select')
            if answer:return ret('recovered',answer)
            if real!=guess:break
        else:raise AssertionError('Matching the full proposal must certify.')
    return ret('cap')
