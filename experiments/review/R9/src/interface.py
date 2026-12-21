import ctypes as C,time
from pathlib import Path
import numpy as np
lib=C.CDLL(str(Path(__file__).with_name('oracle.so')))
dp=np.ctypeslib.ndpointer
lib.test.argtypes=[C.c_int,C.c_int,dp(np.int16,flags='C_CONTIGUOUS'),dp(np.int16,flags='C_CONTIGUOUS'),dp(np.int8,flags='C_CONTIGUOUS'),C.c_int,C.c_int,C.c_double,dp(np.int64,flags='C_CONTIGUOUS')]
lib.test.restype=C.c_int
def call(B,A,y,p,mode,seconds=300):
    n=len(y)
    assert B.shape==(5,n) and A.shape[1:]==B.shape and len(A)>0
    assert (np.abs(B)<2*n).all() and 0<=p<n
    log=np.zeros(4,dtype='int64')
    start=time.process_time()
    code=lib.test(n,len(A),np.ascontiguousarray(B,dtype=np.int16),np.ascontiguousarray(A,dtype=np.int16),np.ascontiguousarray(y,dtype=np.int8),p,mode,seconds,log)
    if code<0:raise TimeoutError('unresolved search')
    return bool(code),dict(nodes=int(log[0]),regions=int(log[1]),calls=int(log[2]),hit=int(log[3]),cpu=time.process_time()-start)
def rank_order(A):
    span=A.max((0,1))-A.min((0,1))
    return np.argsort(-span,kind='stable')
def boundary(A,O,answers,p,mode,limit=300):
    # Retrospective binary search only. The oracle only receives the indicated prefix.
    n=len(O); trace={};st=time.process_time()
    def at(k):
        if k in trace:return trace[k]['settled']
        x=np.full(n,-1,np.int8); x[O[:k]]=answers[O[:k]]
        code,stat=call(A[0],A,x,p,mode,limit-(time.process_time()-st))
        solved=code if mode==2 else not code
        trace[k]=dict(settled=solved,**stat)
        return solved
    lo,hi=-1,n
    try:
        assert at(n)
        while hi-lo>1:
            mid=(hi+lo)//2
            if at(mid):hi=mid
            else:lo=mid
        assert at(hi) and (hi==0 or not at(hi-1))
        return dict(cost=hi,cell=trace[hi]['hit'],cpu=time.process_time()-st,trace=trace)
    except TimeoutError:return dict(cost=None,cell=None,cpu=time.process_time()-st,trace=trace)
def live(A,O,answers,p,method,limit=300):
    # Chronological two-sided execution, no access to the final answer or future labels.
    n=len(O);x=np.full(n,-1,np.int8);trace=[];start=time.process_time()
    try:
        for k in range(n+1):
            possible,q=call(A[0],A,x,p,method,limit-(time.process_time()-start))
            row=dict(k=k,possible=possible,excl=q);trace.append(row)
            if not possible:return dict(outcome='STOP',cost=k,cell=None,cpu=time.process_time()-start,trace=trace)
            ok,g=call(A[0],A,x,p,2,limit-(time.process_time()-start))
            row.update(cert=ok,adopt=g)
            if ok:return dict(outcome='GO',cost=k,cell=g['hit'],cpu=time.process_time()-start,trace=trace)
            assert k<n
            j=int(O[k]);x[j]=answers[j];row.update(query=j,answer=int(x[j]))
    except TimeoutError:return dict(outcome='UNRESOLVED',cost=None,cell=None,cpu=time.process_time()-start,trace=trace)
