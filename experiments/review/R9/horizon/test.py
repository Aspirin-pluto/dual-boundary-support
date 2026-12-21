"""Independent proof check of the minimum prefix where release is unreachable.

From R9 run nice -n 12 env OPENBLAS_NUM_THREADS=1 python -B horizon/test.py
Use --extension only after that panel and its horizon analysis are complete.
Output is a JSON object. A failed check or timeout aborts the run and is
never interpreted as evidence of impossibility.

An affirmative witness at k-1 supplies the remaining scheduled labels only.
Every fixed mask is then evaluated against every legal outside completion.
At k a separate compiled search partitions all possible scheduled suffixes.
For each candidate state, each possible initial minimum r and each outside
assignment it bounds the score increments by maximizing each contrast
separately over unassigned scheduled positions. A node is excluded only for
a necessary condition. At depth zero the same tests are exact. For SELECT
the fixed set of universally safe updates dominates all other admissible
fixed sets, so the existential row choices can be made simultaneously.
"""
import os
import sys
sys.dont_write_bytecode=True
if not __debug__:raise RuntimeError('Assertions are required')
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS',
            'NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[var]='1'
if hasattr(os,'nice'):
    priority=os.nice(0)
    if priority<12:os.nice(12-priority)
from pathlib import Path
from fractions import Fraction as Q
from hashlib import sha256
from itertools import product
from time import process_time
import argparse
import ctypes as ct
import json
import subprocess
import tempfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'frontier'))
from independent import _check,_schedule,Audit,np


class Search:
    def __init__(self,tmp,seconds):
        source=HERE/'verify_horizon.cpp'
        library=Path(tmp)/'audit.so'
        subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared',str(source),
                        '-o',str(library)],check=True)
        self.lib=ct.CDLL(str(library))
        fn=self.lib.audit_horizon
        array=lambda dt:np.ctypeslib.ndpointer(dtype=dt,flags='C_CONTIGUOUS')
        fn.argtypes=[ct.c_int]*5+[array(np.int16),array(np.int16),
                                  array(np.int8),array(np.uint64),ct.c_double]
        fn.restype=ct.c_int
        self.seconds=seconds

    def run(self,A,B,cap,prefix,mode):
        nr,n=B.shape
        assert nr==5 and A.shape[1:]==B.shape and len(A)>0
        assert 0<=len(prefix)<=cap<n<=32 and n-cap<=8
        assert set(prefix)<={0,1} and mode in ('all','select')
        a=np.ascontiguousarray(A,dtype=np.int16)
        b=np.ascontiguousarray(B,dtype=np.int16)
        observed=np.ascontiguousarray(prefix,dtype=np.int8)
        stats=np.zeros(5,dtype=np.uint64)
        hit=self.lib.audit_horizon(n,cap,len(prefix),int(mode=='select'),len(a),
                                   a,b,observed,stats,self.seconds)
        if hit==-2:raise TimeoutError('No conclusion, verifier CPU budget exceeded')
        assert -1<=hit<len(A)
        nodes,leaves,excluded,checks,mask=map(int,stats)
        if hit==-1:assert excluded==len(A)*(1<<(cap-len(prefix)))
        stats=dict(nodes=nodes,leaf_visits=leaves,excluded_state_suffix_pairs=excluded,
                   outside_checks=checks)
        if hit<0:return None,stats
        answer=[int(mask>>i&1) for i in range(cap)]
        assert answer[:len(prefix)]==list(prefix)
        return (hit,answer),stats


def tiny(search,N):
    """Compare each mode to literal state, mask and binary-label enumeration."""
    rng=np.random.default_rng(121927)
    counts=dict(all=0,select=0)
    for trial in range(N):
        n=int(rng.integers(3,10))
        cap=int(rng.integers(max(1,n-5),n))
        k=int(rng.integers(0,cap+1))
        prefix=rng.integers(0,2,size=k).tolist()
        H,M,F=rng.integers(-3,5,size=(3,5,n))*0.25
        if trial%3==0:F=H-rng.integers(0,2,(5,1))*M
        if trial%11==0:M[:]=0
        if trial%13==0:F[:]=H
        batch=_check.Batch(H,M,F)
        A,B=batch.A,batch.B
        X=np.array([prefix+list(s) for s in product((0,1),repeat=n-k)],dtype=int)
        p=X.sum(1)
        u=B@X.T
        a=A@X.T
        legal=(p>0)&(p<n)
        suffixes=1<<(cap-k)
        solutions=np.zeros((len(A),suffixes),dtype=bool)
        for mask in range(32):
            c=np.where(_check.unpack(mask,5)[None,:,None],a,u)
            passes=(c>=u).all(1)&(50*(c.min(1)-u.min(0))>=p*(n-p))
            fixed=(passes|~legal).reshape(len(A),suffixes,-1).all(2)
            solutions|=fixed
        for mode,sat in [('all',fixed),('select',solutions)]:
            found,_=search.run(A,B,cap,prefix,mode)
            assert bool(found)==bool(sat.any()),('synthetic mismatch',trial,mode)
            if found:
                j,w=found
                v=sum(x<<(cap-1-i) for i,x in enumerate(w) if i>=k)
                assert sat[j,v]
                counts[mode]+=1
    return dict(problems=N,reachable=counts,verified=True)


def inputs(c,lot,extra):
    if extra:
        j=int(lot[1:])-1
        shard=j//2
        side=j%2
        base=ROOT/'extension'
        folder=base/f'pair{shard}'
        name=f'{c}_{shard}'
        original=json.loads((base/f'results/{name}.json').read_bytes())
        assert original['product']==c and original['shard']==shard
        decisions=original['records'][side]
    else:
        side='AB'.index(lot)
        base=folder=ROOT
        name=c
        original=json.loads((ROOT/f'results/actions/{c}.json').read_bytes())
        assert original['product']==c
        decisions=original[lot]
    score_dir=folder/'full/scores'
    subprocess.run(['sha256sum','--quiet','-c',c+'.sha256'],cwd=score_dir,check=True)
    ix=slice(32*side,32*(side+1))
    with np.load(score_dir/f'{c}.npz',allow_pickle=False) as f:
        z=tuple(f[key][:,ix].copy() for key in ('H','M','F'))
    labels=base/f'labels/{name}.npy'
    if labels.is_file():
        y=np.load(labels,mmap_mode='r',allow_pickle=False)[ix]
    else:
        data=json.loads((folder/f'acquire/data/{c}/manifest.json').read_bytes())
        y=np.array([int(row['bad']) for row in data['test'][ix]],dtype=int)
    assert y.shape==(32,)
    return z,y,decisions


def verify(search,z,y,original,record,prepared):
    A,B,ts,idx=prepared
    mode=record['mode']
    d=original[mode]
    k=record['cost']
    old=record['original_cost']
    verdict=record['decision']
    assert type(k)==type(old)==int and 0<=k<=old<=24
    assert old==d['cost'] and verdict==d['decision']
    assert d['trace']==[[j,int(y[j])] for j in idx[:old]]
    assert record.get('late_cost',min(old,max(20,k)))==min(old,max(20,k))
    base=dict(product=record['product'],lot=record['lot'],mode=mode,cost=k,
              original_cost=old,decision=verdict,verified=True)
    if verdict=='GO':
        assert k==old and record.get('witness') is None
        assert record.get('terminal','GO')=='GO'
        assert record.get('mask',d['mask'])==d['mask']
        assert Q(record.get('t',d['t']))==Q(d['t'])
        batch=_check.Batch(*z)
        _=batch.validate(d,mode=='select')
        return dict(base,t=d['t'],mask=d['mask'])
    assert verdict in ('STOP','DEFER')
    assert record.get('terminal','KEEP')=='KEEP'
    assert record.get('mask',0)==0 and record.get('t') is None
    observed=[int(y[i]) for i in idx[:k]]
    # No later scheduled answer enters the negative feasibility check.
    start=process_time()
    result,stats=search.run(A,B,24,observed,mode)
    elapsed=process_time()-start
    if result is not None:
        j,w=result
        possible=Audit(z,idx,w).winner(mode)
        raise AssertionError(('reachable at reported halt',base,str(ts[j]),w,possible))
    before=None
    w=record['witness']
    if k:
        assert type(w)==list and len(w)==24 and set(w)<={0,1}
        assert w[:k-1]==observed[:-1] and w[k-1]!=observed[-1]
        # Independent literal 32-mask, 256-completion proof of attainability.
        prior=Audit(z,idx,w)
        before=prior.winner(mode)
        assert Q(before['guarantee'])>=1 and Q(before['R'])>=0 and before['mask']
        if mode=='all':assert before['mask']==31
        # Cross-check the compiled solver at a known reachable leaf as well.
        found,_=search.run(A,B,24,w,mode)
        assert found is not None
    else:
        assert w is None
    return dict(base,states=len(A),predecessor=before,search_cpu_s=round(elapsed,6),**stats)


def panel(search,extra):
    subset='extension' if extra else 'main'
    lock='EXTENSION.sha256' if extra else 'ACTIONS.sha256'
    subprocess.run(['sha256sum','--quiet','-c',lock],cwd=ROOT,check=True)
    path=HERE/f'{subset}.json'
    blob=path.read_bytes()
    records=json.loads(blob)
    required=([(c,'T'+str(i)) for c,n in [('transistor1',10),('vcpill',2)] for i in range(1,n+1)]
              if extra else list(product(_check.PANEL,('A','B'))))
    rows={(r['product'],r['lot'],r['mode']):r for r in records}
    assert len(rows)==len(records) and set(rows)=={(c,l,m) for c,l in required for m in ('all','select')}
    verified=[]
    for c,l in required:
        z,y,original=inputs(c,l,extra)
        A,B,ts,_,idx=_schedule(z)
        order=idx+sorted(set(range(32))-set(idx))
        prepared=(np.ascontiguousarray(A[:,:,order]),np.ascontiguousarray(B[:,order]),ts,idx)
        for m in ('all','select'):
            verified.append(verify(search,z,y,original,rows[c,l,m],prepared))
    assert path.read_bytes()==blob
    subprocess.run(['sha256sum','--quiet','-c',lock],cwd=ROOT,check=True)
    return dict(subset=subset,sha256=sha256(blob).hexdigest(),records=verified)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    group=ap.add_mutually_exclusive_group()
    group.add_argument('--extension',action='store_true',help='only after continuation release')
    group.add_argument('--synthetic-only',action='store_true')
    ap.add_argument('--n',type=int,default=300,help='number of synthetic controls')
    ap.add_argument('--seconds',type=float,default=180,help='per-row negative feasibility CPU budget')
    args=ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        search=Search(tmp,args.seconds)
        out=dict(synthetic=tiny(search,args.n))
        if not args.synthetic_only:
            out.update(panel(search,args.extension))
        print(json.dumps(dict(out,verified=True),indent=1))


if __name__=='__main__':main()
