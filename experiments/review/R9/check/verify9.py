"""Independent exact verification of uniform and selective matched-row updates.

Only integer comparisons decide a certificate. Observed labels z are -1 when
unknown and 0 or 1 otherwise. Bit i of a nonnegative integer mask chooses
H_i - t M_i for row i. The other rows retain the delivered F_i score.
Code for integer ranks, crossings and binary feasibility derives from the
independent R8 verifier. No production implementation is imported.
"""
from pathlib import Path
from fractions import Fraction as Q
from itertools import combinations
from bisect import bisect_left, bisect_right
from hashlib import sha256
import argparse
import json
import os

for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
              'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
import numpy as np

if not __debug__:
    raise RuntimeError("Run with assertions enabled, without -O.")
ROOT = Path(__file__).resolve().parent.parent
PANEL = ('audiojack', 'button_battery', 'end_cap', 'fire_hood', 'mounts',
         'pcb', 'porcelain_doll', 'switch', 'terminalblock', 'toothbrush',
         'transistor1', 'u_block', 'usb', 'vcpill', 'wooden_beads')


def events(runs):
    points={Q(0):0,Q(1):0}
    constant_ties=0
    for vectors in runs:
        for (a,b),(c,d) in combinations(vectors,2):
            if b==d:
                constant_ties+=int(a==c)
                continue
            t=Q(a-c,b-d)
            if 0<=t<=1:
                points[t]=points.get(t,0)+1
    return sorted(points),dict(crossing_pairs=sum(points.values()),
        crossing_times=sum(x>0 for x in points.values()),
        simultaneous_times=sum(x>1 for x in points.values()),
        persistent_ties=constant_ties, ties_at_endpoints=[points[Q(0)],points[Q(1)]])


from time import process_time
import warnings
from scipy.optimize import linprog, OptimizeWarning


def ranks(runs,t):
    rows=[]
    for row in runs:
        vals=[a*t.denominator-b*t.numerator for a,b in row]
        ordered=sorted(vals)
        rows.append([bisect_left(ordered,x)+bisect_right(ordered,x)-1 for x in vals])
    return np.array(rows,dtype=np.int64)


class Search:
    """Feasibility of Cx>=d, x binary, sum(x)=k. Every search leaf exact."""
    def __init__(self,seconds):
        self.deadline=process_time()+seconds
        self.nodes=self.lp=self.dual=self.splits=self.pruned=0

    def solve(self,C,d,k):
        self.nodes+=1
        if process_time()>self.deadline:
            raise TimeoutError('Independent solver CPU budget exhausted')
        n=C.shape[1]
        assert 0<=k<=n
        if k==0 or k==n:
            v=np.full(n,int(k>0),dtype=np.int64)
            return v if np.all(C@v>=d) else None
        # Subtract a common coordinate per row using the exact quota.
        # Divide by its lattice spacing, rounding the RHS upward.
        d=d-C[:,0]*k
        C=C-C[:,0,None]
        g=np.maximum(np.gcd.reduce(np.abs(C),axis=1),1)
        C=C//g[:,None]
        d=-((-d)//g)
        ordered=np.sort(C,axis=1)
        slack=ordered[:,-k:].sum(axis=1)-d
        if np.any(slack<0):
            self.pruned+=1
            return None
        keep=ordered[:,:k].sum(axis=1)<d
        C,d,slack=C[keep],d[keep],slack[keep]
        if not len(d):
            return (np.arange(n)<k).astype(np.int64)
        idx=np.argsort(C[np.argmin(slack)])[-k:]
        x=np.zeros(n,dtype=np.int64)
        x[idx]=1
        if np.all(C@x>=d):
            return x
        # Maximize the minimum continuous surplus, obtaining candidate
        # assignments and candidate nonnegative combinations of rows.
        self.lp+=1
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',category=OptimizeWarning,message='Unrecognized options.*')
            res=linprog(np.r_[np.zeros(n),-1.0],
                A_ub=np.column_stack((-C,np.ones(len(d)))),b_ub=-d,
                A_eq=np.r_[np.ones(n),0.0][None,:],b_eq=[k],
                bounds=[(0,1)]*n+[(None,None)],method='highs-ds',
                options={'threads':1,'parallel':False})
        if not res.success:
            raise RuntimeError(res.message)
        f=res.x[:n]
        x[:]=0
        x[np.argsort(f)[-k:]]=1
        if np.all(C@x>=d):
            return x
        # Strict integer separation alone can certify infeasibility.
        # Here R<=15, n<=64 and |C|<=252. Python ints used in dual sums.
        z=np.clip(-res.ineqlin.marginals,0.,1.)
        if res.fun>0:
            for shift in (12,26,40):
                w=[int(round(float(q)*(1<<shift))) for q in z]
                val=[sum(a*int(b) for a,b in zip(w,col)) for col in C.T]
                rhs=sum(a*int(b) for a,b in zip(w,d))
                if sum(sorted(val)[-k:])<rhs:
                    self.dual+=1
                    return None
        # A failed rounding or a nonseparating dual weight has no logical
        # force. Resolve it by a complete binary partition of the assignments.
        self.splits+=1
        i=int(np.argmin(abs(f-0.5)))
        first=int(f[i]>=0.5)
        smaller=np.delete(C,i,axis=1)
        for bit in [first,1-first]:
            sub=self.solve(smaller,d-C[:,i]*bit,k-bit)
            if sub is not None:
                x=np.insert(sub,i,bit)
                assert x.sum()==k and np.all(C@x>=d)
                return x
        return None



def lines(H,M):
    """One power of two denominator per row, without numerical subtraction."""
    assert H.ndim==2 and M.shape==H.shape and np.isfinite(H).all() and np.isfinite(M).all()
    result=[]
    for h,m in zip(H.tolist(),M.tolist()):
        pairs=[(float(a).as_integer_ratio(),float(b).as_integer_ratio()) for a,b in zip(h,m)]
        e=max(q for pair in pairs for v,q in pair)
        result.append([(a*(e//ad),b*(e//bd)) for (a,ad),(b,bd) in pairs])
    return result


def family(runs):
    """Recompute each rank vector independently by direct sorting."""
    knots,info=events(runs)
    ts=[knots[0]]
    for a,b in zip(knots,knots[1:]):ts.extend([(a+b)/2,b])
    kk=[ranks(runs,t) for t in ts]
    return np.stack(kk),ts,info


def target(y):
    p=int(y.sum());n=len(y)
    assert 0<p<n
    return (p*(n-p)+49)//50


def success(A,B,w,strict):
    a=A@w;b=B@w
    good=(a.min(axis=-1)-b.min())>=target(w)
    if strict:good &= (a>=b).all(axis=-1)
    return good


def pair_hits(runs,t,y):
    """Direct double wins against negatives by run, with 1 for a tie."""
    ret=[]
    for line in runs:
        values=[a*t.denominator-b*t.numerator for a,b in line]
        negatives=sorted(x for x,v in zip(values,y) if v==0)
        ret.append(sum(bisect_left(negatives,x)+bisect_right(negatives,x)
                       for x,v in zip(values,y) if v==1))
    return np.array(ret,dtype=np.int64)


class Prefix:
    def __init__(self,A,B,z,S):
        z=np.asarray(z,dtype=np.int64)
        n=len(z)
        assert np.isin(z,[-1,0,1]).all() and A.shape[1:]==B.shape and B.shape[1]==n
        self.A,self.B,self.S=A,B,S
        self.allmask=(1<<len(B))-1
        self.ncover=self.branches=self.regions=0
        self.safety=None
        self.go_cache={}
        self.exist_cache={}
        self.free=np.flatnonzero(z<0)
        self.fixed=np.maximum(0,z)
        counts=int(self.fixed.sum())+np.arange(len(self.free)+1)
        self.K=np.flatnonzero((counts>0)&(counts<n))
        assert len(self.K)>0
        self.T=(counts*(n-counts)+49)//50
        self.cache={}
    def witness(self,C,d,k):
        """Verify one binary feasibility problem with exactly k free positives."""
        C,d=np.asarray(C,dtype=np.int64),np.asarray(d,dtype=np.int64)
        V=C[:,self.free]
        need=d-C@self.fixed
        key=(k,V.tobytes(),need.tobytes())
        if key not in self.cache:
            v=self.S.solve(V,need,k)
            if v is None:
                self.cache[key]=None
            else:
                w=self.fixed.copy()
                w[self.free]=v
                assert np.all((w==0)|(w==1)) and w.sum()==k+self.fixed.sum()
                assert np.all(C@w>=d)
                self.cache[key]=w
        return self.cache[key]

    def upper(self,V):
        """Maximum row sums of V under every compatible quota, separately."""
        base=(V@self.fixed)[...,None]
        free=np.sort(V[...,self.free],axis=-1)[...,::-1]
        return np.concatenate((base,base+free.cumsum(axis=-1)),axis=-1)

    def bad(self,H,strict):
        # A matched row regressing OR an updated row failing against all
        # initial rows is an exact counterexample to a strict guarantee.
        if strict:
            C=self.B-H
            for c in C:
                hi=self.upper(c)
                for k in self.K[hi[self.K]>=1]:
                    w=self.witness(c[None,:],[1],k)
                    assert w is not None and not success(H,self.B,w,True)
                    return w
        for h in H:
            C=self.B-h
            keep=(self.upper(C)>=1-self.T).all(0)
            for k in self.K[keep[self.K]]:
                w=self.witness(C,np.full(len(C),1-self.T[k]),k)
                if w is not None:
                    assert not success(H,self.B,w,False)
                    return w
        return None

    def safe(self):
        """Every candidate row that is nondecreasing for all completions.

        The unconstrained binary minimum may include one-class completions.
        Their rank differences sum to zero, so neither can cause a loss.
        """
        if self.safety is None:
            D=self.A-self.B
            assert not D.sum(-1).any()
            self.safety=(D@self.fixed+np.minimum(0,D[...,self.free]).sum(-1))>=0
        return self.safety

    def mandatory(self):
        """Every successful mask must update exactly these rows or more.

        If baseline row s fails the floor for some completion, retaining
        row s is impossible irrespective of t. All other rows can be
        retained without changing any guaranteed decision.
        """
        return to_mask([self.bad(self.B[s:s+1],False) is not None
                        for s in range(len(self.B))])

    def universal(self,selective=True):
        """Return one (state index, fixed mask) valid for every completion."""
        if selective in self.go_cache:return self.go_cache[selective]
        safe=self.safe()
        if selective:
            active=np.flatnonzero(safe.any(1))
            updated=np.where(safe[:,:,None],self.A,self.B)
        else:
            active=np.flatnonzero(safe.all(1))
            updated=self.A
        while len(active):
            mid=len(active)//2
            j=active[mid]
            # All selected rows have passed the universal nonloss condition.
            # A smaller fixed mask can only reduce row scores here.
            w=self.bad(updated[j],False)
            if w is None:
                self.go_cache[selective]=(int(j),to_mask(safe[j]))
                return self.go_cache[selective]
            self.ncover+=1
            keep=success(updated[active],self.B,w,True)
            assert not keep[mid]
            active=active[keep]
        self.go_cache[selective]=None
        return None

    def possible(self,selective=True):
        """Return a (state index, mask, labeling) or None if none exists."""
        if selective in self.exist_cache:return self.exist_cache[selective]
        found=self._exist(selective)
        if found is not None:
            j,m,w=found
            assert selective or m==self.allmask
            assert success(apply_mask(self.A[j],self.B,m),self.B,w,True)
            assert np.array_equal(np.delete(w,self.free),np.delete(self.fixed,self.free))
        self.exist_cache[selective]=found
        return found

    def _exist(self,selective):
        A,B=self.A,self.B
        nr=len(B)
        allowable=np.ones((len(A),len(self.T)),dtype=bool)
        if not selective:
            for s in range(nr):
                allowable &= self.upper(A[:,s]-B[s])>=0
            if not np.any(allowable[:,self.K]):return None
        for r in range(nr):
            upper=self.upper(B-B[r])
            # r is an initial minimum for the labeling being sought.
            ok=allowable & (upper>=0).all(0)
            locked=(upper>=self.T) if selective else np.zeros_like(upper,dtype=bool)
            ids=np.flatnonzero(ok[:,self.K].any(1))
            for s in [r]+[q for q in range(nr) if q!=r]:
                if not len(ids):break
                must=self.K[~locked[s,self.K]]
                if not len(must):continue
                block=np.ix_(ids,must)
                ok[block] &= (self.upper(A[ids,s]-B[r])[:,must]>=self.T[must])
                ids=ids[ok[ids][:,self.K].any(1)]
            if not len(ids):continue
            counts=self.K[ok[ids][:,self.K].any(0)]
            for k in sorted(counts,key=lambda q:-int(ok[ids,q].sum())):
                # Every row without a feasible keep option must update.
                force=to_mask(~locked[:,k])
                answer=self._region(ids[ok[ids,k]],r,k,selective,force,0)
                if answer is not None:return answer
        return None

    def _region(self,ids,r,k,selective,force,keep):
        # Coordinate upper envelopes are only used to prove failure and
        # generate proposals. Positive answers must use a single exact state.
        self.regions+=1
        U=self.A[ids].max(0)
        return self._choice(ids,r,k,selective,force,keep,U)

    def _choice(self,ids,r,k,selective,force,keep,U):
        B=self.B
        nr=len(B)
        threshold=self.T[k]
        assert not force&keep
        update=unpack(force,nr)
        retained=unpack(keep,nr)
        C=np.vstack((B-B[r],U[update]-B[r]))
        d=np.r_[retained.astype(int)*threshold,np.full(update.sum(),threshold)]
        if not selective:
            C=np.vstack((C,U-B))
            d=np.r_[d,np.zeros(nr,dtype=int)]
        w=self.witness(C,d,k)
        if w is None:return None
        b=B@w
        assert b.min()==b[r]
        a=self.A[ids]@w
        if selective:
            # For a fixed completion, take the better side of each row.
            works=np.maximum(a,b).min(1)>=b[r]+threshold
        else:
            works=((a>=b).all(1))&(a.min(1)>=b[r]+threshold)
        if works.any():
            loc=np.flatnonzero(works)[0]
            mask=to_mask(a[loc]>=b) if selective else self.allmask
            return int(ids[loc]),mask,w
        if selective:
            cannot=np.maximum(U@w,b)<b[r]+threshold
            if cannot.any():
                # An unresolved disjunction failed at this labeling.
                # Branch on that row, keeping both options exhaustive.
                self.branches+=1
                s=int(np.flatnonzero(cannot)[0])
                bit=1<<s
                assert not (force|keep)&bit
                answer=self._choice(ids,r,k,selective,force,keep|bit,U)
                if answer is not None:return answer
                return self._choice(ids,r,k,selective,force|bit,keep,U)
        # The envelope is feasible but no actual state works for w.
        # Partitioning the parameter representatives is exact.
        assert len(ids)>1
        mid=len(ids)//2
        left=self._region(ids[:mid],r,k,selective,force,keep)
        if left is not None:return left
        return self._region(ids[mid:],r,k,selective,force,keep)


def to_mask(flags):
    return sum(1<<int(i) for i in np.flatnonzero(flags))


def unpack(mask,n):
    assert type(mask)==int and 0<=mask<(1<<n)
    return np.array([bool(mask&(1<<i)) for i in range(n)])


def apply_mask(h,b,mask):
    return np.where(unpack(mask,len(b))[:,None],h,b)


class Batch:
    """Only scores are stored. No ground truth is provided during construction."""
    def __init__(self,H,M,F):
        assert H.ndim==2 and H.shape==M.shape==F.shape
        assert all(a.dtype.kind=='f' and a.itemsize<=8 for a in (H,M,F))
        self.nr,self.n=H.shape
        self.allmask=(1<<self.nr)-1
        self.runs=lines(H,M)
        self.base=lines(F,np.zeros_like(F))
        self.B=ranks(self.base,Q(0))
        self.A,self.ts,self.events=family(self.runs)
        self.cache={}

    def prefix(self,z,seconds=900):
        return Prefix(self.A,self.B,z,Search(seconds))

    def valid(self,z,t,mask,selective=True,seconds=900):
        t=Q(t)
        assert 0<=t<=1 and (selective or mask==self.allmask)
        p=self.prefix(z,seconds)
        return p.bad(apply_mask(ranks(self.runs,t),self.B,mask),True) is None

    def score(self,y,t,mask):
        """Evaluate the exact t and fixed mask, without reselecting either."""
        y=np.asarray(y)
        assert y.shape==(self.n,) and np.isin(y,[0,1]).all()
        t=Q(t)
        assert 0<=t<=1
        used=unpack(mask,self.nr)
        p=int(y.sum())
        den=2*p*(self.n-p)
        if not den:return dict(eligible=False)
        u=pair_hits(self.base,t,y)
        a=pair_hits(self.runs,t,y)
        h=apply_mask(ranks(self.runs,t),self.B,mask)
        chosen=np.where(used,a,u)
        assert (h@y-p*(p-1)==chosen).all() and (self.B@y-p*(p-1)==u).all()
        delta=chosen-u
        W=int(chosen.min()-u.min())
        R=int(delta.min())
        ok=100*W>=den and R>=0
        assert success(h,self.B,y,True)==ok
        return dict(eligible=True,denom2=den,baseline_wins2=u.tolist(),delta2=delta.tolist(),
                    W_pp=str(Q(100*W,den)),R_pp=str(Q(100*R,den)),
                    regressions=int((delta<0).sum()),success=ok)

    def sweep(self,y):
        """Complete-label oracle. A mask here is hindsight only."""
        y=np.asarray(y)
        assert y.shape==(self.n,) and np.isin(y,[0,1]).all()
        p=int(y.sum())
        den=2*p*(self.n-p)
        out=dict(eligible=bool(den),n=self.n,p=p,states=len(self.ts),events=self.events)
        if not den:return out
        u=pair_hits(self.base,Q(0),y)
        a=np.stack([pair_hits(self.runs,t,y) for t in self.ts])
        assert (self.A@y-p*(p-1)==a).all() and (self.B@y-p*(p-1)==u).all()
        out.update(denom2=den,baseline_wins2=u.tolist())
        for name,c in [('select',np.maximum(a,u)),('all',a)]:
            safe=(c>=u).all(1)
            gain=c.min(1)-u.min()
            ok=(100*gain>=den)&safe
            best=int(gain[safe].max()) if safe.any() else None
            ends=[int(gain[i]) for i in (0,-1) if safe[i]]
            out[name]=dict(possible=bool(ok.any()),
                best_safe_W_pp=None if best is None else str(Q(100*best,den)),
                endpoints_possible=bool(ok[0] or ok[-1]),
                best_safe_endpoint_W_pp=str(Q(100*max(ends),den)) if ends else None)
        return out

    def validate(self,record,selective,cap=24,seconds=900):
        """Audit a terminal record using only answers in its supplied trace."""
        status=record['decision']
        k,t,m=record['cost'],record['t'],record['mask']
        trace=record['trace']
        assert status in ('GO','STOP','DEFER')
        assert type(k)==int and 0<=k<=cap<self.n
        assert type(m)==int and 0<=m<=self.allmask
        assert isinstance(trace,list) and len(trace)==k
        assert len({i for i,b in trace})==k
        z=np.full(self.n,-1,dtype=np.int64)
        for i,b in trace:
            assert type(i)==int and 0<=i<self.n and type(b)==int and b in (0,1)
            z[i]=b
        solver=Search(seconds)
        terminal=Prefix(self.A,self.B,z,solver)
        out=dict(verified=True,decision=status,cost=k,mask=m,t=None)
        if status=='GO':
            assert isinstance(t,str) and 0<=Q(t)<=1 and m>0
            assert selective or m==self.allmask
            t=Q(t)
            h=apply_mask(ranks(self.runs,t),self.B,m)
            assert terminal.bad(h,True) is None,'invalid GO or invalid fixed action'
            out['t']=str(t)
            out['at_interior_crossing']=t in self.ts[2:-1:2]
            if selective:
                required=terminal.mandatory()
                assert m==required,('nonminimal mask',m,required)
                out['verified_minimum_mask']=required
        else:
            assert t is None and m==0
            possible=terminal.possible(selective)
            if status=='STOP':
                assert possible is None,'premature STOP'
            else:
                assert k==cap,'DEFER before cap'
                assert possible is not None,'unnecessary DEFER, STOP available'
                assert terminal.universal(selective) is None,'unnecessary DEFER, GO available'
        # A GO remains a GO after revealing more labels. A STOP also
        # persists. Hence the immediate predecessor excludes early stopping
        # at any previous prefix of this trace.
        if k:
            z[trace[-1][0]]=-1
            previous=Prefix(self.A,self.B,z,solver)
            if status!='STOP':assert previous.universal(selective) is None,'earlier GO available'
            if status!='GO':assert previous.possible(selective) is not None,'earlier STOP available'
            out['previous']='OPEN'
        out.update(nodes=solver.nodes,lp=solver.lp,exact_dual=solver.dual,
                   splits=solver.splits,quota_bound=solver.pruned)
        return out

    def audit(self,records,y,cap=24,seconds=900):
        """Check each submitted trace before evaluating retrospective scores."""
        assert set(('all','select'))<=set(records)
        checks={}
        for name in ('all','select'):
            checks[name]=self.validate(records[name],name=='select',cap,seconds)
            assert all(y[i]==b for i,b in records[name]['trace']),'trace does not match labels'
        truth=self.sweep(y)
        if truth['eligible']:
            for name,v in checks.items():
                if v['decision']=='GO':
                    assert truth[name]['possible']
                    actual=self.score(y,v['t'],v['mask'])
                    assert actual['success']
                    assert Q(actual['W_pp'])<=Q(truth[name]['best_safe_W_pp'])
                    v['actual']=actual
                elif v['decision']=='STOP':
                    assert not truth[name]['possible']
            if truth['all']['possible']:assert truth['select']['possible']
        return dict(truth=truth,checks=checks)


def snapshot(root):
    lock=(root/'ACTIONS.sha256').read_bytes()
    hashes={}
    for line in lock.decode().splitlines():
        digest,path=line.split('  ',1)
        key=Path(path).as_posix()
        assert key not in hashes
        hashes[key]=digest
    assert sha256((root/'PROTOCOL.sha256').read_bytes()).hexdigest()==hashes['PROTOCOL.sha256']
    decisions={}
    for c in PANEL:
        key=f'results/actions/{c}.json'
        blob=(root/key).read_bytes()
        assert sha256(blob).hexdigest()==hashes[key],'decision seal mismatch'
        decisions[c]=blob
    return lock,decisions


def panel_row(root,c,lock,blob,seconds):
    record=json.loads(blob)
    assert record['product']==c
    row=dict(product=c,actions_sha256=sha256(lock).hexdigest(),record_sha256=sha256(blob).hexdigest())
    sf=root/f'full/scores/{c}.npz'
    lf=root/f'labels/{c}.npy'
    y=np.load(lf,allow_pickle=False)
    assert y.shape==(64,) and np.isin(y,[0,1]).all()
    with np.load(sf,allow_pickle=False) as f:
        h,m,base=(f[k] for k in ('H','M','F'))
        assert h.shape==m.shape==base.shape==(5,64)
    row.update(scores_sha256=sha256(sf.read_bytes()).hexdigest(),labels_sha256=sha256(lf.read_bytes()).hexdigest())
    for arm,ix in [('A',slice(0,32)),('B',slice(32,64))]:
        batch=Batch(h[:,ix],m[:,ix],base[:,ix])
        row[arm]=batch.audit(record[arm],y[ix],24,seconds)
    return dict(row,verified=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--after-seal',action='store_true',
                    help='attest all actions have been sealed before outcome analysis')
    ap.add_argument('--root',type=Path,default=ROOT)
    ap.add_argument('--seconds',type=float,default=900,help='CPU deadline per trace check')
    ap.add_argument('product',nargs='*',help='default all 15 products')
    args=ap.parse_args()
    if not args.after_seal:ap.error('locked decisions required, use --after-seal')
    products=args.product or PANEL
    if not set(products)<=set(PANEL) or len(set(products))!=len(products):
        ap.error('unknown or duplicate product')
    lock,decisions=snapshot(args.root)
    for c in products:
        row=panel_row(args.root,c,lock,decisions[c],args.seconds)
        print(json.dumps(row,separators=(',',':')),flush=True)
    assert snapshot(args.root)==(lock,decisions),'action seal changed during verification'


if __name__=='__main__':main()
