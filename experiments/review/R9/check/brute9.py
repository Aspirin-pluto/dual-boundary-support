"""Literal 32-mask tests and optional historical R8 fixtures for verify9.py."""
from verify9 import Batch, Q, np, PANEL, json, argparse, Path, unpack, apply_mask
from itertools import product,combinations
from time import process_time


def completions(z):
    free=np.flatnonzero(z<0)
    X=np.tile(z,(2**len(free),1))
    X[:,free]=np.array(list(product([0,1],repeat=len(free))))
    return X[(0<X.sum(1))&(X.sum(1)<len(z))]


def literal(A,B,X):
    """All masks as literal fixed decisions over all compatible labelings."""
    a=A@X.T
    b=B@X.T
    p=X.sum(1)
    pairs=p*(X.shape[1]-p)
    possible=[]
    certain=[]
    adaptive=np.zeros((len(A),len(X)),dtype=bool)
    for m in range(1<<len(B)):
        chosen=np.where(unpack(m,len(B))[None,:,None],a,b[None,:,:])
        ok=(50*(chosen.min(1)-b.min(0))>=pairs)&(chosen>=b).all(1)
        possible.append(ok.any(1))
        certain.append(ok.all(1))
        adaptive|=ok
    return np.stack(possible),np.stack(certain),adaptive


def direct(values):
    return np.array([[sum(int(x>z)*2+int(x==z) for z in row)-1
                      for x in row] for row in values],dtype=np.int64)


def exhaustive(N):
    g=np.random.default_rng(20270111)
    counts={m:dict(GO=0,OPEN=0,STOP=0) for m in ('selective','all')}
    branch=regions=separated=deceptive=0
    for j in range(N):
        n=int(g.integers(3,9))
        H,M,F=g.integers(-3,8,(3,5,n))*0.125
        if j%3==0:F=H-g.integers(0,2,(5,1))*M
        if j%11==0:
            H[0,:2]=H[0,0];M[0,:2]=M[0,0]
            H[1,:2]=H[1,0]
            M[2,:2]=H[2,:2]
        batch=Batch(H,M,F)
        # Reconstruct crossings from integer eighths with independent loops.
        h,m=(8*H).astype(int),(8*M).astype(int)
        knots={Q(0),Q(1)}
        for v,u in zip(h,m):
            for l,r in combinations(range(n),2):
                if u[l]==u[r]:continue
                t=Q(int(v[l]-v[r]),int(u[l]-u[r]))
                if 0<=t<=1:knots.add(t)
        assert sorted(knots)==batch.ts[::2]
        assert np.array_equal(batch.B,direct(F))
        for t,a in zip(batch.ts,batch.A):
            assert np.array_equal(a,direct(t.denominator*h-t.numerator*m))
        y=g.integers(0,2,n);y[:2]=[0,1]
        z=y.copy();z[g.random(n)<g.random()]=-1
        X=completions(z)
        any_y,all_y,adaptive=literal(batch.A,batch.B,X)
        deceptive+=int(adaptive.all(1).any() and not all_y.any())
        query=batch.prefix(z,60)
        modes=[]
        for name,selective in [('selective',True),('all',False)]:
            ex=query.possible(selective)
            go=query.universal(selective)
            assert (ex is not None)==bool((any_y if selective else any_y[-1]).any())
            assert (go is not None)==bool((all_y if selective else all_y[-1]).any())
            if ex is not None:
                i,mask,w=ex
                assert any_y[mask,i] and (X==w).all(1).any()
                assert batch.score(w,batch.ts[i],mask)['success']
            if go is not None:
                i,mask=go
                assert all_y[mask,i] and batch.valid(z,batch.ts[i],mask,selective)
                if selective:
                    required=query.mandatory()
                    assert all_y[required,i]
                    assert all((int(m)&required)==required for m in np.flatnonzero(all_y.any(1)))
            # An independently selected fixed action, possibly invalid.
            m=int(g.integers(0,32)) if selective else 31
            i=int(g.integers(0,len(batch.A)))
            assert bool(all_y[m,i])==batch.valid(z,batch.ts[i],m,selective)
            mode='GO' if go else 'OPEN' if ex else 'STOP'
            counts[name][mode]+=1
            modes.append(mode)
        separated+=int(modes[0]!=modes[1])
        branch+=query.branches
        regions+=query.regions
        truth=batch.sweep(y)
        assert truth['select']['possible']==bool(literal(batch.A,batch.B,y[None,:])[0].any())
        assert truth['all']['possible']==bool(literal(batch.A,batch.B,y[None,:])[0][-1].any())
    print(dict(problems=N,masks_per_state=32,counts=counts,branch=branch,regions=regions,
               distinct_outcomes=separated,adaptive_mask_false_go=deceptive,verified=True),flush=True)


def historical(root):
    # Archived ordinary/full adaptive trace. Complete the trace to 24 in
    # increasing unused index order for an exhaustive 2^8 completion test.
    for c in PANEL:
        start=process_time()
        y=np.load(root/f'input_A/{c}.npy',allow_pickle=False).astype(int)
        with np.load(root/f'input_A/{c}.npz',allow_pickle=False) as f:
            batch=Batch(*(f[k] for k in ['H','M','F']))
        inp=json.loads((root/f'results/decisions/{c}.json').read_text())
        rec=inp['methods']['adaptive']
        order=[i for i,b in rec['trace']]
        order.extend(i for i in range(32) if i not in order)
        z=np.full(32,-1,dtype=int);ix=order[:24];z[ix]=y[ix]
        query=batch.prefix(z)
        X=completions(z)
        any_y,all_y,_=literal(batch.A,batch.B,X)
        modes=[]
        for selective in (True,False):
            can=query.possible(selective)
            cert=query.universal(selective)
            assert bool(can)==bool((any_y if selective else any_y[-1]).any())
            assert bool(cert)==bool((all_y if selective else all_y[-1]).any())
            modes.append('GO' if cert else 'OPEN' if can else 'STOP')
        # Replay the archived all-row direct verdict at its original cost.
        d=rec['direct']
        if d['decision']=='GO':
            ix=order[:d['cost']]
            x=np.full(32,-1,dtype=int);x[ix]=y[ix]
            assert batch.valid(x,d['t'],31,False)
        elif d['decision']=='STOP':
            ix=order[:d['cost']]
            x=np.full(32,-1,dtype=int);x[ix]=y[ix]
            assert batch.prefix(x).possible(False) is None
        else:
            assert modes[-1]=='OPEN'
        print(c,*modes,round(process_time()-start,3),'CPU s',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n',type=int,default=300)
    parser.add_argument('--r8',type=Path,help='optional path to frozen R8 archive')
    args=parser.parse_args()
    exhaustive(args.n)
    if args.r8:historical(args.r8)
