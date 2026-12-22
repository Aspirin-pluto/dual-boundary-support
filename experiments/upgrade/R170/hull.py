"""Count + common position relaxation, offline matched stopping audit.
Integer checks of all accepted primal solutions and all infeasibility claims.
No missing solution, timeout or failed check is interpreted as infeasible.
"""
from pool170 import *
from scipy.optimize import linprog
from fractions import Fraction
from concurrent.futures import ProcessPoolExecutor,as_completed
import time,warnings
if not __debug__:raise RuntimeError("assertions required")
warnings.filterwarnings('ignore',message='Unrecognized options detected*')
def cert(M,b,res):
    # Box upper bound on a nonnegative combination of M v >= b.
    # Integer checked; v includes x and homogeneous variables, all in [0,1].
    w=np.maximum(0,-res.ineqlin.marginals)
    for n in (10000,10**8,10**11):
        lam=np.rint(n*w).astype(np.int64)
        if int(lam.sum())*max(int(np.abs(b).max()),int(np.abs(M).max()))*(1+M.shape[1])>=2**62:break
        if int(lam@b)>np.maximum(lam@M,0).sum():return True
    return False
def point(M,b,z):
    # Reconstruct a rational feasible vector; check ALL constraints exactly.
    for limit in (4096,10**6,10**8):
        fs=[Fraction(float(t)).limit_denominator(limit) for t in z]
        n=math.lcm(*(f.denominator for f in fs))
        if n>10**60: continue
        dtype=object if n*max(int(np.abs(b).max()),int(np.abs(M).max()))*(1+M.shape[1])>=2**61 else np.int64
        v=np.array([f.numerator*(n//f.denominator) for f in fs],dtype=dtype)
        if (v>=0).all() and (v<=n).all() and (M@v>=b.astype(dtype)*n).all():return v,n
    return None
def restore(M,b,z):
    # Reconstruct an LP vertex from active integer equations. Use floating
    # QR solely to suggest the basis. All equalities/inequalities checked afterwards.
    from scipy.linalg import qr
    from sympy import Matrix
    fixed=np.minimum(abs(z),abs(z-1))<1e-10
    if fixed.all():return None
    chosen=np.flatnonzero(~fixed)
    active=np.flatnonzero(abs(M@z-b)<1e-8)
    if len(active)<len(chosen):return None
    piv=qr(M[active][:,chosen].T.astype(float),pivoting=True,mode='economic')[2]
    use=active[piv[:len(chosen)]]
    A=M[use]
    rhs=b[use]-A[:,fixed]@np.rint(z[fixed]).astype(np.int64)
    try:
        x,den=Matrix(A[:,chosen]).to_DM().solve_den(Matrix(rhs).to_DM())
    except (ValueError,ArithmeticError):return None
    n=abs(int(den))
    v=np.array([n*round(float(y)) for y in z],dtype=object)
    v[chosen]=[int(y)*(1 if den>0 else -1) for y in x.to_Matrix()]
    if n>0 and (v>=0).all() and (v<=n).all() and (M@v>=b.astype(object)*n).all():return v,n
    return None
def solve(M,b):
    for method in ['highs-ds','highs-ipm']:
        r=linprog(np.r_[np.zeros(M.shape[1]),1.],A_ub=-np.c_[M,np.ones(len(b))],b_ub=-b,
            bounds=[(0,1)]*M.shape[1]+[(0,None)],method=method,
            options=dict(threads=1,primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9,time_limit=5))
        if not r.success:continue
        if r.fun>0 and cert(M,b,r):return 'no',None
        z=point(M,b,r.x[:-1])
        if z is not None:return 'yes',z
        if abs(r.fun)<1e-9:return 'guide',r.x[:-1]
    return 'unknown',None
def constraints(D,R,forced,j,active):
    # Conditional hull of a union of at most five polytopes per outside assignment u.
    # D[r,s] = V_r - B_s (future position coefficients).
    # R[r,s,u] = V_r - B_s (known plus outside contribution).
    h=D.shape[-1];n=h+sum(len(s)*(h+1) for u,s in active)
    m,b=[],[]
    def add(x,a=0,eq=False):
        m.append(x);b.append(a)
        if eq:m.append(-x);b.append(-a)
    def empty():return np.zeros(n,np.int64)
    v=empty();v[:h]=1;add(v,j,True)
    for a,rhs in enumerate(forced):
        if rhs<=-9999:continue
        d=D[a//5,a%5]
        if np.sort(d)[:j].sum()>=rhs:continue
        v=empty();v[:h]=d;add(v,rhs)
    offset=h
    for (u,S) in active:
        zs=[offset+(1+h)*i for i in range(len(S))]
        v=empty();v[zs]=1;add(v,1,True)
        for i in range(h):
            v=empty();v[i]=-1;v[np.array(zs)+1+i]=1;add(v,0,True)
        for z,s in zip(zs,S):
            sl=slice(z+1,z+h+1)
            v=empty();v[z]=-j;v[sl]=1;add(v,0,True)
            for i in range(h):
                v=empty();v[z]=1;v[z+1+i]=-1;add(v)
            for r in range(5):
                for col,q in ((r,0),(s,u[1])):
                    v=empty();v[z]=R[r,col,u[0]]-q;v[sl]=D[r,col];add(v)
        offset+=len(zs)*(1+h)
    assert offset==n
    return np.stack(m),np.array(b,np.int64)
def test(B,V,obs,j,forced):
    k=len(obs);h=24-k; diff=V[:,None,:]-B[None,:,:]
    D=diff[:,:,k:24].astype(np.int64)
    R=(diff[:,:,:k]@np.asarray(obs,np.int64))[:,:,None]+diff[:,:,24:]@U.T
    p=sum(obs)+j+U.sum(1)
    q=(p*(32-p)+49)//50
    possible=((np.sort(D,axis=2)[:,:,h-j:].sum(2)[:,:,None]+R)>=q).all(axis=0)
    active=[]
    for it in range(50):
        M,b=constraints(D,R,forced,j,active)
        state,val=solve(M,b)
        if state=='guide':
            # Approximate intermediate points may suggest additional tails only.
            gaps=((D@val[:h])[:,:,None]+R).min(axis=0).max(axis=0)-q
            for (u,_),s in active:gaps[u]=0
            u=int(gaps.argmin())
            if gaps[u]<-1e-8:
                active.append(((u,int(q[u])),list(map(int,np.flatnonzero(possible[:,u])))))
                continue
            val=restore(M,b,val)
            if val is None:return 'unknown',it+1,{}
            state='yes'
        if state!='yes':return state,it+1,{}
        v,n=val
        x=v[:h]
        if n>10**12:x=x.astype(object)
        actual=(D@x)[:,:,None]+R.astype(x.dtype)*n
        assert (actual[np.arange(5),np.arange(5)]>=0).all()
        margin=actual.min(axis=0).max(axis=0)-q.astype(x.dtype)*n
        for (u,_),s in active:margin[u]=0
        u=int(margin.argmin())
        if margin[u]>=0:
            # For u not in active the common x itself works with one old row.
            return 'yes',it+1,dict(j=int(j),den=int(n),nums=[int(i) for i in v],active=[(i,S) for (i,_),S in active])
        S=list(map(int,np.flatnonzero(possible[:,u])))
        assert len(S)>1
        active.append(((u,int(q[u])),S))
    return 'unknown',50,{}
def run1(key,k):
    t0=time.perf_counter()
    g,pl,o,c,e=ledger()[key];A=matrices(key)
    obs=[v for i,v in c['trace'][:k]]
    cases,why,force=prepare(A,obs)
    idx=np.flatnonzero(why==0)
    idx=sorted(idx,key=lambda i:(abs(2*cases[i][0]-(24-k)),cases[i][2].bit_count(),-cases[i][1]))
    row=dict(key=key,k=k,cases=len(cases),single=int((why==1).sum()),weighted=int((why==2).sum()),
             survivors=len(idx),examined=0,unknown=0,lp=0,verdict='no',elapsed=0.)
    w={}
    for i in idx:
        j,t,mask,v=cases[i]
        state,n,point=test(A[0],v,obs,j,force[i])
        row['lp']+=n;row['examined']+=1
        if state=='yes':
            row['verdict']='yes';w=dict(key=key,k=k,t=t,mask=mask,**point)
            break
        if state=='unknown':row['unknown']+=1
    else:
        if row['unknown']:row['verdict']='unknown'
    row['elapsed']=round(time.perf_counter()-t0,4)
    return row,w
def dispatch():
    inputs=csvread(here/(prefix+'filter.csv'))
    inputs.sort(key=lambda x:-int(x['left']))
    with ProcessPoolExecutor(8) as pool:
        jobs=[pool.submit(run1,d['key'],int(d['k'])) for d in inputs]
        out=[]
        for task in as_completed(jobs):
            r,w=task.result();out.append((r,w))
            if r['survivors']:print(r,flush=True)
    out.sort(key=lambda a:(a[0]['key'],a[0]['k']))
    save(here/(prefix+'hull.csv'),[r for r,w in out])
    (here/(prefix+'witness.json')).write_text(json.dumps([w for r,w in out if w]),encoding='utf8')
    print(len(out),Counter(r['verdict'] for r,w in out),flush=True)
if __name__=='__main__':dispatch()
