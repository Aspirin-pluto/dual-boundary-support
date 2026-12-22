"""Cross-layer validation of spatially cross-fitted affine reconstructions."""
import os
for k in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import numpy as np
A='Ref4 Pool4 Block Half Cross Uniform Same Raw All NoMass RandomFold Opposite Mass Shuffle'.split()
I=np.arange(1024)
fold=I//32//16*2+I%32//16
order=np.argsort(fold,kind='stable').reshape(4,256)
others=np.array([[j for j in range(4) if j!=i] for i in range(4)])
near=(abs(I//32-I[:,None]//32)<=2)&(abs(I%32-I[:,None]%32)<=2)

def four(x):return np.partition(x,3,axis=1)[:,:4]
def same(x):
    d=np.maximum(0,1-x@x.T)
    d[near]=np.inf
    return d
def gain(x,y):
    return np.median(four(same(x)).mean(1))/max(1.e-7,np.median(four(same(y)).mean(1)))
def reference(y):return y
def query(x):
    return x,same(x)

def choose(q,d,r):
    v=np.maximum(0,1-q@r.T)
    src=np.argpartition(v,3,axis=1)[:,:4]
    a=v[I[:,None],src]
    raw=a.mean(1)
    med=np.median(raw[order],axis=1)
    floor=raw-np.median(med[others],axis=1)[fold]
    full=np.column_stack([a,np.maximum(d,floor)])
    keep=np.argpartition(full,3,axis=1)[:,:4]
    block=full[I[:,None],keep].mean(1)
    b=np.where(keep<4,src[I[:,None],keep.clip(max=3)],len(I)+keep-4)
    pool=four(np.column_stack([a,d])).mean(1)
    return raw,pool,block,src,b

def affine(x,y,j):
    v=np.concatenate((y,x),axis=0)[j]
    v-=x[:,None,:]
    g=v@v.transpose(0,2,1)
    reg=np.trace(g,axis1=1,axis2=2).clip(min=4.e-7)*.25
    g[:,np.arange(4),np.arange(4)]+=reg[:,None]
    w=np.linalg.solve(g,np.ones((len(j),4,1),'f')).squeeze(2)
    return w/w.sum(1,keepdims=True)

def residuals(q,r,i,j,a,b):
    # At fixed indices shift the query only, never the reference bank.
    bank=np.concatenate((r,q),0)
    d0,d1=bank[i],bank[j]
    t=q-np.einsum('ij,ijk->ik',a,d0)
    u=q-np.einsum('ij,ijk->ik',b,d1)
    m=(b*(j<len(q))).sum(1,keepdims=True)
    return (t,u,m),(q-d0.mean(1),q-d1.mean(1),(j<len(q)).mean(1,keepdims=True,dtype='f'))

def exterior(x,group=order):
    h=np.empty_like(x)
    h[group]=np.median(x[group].mean(1)[others],axis=1)[:,None,:]
    return h
def project(t,u,m,shift):
    a=t-shift
    b=a-(u-m*shift)
    den=np.einsum('ij,ij->i',b,b)
    return np.divide(np.einsum('ij,ij->i',a,b),den,where=den>=1.e-8,out=np.ones_like(den)).clip(0,1)
def run(qc,r,otherq,otherr,seed,check=False):
    q,d=qc
    raw,pool,block,i,j=choose(q,d,r)
    a=affine(q,r,i)
    b=affine(q,r,j)
    if check:
        for w in (a,b):np.testing.assert_allclose(w.sum(1),1.,atol=2.e-6)
    cross,uniform=residuals(otherq[0],otherr,i,j,a,b)
    samefit,_=residuals(q,r,i,j,a,b)
    t,u,m=cross
    shift=exterior(t)
    k=project(t,u,m,shift)
    random=np.random.default_rng(seed).permutation(len(I)).reshape(4,-1)
    alphas=[k,project(*uniform,exterior(uniform[0])),project(*samefit,exterior(samefit[0])),
            project(*cross,0.),project(*cross,t.mean(0)),project(t,u,1.,shift),project(*cross,exterior(t,random)),1.-k]
    return np.stack([raw,pool,block,.5*(raw+pool),*[raw-g*(raw-block) for g in alphas]])

def match(arr,seed):
    raw,pool=arr[[0,2]].astype('d')
    cap=(raw-pool).clip(min=0)
    wish=(arr[4].astype('d')-pool).clip(min=0)
    wish=np.minimum(wish,cap)
    total=wish.sum()
    a=cap*total/max(1.e-30,cap.sum())
    b=np.random.default_rng(seed).permutation(wish/np.maximum(1.e-30,cap))*cap
    need=total-b.sum()
    spare=cap-b if need>=0 else b
    b+=need*spare/max(1.e-30,spare.sum())
    for z in (a,b):
        assert abs(z.sum()-total)<1.e-7 and (z>=-1.e-7).all() and (z<=cap+1.e-7).all()
    return np.vstack([arr,(pool+a).astype('f'),(pool+b).astype('f')])
