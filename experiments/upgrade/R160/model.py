"""Spatial joint exceedances with a conditional randomization expectation."""
import os
for name in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
import numpy as np
A='Ref4 Pool4 Block Half Support Shape Mean Blur Rewire Reverse Bounded Global Mass Shuffle'.split()
n=1024
I=np.arange(n)
def grid():
    g=np.pad(I.reshape(32,32),1,mode='constant',constant_values=-1)
    h=np.stack([g[y:y+32,x:x+32].ravel() for y in range(3) for x in range(3) if (y,x)!=(1,1)],1)
    return h.clip(min=0),h>=0
J,valid=grid()
degree=valid.sum(1)
rng=np.random.default_rng(160)
order=rng.permutation(n)
inverse=np.argsort(order)
perm=rng.permutation(n)
def local(x):
    return (np.minimum(x[:,None],x[J])*valid).sum(1)/degree
def null(x):
    idx=np.argsort(x,kind='stable')
    q=x[idx]
    value=(q.cumsum()+q*(n-2-I))/(n-1)
    z=np.empty_like(x)
    z[idx]=value
    return z
def run(row):
    d,p,b=row
    x=b.astype('d')
    l=local(x)
    e=null(x)
    u=l-e
    main=np.maximum(0,x+u)
    assert (main<=2*x+1.e-10).all()
    neighbor=(x[J]*valid).sum(1)/degree
    def match(z,m):
        if z.sum()==0:return x.copy() if m==x.sum() else main.copy()
        return z*(m/z.sum())
    shape=match(main,x.sum())
    avg=np.maximum(0,x+neighbor-(x.sum()-x)/(n-1))
    rewired=np.maximum(0,x+local(x[order])[inverse]-e)
    reverse=np.maximum(0,x-u)
    limited=np.minimum(d,np.maximum(p,main))
    glob=np.maximum(0,x+np.minimum(x,x.mean())-e)
    mass=match(x,main.sum())
    random=match(np.maximum(0,x+u[perm]),main.sum())
    z=np.stack((d,p,b,.5*(d+p),main,shape,avg,.5*(x+neighbor),rewired,reverse,limited,glob,mass,random)).astype('f')
    assert abs(z[-2:].sum(1,dtype='d')-z[4].sum(dtype='d')).max()<1.e-6*max(1.,main.sum())
    return z,np.array([x.mean(),l.mean(),e.mean(),u.mean(),abs(u).mean(),u.min(),u.max(),(u>1.e-6).mean()])
