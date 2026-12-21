"""A two-stage reconstruction rule. Inference has no access to labels or group information."""
import numpy as np
from energy import compute, median
from main5 import compete
from trust import take

def matched_mass(x,z,b):
    # z is the candidate; b is the lowest permissible map of the particular control.
    d=(x.astype('d')-b)
    mass=d.sum((1,2),keepdims=True)
    want=(x.astype('d')-z).sum((1,2),keepdims=True)
    assert np.all(want<=mass+3e-4)
    rate=np.divide(want,mass,out=np.zeros_like(mass),where=mass>0)
    out=(x-np.minimum(rate,1.)*d).astype('f')
    assert np.max(abs((z.astype('d')-out).sum((1,2))))<3e-4
    return out

def predict(a,cal,valid):
    c,j,g,v,u,hg,hj,e,th,w=a
    guard,gi,_,_,T=compete(*a)
    rare=e>th
    def protect(h,idx,y):
        b=take(rare,idx)
        y0=np.where(rare&b,np.maximum(y,h),y)
        return y0+(1-w)*(rare|b)*np.maximum(0,h-y0)
    free=(u+median(u)*((1-w)/max(w,1.e-6))).astype('f')
    uu=protect(hg,g,free)
    vv=protect(hj,j,v)
    top=np.minimum(T,np.minimum(uu,vv)).astype('f')
    idx=np.where(top<T,np.where(uu<vv,g,j),-1).astype('i2')
    r=((np.searchsorted(np.sort(cal),e,side='right')+.5)/(len(cal)+1)).astype('f')
    missing=np.ones(1024,bool)
    missing[valid]=False
    r[:,missing.reshape(32,32)]=.5
    rank=1-np.maximum(r,take(r,g))**2
    # Both endpoints must stand above the connecting saddle when it exceeds the image median.
    lower=np.minimum(c,take(c,g))
    center=median(c)
    sep=np.where(hg<=center,1,np.maximum(0,lower-hg)/np.maximum(1e-6,lower-center))
    assert sep.min()>=0 and sep.max()<=1
    order=top>take(T,g)
    d=np.maximum(0,top-u)
    # Every newly active edge falls strictly in T. This does not apply to the first-stage edges.
    z=top-d*((1-w)*rank)*sep*order
    raw=np.minimum(top,u)
    assert np.all(guard<=top) and np.all(top<=T)
    assert np.all(z>=raw) and np.all(z<=top)
    assert np.all((z==top)|(T>take(T,g)))
    return dict(Bilateral=z,Protected=top),dict(c=c,T=T,top=top,idx=idx,raw=raw,g=g)
