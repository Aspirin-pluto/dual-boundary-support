"""The chosen inference rule and controlled competitors. Each test image is processed independently."""
import numpy as np
from bridge import solve
KEYS=['2center','2n','1minctx','1cost','1index']
Q=(np.arange(32)[:,None]//16)*2+(np.arange(32)[None,:]//16)
def outside(x):
    return np.stack([np.median(x[:,Q!=j],axis=1) for j in range(4)],axis=1)[:,Q]
def predict(c,d,explain=False):
    n=len(c);u=d['baseline'].reshape(c.shape);b=d['2center'].reshape(c.shape)
    ix=d['nearest'].reshape(c.shape);k=d['2n'].reshape(c.shape)
    assert (u<=b+.005).all()
    shift=np.maximum(0,outside(2*u-c-b))
    p,src=solve(c+shift,u,ix,b,k)
    if not explain:return p
    return p,src,shift
def methods(c,d):
    n=len(c)
    u=d['baseline'].reshape(c.shape);ix=d['nearest'].reshape(c.shape)
    b=d['2center'].reshape(c.shape);k=d['2n'].reshape(c.shape)
    p,src,shift=predict(c,d,True)
    j=np.minimum(c,u)
    bridge,bi=solve(c,u,ix,b,k)
    short=np.minimum(c+shift,u)
    # Position-agnostic control for restored discounts. Compare with Capped which also removes all excursions above C.
    lost=np.maximum(c-p,0)
    left=lost.sum((1,2),keepdims=True,dtype='d')
    orig=(c-j).sum((1,2),keepdims=True,dtype='d')
    ratio=np.divide(left,orig,out=np.zeros_like(left),where=orig>0)
    assert (ratio<=1.00001).all() and (p>=j-.005).all()
    capped=np.minimum(p,c)
    mass=(c-ratio*(c-j)).astype('f')
    assert np.allclose(np.maximum(c-mass,0).sum((1,2),dtype='d'),left.ravel(),rtol=1e-5,atol=.0003)
    blind=d['1cost'][:,:,0].reshape(c.shape);blind_index=d['1index'][:,:,0].reshape(c.shape)
    return dict(Joint=(j,ix),Far=(np.minimum(c,b),k),Blind=(np.minimum(c,blind),blind_index),
        Bridge=(bridge,bi),ShiftOnly=(short,ix),Mass=(mass,ix),Capped=(capped,src),Proposed=(p,src))
