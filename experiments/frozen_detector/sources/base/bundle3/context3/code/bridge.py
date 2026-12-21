"""Allow a short transfer only if there is a chain to external or spatially independent evidence."""
import numpy as np
def solve(c,base,ix,remote,far,cap=1024):
    # Relax synchronously. Replace pointers *only* on strict improvement.
    n=len(c);shape=c.shape;z=c.reshape(n,1024);a=base.reshape(n,1024);b=remote.reshape(n,1024)
    i=ix.reshape(n,1024);k=far.reshape(n,1024)
    t=np.minimum(z,b);src=np.where(b<z,k,-1).astype('i2')
    for step in range(cap):
        proposed=np.maximum(a,np.take_along_axis(t,i,axis=1))
        better=proposed<t
        if not better.any():break
        np.copyto(src,i,where=better);np.minimum(proposed,t,out=t)
    else:
        if cap>=1024:raise ArithmeticError('Path bound exceeded')
    return t.reshape(shape),src.reshape(shape)
def variants(c,d):
    a=d['baseline'];b=d['2center'];ix=d['nearest'];k=d['2n']
    s,p=solve(c,a,ix,b,k)
    v,_=solve(c,a,ix,b,k,cap=1)
    # Can a disjoint surrounding window, by itself, justify a short transfer?
    inside=d['1cost'][:,:,:8].min(2)
    w,_=solve(c,a,ix,np.minimum(b,inside),k)
    # Calibrate just the independent terminal. No reference calibration on short edges.
    from bounds import gap
    h=gap(c,a.reshape(c.shape))
    y,_=solve(c+h,a,ix,b,k)
    return {'Bridge':s,'SingleHop':v,'BridgeCtx':w,'BridgeShift':y}
