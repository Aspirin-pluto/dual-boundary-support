"""Spatial reconstruction bounds, independent of image labels or other queries."""
import numpy as np
def share(gap,x):
    return np.clip(x.sum(-1,keepdims=True,dtype='d')/np.maximum(1.e-12,gap.sum(-1,keepdims=True,dtype='d')),0,1)
def redistribute(gap,weights,target):
    # Every query has its own budget. Preserve it under different assignments.
    part=gap*weights
    diff=target.sum(-1,keepdims=True,dtype='d')-part.sum(-1,keepdims=True,dtype='d')
    slack=np.where(diff>0,gap-part,part)
    y=part+slack*(diff/np.maximum(slack.sum(-1,keepdims=True,dtype='d'),1.e-12))
    return np.clip(y,0,gap).astype('f')
def outputs(base,free,w,mid,late,ref,donor,seed=133):
    rng=np.random.default_rng(seed)
    gap=np.maximum(0,base-free)
    def align(a):
        return a*(np.median(free,axis=1,keepdims=True)/np.maximum(1.e-7,np.median(a,axis=1,keepdims=True)))
    def put(a):return np.minimum(gap,np.maximum(0,a-free))
    u=align(w)
    restore=put(u)
    rate=restore/np.maximum(1e-8,gap)
    assert donor.shape==gap.shape
    def joint(d):
        high=np.maximum(u-free,0)/np.maximum(u,1e-7)
        return restore*np.take_along_axis(high,d,axis=1)
    check=joint(donor)
    fake=rng.permuted(donor,axis=1)
    perm=redistribute(gap,rng.permuted(rate,axis=1),restore)
    out={'Restore':free+restore,'Mass':free+gap*share(gap,restore).astype('f'),
         'Shuffle':free+perm,'Middle':free+put(align(mid)),'Deep':free+put(align(late)),
         'RefOnly':free+put(align(ref)),'Unbounded':np.maximum(free,u),
         'Geo':np.sqrt(np.maximum(free*u,0)),'BothEnds':free+check,
         'FakeDonor':free+redistribute(gap,joint(fake)/np.maximum(1e-8,gap),check),
         'EdgeMass':free+gap*share(gap,check).astype('f')}
    for a,b in [('Mass','Restore'),('Shuffle','Restore'),('FakeDonor','BothEnds'),('EdgeMass','BothEnds')]:
        np.testing.assert_allclose(out[a].sum(1,dtype='d'),out[b].sum(1,dtype='d'),rtol=1e-6)
    return out
