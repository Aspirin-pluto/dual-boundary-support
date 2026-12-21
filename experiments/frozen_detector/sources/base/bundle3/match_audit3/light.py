"""Audit the actual new peer rather than assuming it is Joint's old peer.

Only evaluate after predictions have been saved. Never return audit data to a
predictor. ctx should be mechanism.load_context(root, category).
"""
import numpy as np

def _arr(x,shape,name):
    x=np.asarray(x)
    if x.shape!=shape:raise ValueError(f'{name}: expected {shape}, received {x.shape}')
    if not np.isfinite(x).all():raise ValueError(f'{name}: nonfinite data')
    return x

def _change(old,new):
    if old==0.:return float('nan')
    return 100.*(new-old)/old

def actual_same(ctx,index):
    """Return True if recipient and supplied peer touch a shared native region.
    A -1 pointer means abstention. The caller checks that its score is not lower.
    """
    if ctx.touch is None or ctx.native_regions is None:
        raise ValueError('Full evaluation context required: call mechanism.load_context')
    shape=ctx.U.shape
    raw=_arr(index,shape,'index')
    if raw.dtype.kind not in 'iu' or raw.min() < -1 or raw.max()>=1024:
        raise ValueError('Expected integer per-image flattened donor ids in -1..1023')
    n=len(raw)
    idx=raw.reshape(n,1024).astype(np.int32,copy=False)
    touch=ctx.touch.reshape(n,1024)
    same=np.zeros_like(touch)
    for k,patches in ctx.native_regions:
        same[k,patches]|=np.isin(idx[k,patches],patches)
    same &= touch & np.take_along_axis(touch,idx.clip(min=0),axis=1) & (idx>=0)
    return same.reshape(shape)

def audit(ctx,trial,C,S,index):
    """One flat record per reference-method. Input U is already in ctx.
    C and S are final scores in the same units, at 32x32 resolution before
    spatial postprocessing. index is the actual winning peer, not the shortlist.
    New and old suppression are positive parts. A score raised above C is treated
    as full cancellation; deeper suppressions can make recovery negative.
    """
    shape=ctx.U.shape
    c=_arr(C,shape,'C').astype(np.float64,copy=False)
    s=_arr(S,shape,'S').astype(np.float64,copy=False)
    new_same=actual_same(ctx,index)
    idx=np.asarray(index)
    if np.any((c>s)&(idx<0)):
        raise ValueError('A lowered score requires an actual donor pointer')
    pos=np.arange(1024,dtype=np.int64).reshape(1,32,32)
    if np.any((c>s)&(idx==pos)):
        raise ValueError('A lowered score points to its own centre')
    before=np.maximum(c-ctx.U,0.)
    after=np.maximum(c-s,0.)
    old=(before>0)&ctx.same
    new=(after>0)&new_same
    a=float(before[old].sum())
    b=float(after[old].sum())
    actual=float(after[new].sum())
    rec=dict(dataset=ctx.dataset,category=ctx.category,trial=int(trial),
             same_old_mass=a, same_fixed_mass=b, same_recovery_pct=-_change(a,b),
             actual_same_mass=actual, actual_same_reduction_pct=-_change(a,actual),
             introduced_same_mass=float(after[new&~old].sum()),
             same_old_n=int(old.sum()),actual_same_n=int(new.sum()))
    # Freeze the normal comparisons on the old source and target. Include
    # positions newly lowered by S. The two sets overlap and are not additive.
    clean=ctx.clean&ctx.peer_clean
    normal=~ctx.touch.any((1,2))
    for label,mask in [('clean',clean),('normal',normal)]:
        old_mass=float(before[mask].sum())
        new_mass=float(after[mask].sum())
        rec[label+'_old_mass']=old_mass
        rec[label+'_new_mass']=new_mass
        rec[label+'_change_pct']=_change(old_mass,new_mass)
    return rec
