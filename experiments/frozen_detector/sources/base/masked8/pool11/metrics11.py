import numpy as np,pandas as pd, os
from pathlib import Path
from reuse import TMP11,ROOT11,old
def episodes11(group):
    ob=old(group)
    for (c,t),q in ob.groupby(['category','ref']):
        f=TMP11/group/(c+'_'+str(t)+'.npz')
        d=np.load(f)
        u=q.sort_values('view').reset_index(drop=True)
        assert np.array_equal(u.view,np.arange(len(u))) and np.array_equal(u.score,d['vals'][:,0])
        yield (c,t),d,u
        d.close()
def score_episode(scores,q):
    y=q.bad.to_numpy()
    pos=q[y].copy()
    x=np.stack(list(scores.values()),1).astype('d')
    assert len(x)==len(q) and np.isfinite(x).all()
    # Per-positive share of all same-condition negatives outranked.
    comp=x[y,None,:]-x[~y][None,:,:]
    auc=100*((comp>0)+.5*(comp==0)).mean(1)
    a=pd.DataFrame(auc,columns=list(scores))
    h=(pos.small.values)&(pos.overlap.values>0)
    z=a[h].groupby(pos.scene.to_numpy()[h]).mean().mean(0)
    return pd.DataFrame(dict(all=a.mean(),located=z,small=a[pos.small.to_numpy()].mean(),hits=h.sum(),
                         low=((a[h]<=50).sum(0)),observed=len(a))).rename_axis('method').reset_index(),auc
def reduce_stats(tab):
    g=tab.groupby(['method','category']).agg(avg=('all','mean'),worst=('all','min'),small=('small','mean'),
                                  located=('located','mean'),low=('low','sum'),lowhit=('located','min'))
    v=g.groupby(level='method').mean()
    v['low']=g.groupby(level='method').low.sum()
    return v,g
def explore(fn,group='first'):
    result=[]
    for (c,t),d,u in episodes11(group):
        scores=fn(d)
        stats,rank=score_episode(scores,u)
        result.append(stats.assign(category=c,ref=t))
    return reduce_stats(pd.concat(result))
