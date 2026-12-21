from metrics11 import *
from functools import lru_cache
@lru_cache(None)
def selfref(c):
    with np.load(Path('grids',c+'.npz')) as g:return g['cal'][:,0].astype('d')
def common(z):
    mu=z.mean();sd=z.std()
    q1,q2,q3,q95=np.quantile(z,[.25,.5,.75,.95])
    return dict(variance=max(0.,1.-(sd/max(mu,1e-9))**2),
        robust=max(0.,1.-((q3-q1)/max(q2,1e-9))**2),
        quartile=min(1.,q1/max(q3-q1,1.e-9)),
        middle=float(q1>=(q3-q1)),tail=float(q2>=.5*q95))
def development(grp='first'):
    tabs=[]
    for (c,t),d,u in episodes11(grp):
        a=selfref(c)[t]
        ctx=common(a)
        q=d['vals']
        b=q[:,0];m=q[:,5]
        test=dict(old=b)
        for k,v in ctx.items():test[k]=b-v*m
        score,_=score_episode(test,u)
        tabs.append(score.assign(category=c,ref=t))
        if t%5==0:print(c,np.round(list(ctx.values()),2))
    z,g=reduce_stats(pd.concat(tabs))
    print(z.round(3));print(g.worst.unstack(0).round(2))
if __name__=='__main__':development()
