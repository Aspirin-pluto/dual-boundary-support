"""A posteriori upper certificate on AUROC gain under monotone scalar correction."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

def match(graph):
    nr,nc=graph.shape
    if not nr or not nc:return np.empty((0,2),int),np.zeros(nr,bool),np.zeros(nc,bool)
    j=maximum_bipartite_matching(csr_matrix(graph),perm_type='column')
    assert j.shape==(nr,)
    hits=np.flatnonzero(j>=0)
    pairs=np.c_[hits,j[hits]]
    assert len(np.unique(j[hits]))==len(hits) and graph[hits,j[hits]].all()
    # Konig certificate via alternating paths.
    left=j<0
    right=np.zeros(nc,bool)
    while True:
        add=graph[left].any(0)&~right
        if not add.any():break
        right|=add
        left[hits]|=right[j[hits]]
    assert not graph[np.ix_(left,~right)].any()
    assert (~left).sum()+right.sum()==len(hits)
    return pairs,~left,right

def win(s,y):
    u=s[y,None];v=s[None,~y]
    return (u>v)+.5*(u==v)
def diagnose(b,raw,y,tol=1.e-11):
    assert np.isfinite(b).all() and np.isfinite(raw).all() and b.min()>0
    assert np.min(raw/b)>=1.-1.e-6
    f=np.maximum(b,raw)
    x=np.log(f/b)
    assert np.isfinite(x).all()
    p,n=np.where(np.ones((y.sum(),(~y).sum()),bool))
    p=np.flatnonzero(y)[p];n=np.flatnonzero(~y)[n]
    orig=win(b,y)
    changed=win(f,y)
    assert np.array_equal(changed,win(raw,y))
    oracle=(f[p]>b[n])+.5*(f[p]==b[n])
    margin=np.log(b[n]/b[p])
    err=b[p]<b[n];positive=b[p]>b[n]
    tied=(~(err|positive)).sum()
    loss=np.flatnonzero(positive & (x[n]>x[p]) & (x[n]>-margin+tol))
    l0=x[p[loss]];l1=x[n[loss]];e=-margin[loss]
    facts=dict(pairs=p.size,errors=p.size-orig.sum(),tied=tied,actual=changed.sum()-orig.sum(),
               oracle=oracle.sum()-orig.sum(),full_fixed=np.maximum(changed-orig,0).sum(),full_lost=np.maximum(orig-changed,0).sum(),
               numerical_clip=(raw<b).sum())
    mats={}
    for title in ('monotone','lipschitz'):
        slope=title=='lipschitz'
        cap=(x[p]-x[n] if slope else x[p])
        ok=np.flatnonzero(err & (x[p]>x[n]) & (cap>=margin-tol))
        a=x[n[ok]][:,None];u=x[p[ok]][:,None];gap=margin[ok][:,None]
        overlap=np.maximum(0,np.minimum(u,l1)-np.maximum(a,l0))
        if slope:
            edges=gap-((u-a)-overlap)>e+tol
        else:
            edges=(l0<=a)&(l1>=u)&(gap>e+tol)
        matching,left,right=match(edges)
        # Re-evaluate every forced implication with explicit interval arithmetic.
        for v,w in matching:
            i,h=ok[v],loss[w]
            s,t=x[n[i]],x[p[i]];r,z=x[p[h]],x[n[h]]
            outside=max(0,min(r,t)-s)+max(0,t-max(z,s))
            assert margin[i]-(outside if slope else 0)>-margin[h]+tol*.9
            assert slope or (r<=s and z>=t)
        upper=len(ok)+.5*tied-len(matching)
        assert upper>=max(facts['actual'],0)
        for k,v in [('potential',len(ok)),('matched',len(matching)),('bound',upper),('edges',int(edges.sum()))]:
            facts[f'{title}_{k}']=v
        mats[title]=(ok,loss,matching,left,right)
    return facts,mats
