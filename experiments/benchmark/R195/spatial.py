"""Reference-only distances and cross-fitted spatial correction from R19, R28 and R57."""
import numpy as np

idx=np.arange(1024)
near=np.maximum(abs(idx[:,None]//32-idx//32),abs(idx[:,None]%32-idx%32))<=2
def four(d):return np.partition(d,3,axis=1)[:,:4]
def same(q):
    d=np.maximum(0,1-q@q.T)
    d[near]=np.inf
    return d
quad=(idx//32//16)*2+(idx%32//16)
perm=np.random.default_rng(2801).permutation(quad)
Q=np.argsort(quad,kind='stable').reshape(4,-1)
R=np.argsort(perm,kind='stable').reshape(4,-1)
others=np.array([[j for j in range(4) if j!=i] for i in range(4)])
def centers(b):
    med=np.median(b[Q],1)
    block=np.median(med[others],1)[quad]
    flat=np.median(b[Q[others]].reshape(4,-1),1)[quad]
    random=np.median(np.median(b[R],1)[others],1)[perm]
    return block,flat,np.median(med),random
def correction(q,ref,js,delta,folds):
    off=.5*np.einsum('ij,ij->i',delta,delta)[folds]-np.einsum('ij,ij->i',q,delta[folds])
    return off[:,None]+(ref@delta.T)[js,folds[:,None]]
def layer(x,i,full=False):
    q=x[i+5];loc=same(q);rows=[]
    sel=np.argpartition(loc,31,axis=1)[:,:32]
    plain=loc[idx[:,None],sel]
    bound=plain.max(1)
    direct_local=four(plain)
    for ref in x[:5]:
        d=np.maximum(0,1-q@ref.T)
        js=np.argpartition(d,3,axis=1)[:,:4]
        direct=d[idx[:,None],js];b=direct.mean(1)
        def via(cost):
            if full:return four(np.column_stack((direct,np.maximum(loc,cost)))).mean(1)
            best=four(np.column_stack((direct,np.maximum(plain,cost[sel]))))
            check=best.max(1)>bound
            if check.any():
                best[check]=four(np.column_stack((direct[check],np.maximum(loc[check],cost))))
            return best.mean(1)
        def pool(z):return four(np.column_stack((direct_local,np.maximum(0,direct+z)))).mean(1)
        e=q-ref[js].mean(axis=1)
        adj=correction(q,ref,js,e[Q].mean(1)[others].mean(1),quad)
        rand=correction(q,ref,js,e[R].mean(1)[others].mean(1),perm)
        inside=correction(q,ref,js,e.mean(0,keepdims=True),np.zeros_like(quad))
        cost=np.maximum(0,direct+adj).mean(1)
        costs=[via(b-a) for a in centers(b)]
        if full:
            ext=e[Q].mean(axis=1)[others].mean(axis=1)[quad]
            exact=.5*((q[:,None,:]-ref[js]-ext[:,None,:])**2).sum(2)
            np.testing.assert_allclose(exact,direct+adj,atol=3e-6,rtol=1.e-5)
        rows.append([b,pool(0),via(b-np.median(b)),*costs,
                pool(adj),cost,pool(inside),pool(rand),via(cost)])
    return np.array(rows)
def replay(x,i):
    q=x[i+5];dist=same(q)
    hit=np.argpartition(dist,31,axis=1)[:,:32]
    raw=dist[idx[:,None],hit]
    cutoff=raw.max(1)
    ans=[]
    for ref in x[:5]:
        direct=four(np.maximum(0,1-q@ref.T))
        base=direct.mean(1)
        floor=base-centers(base)[0]
        best=four(np.column_stack([direct,np.maximum(raw,floor[hit])]))
        fix=best.max(1)>cutoff
        if fix.any():
            best[fix]=four(np.column_stack([direct[fix],np.maximum(dist[fix],floor)]))
        ans.append(best.mean(1))
    return np.stack(ans)
