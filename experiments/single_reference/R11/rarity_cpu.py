"""Exploratory, score-only checks for asymmetric normal coverage and support size."""
from context_cpu import P, np, json, sha, far, I
arms=['Free','Rarity','RarityMass','Reverse','ReverseMass','Pool4','Borrow4','Ref4']

def four(d):
    return np.partition(d,3,axis=1)[:,:4]

def same(x):
    d=np.maximum(0,1-x@x.T)
    d[~far]=np.inf
    return d

def match_mass(f,z):
    return f*(z.sum(dtype='d')/f.sum(dtype='d'))

def score(x):
    radii=[same(r).min(1) for r in x[:5]]
    for q in x[5:]:
        other=four(same(q))
        lo=other.min(1)
        hi=other.mean(1)
        out=[]
        for r,rr in zip(x[:5],radii):
            d=np.maximum(0,1-q@r.T)
            j=d.argmin(1)
            nn=d[I,j]
            free=np.minimum(nn,lo)
            # Discount uniqueness when the normal match is better than its
            # own best non-local normal match. Use continuous bounded shrinkage.
            calibrated=np.minimum(lo,nn*np.minimum(1,2*nn/(nn+rr[j]+1e-8)))
            # If the matched normal patch is hard to represent in the query,
            # reduce the comparable part shared by all its matches.
            rev=np.minimum(lo,nn-.5*d.min(0)[j])
            bank=four(d)
            pooled=four(np.column_stack((bank,other))).mean(1)
            out.append([free,calibrated,match_mass(free,calibrated),rev,match_mass(free,rev),
                        pooled,np.minimum(nn,hi),np.minimum(lo,bank.mean(1))])
        yield out

if __name__=='__main__':
    folder=P('rarity')
    folder.mkdir(exist_ok=True)
    meta={}
    for c in P('COHORT.txt').read_text().split():
        src=P('cpu')/(c+'.npy')
        assert sha(src)==json.loads(P('cpu/seal.json').read_text())[c][0]
        maps=np.asarray(list(score(np.load(src))),dtype='f').transpose(1,2,0,3)
        assert maps.shape==(5,len(arms),64,1024) and np.isfinite(maps).all()
        np.testing.assert_allclose(maps[:,0],np.load(P('cpu')/(c+'.maps.npy'))[:,1],atol=3e-6)
        for i in [1,3]:
            np.testing.assert_allclose(maps[:,i].sum(-1,dtype='d'),maps[:,i+1].sum(-1,dtype='d'),atol=.0001)
        p=folder/(c+'.context.npy')
        np.save(p,maps)
        meta[c]=dict(input=sha(src),maps=sha(p),arms=arms)
        print('SEALED',c,flush=True)
    (folder/'context.json').write_text(json.dumps(meta,indent=1))
