"""Label-free residual orientation and conditional randomization on development products."""
from context_cpu import P, np, sha, far, json, I
arms=['NN','Free','RawCos','CenterCos','CenterMass','Opposite','CenterPerm']+['Shuffle'+str(i) for i in range(5)]
def dot(a,b):return np.einsum('ij,ij->i',a,b)
def cosine(a,b):
    return np.clip(dot(a,b)/np.sqrt(np.maximum(dot(a,a)*dot(b,b),1e-15)),-1,1)

def redistribute(budget,amount,blocks,rng):
    # Shuffle discount shares among patches with similar base costs. Restore
    # each bin's exact sum, while keeping each patch in its admissible interval.
    cap=budget[blocks].astype('d')
    x=amount[blocks].astype('d')
    share=np.divide(x,cap,out=np.zeros_like(cap),where=cap>0)
    alt=cap*rng.permuted(share,axis=1)
    target=x.sum(1,keepdims=True)
    diff=target-alt.sum(1,keepdims=True)
    slack=np.where(diff>0,cap-alt,alt)
    alt+=slack*diff/np.maximum(slack.sum(1,keepdims=True),1e-12)
    assert np.allclose(alt.sum(1,keepdims=True),target,atol=1e-6)
    y=np.empty_like(budget)
    y[blocks]=alt
    return y

def compute(c,rng):
    src=P('cpu')/(c+'.npy')
    assert sha(src)==json.loads(P('cpu/seal.json').read_text())[c][0]
    x=np.load(src)
    maps=np.empty((5,len(arms),64,1024),dtype='f')
    donors=[];risk=[]
    for i,q in enumerate(x[5:]):
        d=np.maximum(0,1-q@q.T)
        d[~far]=np.inf
        j=d.argmin(1)
        donors.append(j.astype('i2'))
        for t,r in enumerate(x[:5]):
            a=np.maximum(0,1-q@r.T)
            k=a.argmin(1)
            nn=a[I,k]
            gap=np.maximum(nn-d[I,j],0)
            free=nn-gap
            z=q-r[k]
            common=(z.sum(0)-z-z[j])/1022
            raw=cosine(z,z[j])
            center=cosine(z-common,z[j]-common)
            risk.append(center)
            saved=gap*np.maximum(center,0)
            mass=gap*(saved.sum()/max(gap.sum(),1e-8))
            by_gap=np.argsort(gap,kind='stable').reshape(32,32)
            by_nn=np.argsort(nn,kind='stable').reshape(32,32)
            place=redistribute(gap,saved,by_gap,rng)
            nulls=[nn-redistribute(nn,gap,by_nn,rng) for _ in range(5)]
            maps[t,:,i]=np.stack([nn,free,free+gap*np.maximum(raw,0),free+saved,
                                  free+mass,free+gap*np.maximum(-center,0),free+place,*nulls])
    assert np.isfinite(maps).all() and maps.min()>-1e-6
    np.testing.assert_allclose(maps[:,:2],np.load(P('cpu')/(c+'.maps.npy'))[:,:2],atol=3e-6)
    for idx in [4,6,7,8,9,10,11]:
        z=maps[:,idx]
        assert (z<=maps[:,0]+1e-6).all()
        np.testing.assert_allclose(z.sum(-1,dtype='d'),maps[:,3 if idx<7 else 1].sum(-1,dtype='d'),atol=.0001)
    dst=P('direction')/(c+'.context.npy')
    edge=P('direction')/(c+'.edge.npz')
    np.save(dst,maps)
    np.savez(edge,j=donors,cos=np.array(risk).reshape(64,5,-1).transpose(1,0,2))
    print('SEALED',c,flush=True)
    return dict(input=sha(src),maps=sha(dst),edge=sha(edge),arms=arms)

if __name__=='__main__':
    P('direction').mkdir(exist_ok=True)
    rng=np.random.default_rng(20261221)
    result={c:compute(c,rng) for c in P('COHORT.txt').read_text().split()}
    P('direction/context.json').write_text(json.dumps(result,indent=1))
