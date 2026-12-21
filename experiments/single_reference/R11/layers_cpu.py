"""Compare matching across two depths with matching separately at each depth."""
from context_cpu import P,np,sha,far,json
import time
arms=['Mid','Late','LateNN4','Average','SeparateNN4','Shared','SharedNN4','LateAnchor','MidAnchor','SharedMass']
def first(d):
    return np.partition(d,3,axis=1)[:,:4]
def same(x):
    d=np.maximum(0,1-x@x.T)
    d[~far]=np.inf
    return d
def mix(a,b):
    return first(np.column_stack((a,b))).mean(1)
def compute(c):
    p=P('cpu')/(c+'.npy')
    q=P('late')/(c+'.npy')
    for _ in range(300):
        if q.exists():break
        time.sleep(2)
    if P.cwd().name!='confirm':assert sha(p)==json.loads(P('cpu/seal.json').read_text())[c][0]
    x,y=np.load(p),np.load(q)
    assert x.shape==y.shape==(69,1024,384)
    scale=[np.median(first(same(r)).mean(1))/max(1e-7,np.median(first(same(h)).mean(1))) for r,h in zip(x[:5],y[:5])]
    maps=np.empty((5,len(arms),64,1024),'f')
    for i,(a,b) in enumerate(zip(x[5:],y[5:])):
        l=same(a);m=same(b)
        u=first(l);v=first(m)
        for t,(r,h,k) in enumerate(zip(x[:5],y[:5],scale)):
            d=np.maximum(0,1-a@r.T)
            e=np.maximum(0,1-b@h.T)
            f=first(d);g=first(e)
            mid=mix(f,u);late=mix(g,v)
            nn=(f.mean(1)+k*g.mean(1))*.5
            avg=(mid+k*late)*.5
            z=first((d+k*e)*.5)
            shared=mix(z,first((l+k*m)*.5))
            snn=z.mean(1)
            # Constrain query donors jointly at the two depths. Compare an
            # equivalent aggregate discount on the separate-depth score.
            assert (avg<=shared+2e-6).all() and (shared<=snn+2e-6).all()
            mass=snn-(snn-avg)*((snn-shared).sum()/max(1e-8,(snn-avg).sum()))
            maps[t,:,i]=np.stack([mid,late,g.mean(1),avg,nn,shared,snn,
                                  (mid+k*g.mean(1))*.5,(f.mean(1)+k*late)*.5,mass])
    assert np.isfinite(maps).all()
    if P.cwd().name!='confirm':
        np.testing.assert_allclose(maps[:,0],np.load(P('pool')/(c+'.context.npy'))[:,7],atol=3e-6)
    np.testing.assert_allclose(maps[:,5].sum(-1,dtype='d'),maps[:,9].sum(-1,dtype='d'),atol=.0001)
    f=P('layers')/(c+'.context.npy')
    np.save(f,maps)
    print('SEALED',c,flush=True)
    return dict(input=[sha(p),sha(q)],maps=sha(f),arms=arms,scale=list(map(float,scale)))
if __name__=='__main__':
    P('layers').mkdir(exist_ok=True)
    result={c:compute(c) for c in P('COHORT.txt').read_text().split()}
    P('layers/context.json').write_text(json.dumps(result,indent=1))
