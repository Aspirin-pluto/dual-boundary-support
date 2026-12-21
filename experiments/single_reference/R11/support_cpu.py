"""Test whether nearby donors duplicate evidence for a single shared defect."""
from context_cpu import P,np,sha,far,json,I
from pool_cpu import nearest
arms=['NN4','Pool4','Distinct','DistinctMass','Omit','OmitMass','Farther','Backup','TwoRegions']
wide=np.maximum(abs(I[:,None]//32-I//32),abs(I[:,None]%32-I%32))>5
def mix(a,b):
    return np.partition(np.column_stack((a,b)),3,axis=1)[:,:4].mean(1)
def match(nn,free,target):
    gap=nn-free
    gain=(nn-target).sum(dtype='d')
    scale=gain/max(gap.sum(dtype='d'),1e-8)
    assert -.001<=scale<=1.001
    return nn-gap*scale
def compute(c):
    src=P('cpu')/(c+'.npy')
    assert sha(src)==json.loads(P('cpu/seal.json').read_text())[c][0]
    x=np.load(src)
    maps=np.empty((5,len(arms),64,1024),'f')
    for i,q in enumerate(x[5:]):
        d=np.maximum(0,1-q@q.T)
        d[~far]=np.inf
        b=nearest(d)[:,:4]
        farther=nearest(np.where(wide,d,np.float32(np.inf)))[:,:4]
        independent=[]
        for n in range(4):
            j=d.argmin(1)
            independent.append(d[I,j])
            d[~far[j]]=np.inf
            if not n:omit=nearest(d)[:,:4]
        independent=np.column_stack(independent)
        for t,r in enumerate(x[:5]):
            a=nearest(np.maximum(0,1-q@r.T))[:,:4]
            nn=a.mean(1);pool=mix(a,b)
            distinct=mix(a,independent)
            leave=mix(a,omit)
            backup=np.minimum(a[:,0],independent[:,1])
            both=np.minimum(a[:,0],independent[:,:2].mean(1))
            maps[t,:,i]=np.stack([nn,pool,distinct,match(nn,pool,distinct),leave,match(nn,pool,leave),
                                   mix(a,farther),backup,both])
    assert np.isfinite(maps).all()
    np.testing.assert_allclose(maps[:,:2],np.load(P('pool')/(c+'.context.npy'))[:,[2,7]],atol=3e-6)
    for idx in (2,4):
        np.testing.assert_allclose(maps[:,idx].sum(-1,dtype='d'),maps[:,idx+1].sum(-1,dtype='d'),atol=.0001)
    p=P('support')/(c+'.context.npy')
    np.save(p,maps)
    print('SEALED',c,flush=True)
    return dict(input=sha(src),maps=sha(p),arms=arms)
if __name__=='__main__':
    P('support').mkdir(exist_ok=True)
    result={c:compute(c) for c in P('COHORT.txt').read_text().split()}
    P('support/context.json').write_text(json.dumps(result,indent=1))
