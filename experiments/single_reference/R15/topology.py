"""Single-reference patch test. No image labels, no masks, no reference pooling."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
from pathlib import Path as P
import numpy as np,hashlib,json,time
from scipy.cluster.hierarchy import linkage,cophenet
from scipy.spatial.distance import squareform
from concurrent.futures import ProcessPoolExecutor
root=P(__file__).resolve().parent
data=root.parent/'R11'
dest=root/'pilot'
ids=np.arange(1024)
dr=abs(ids[:,None]//32-ids//32)
dc=abs(ids[:,None]%32-ids%32)
far=np.maximum(dr,dc)>2
u,v=np.where(np.triu(np.maximum(dr,dc)==1,1))
ix=u*1024-u*(u+1)//2+v-u-1
arms=['NN','Free','Saddle','Mass','Shuffle','Rewired','RewiredMass','Ends','FixedEdge']
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def saddle(a):
    # For an edge its height is the smaller endpoint. Single linkage on
    # complementary heights yields the exact widest-path score for all pairs.
    z=np.full((1024*1023)//2,4.,dtype='d')
    z[ix]=2.-np.minimum(a[u],a[v]).astype('d')
    y=squareform(2.-cophenet(linkage(z,method='single'))).astype('f')
    np.fill_diagonal(y,a)
    return y
def balance(gap,part,target):
    delta=target.sum(dtype='d')-part.sum(dtype='d')
    room=gap-part if delta>0 else part
    return np.clip(part+room*(delta/max(1e-12,room.sum(dtype='d'))),0,gap).astype('f')
def rules(a,d,perm):
    src=d.argmin(1)
    free=np.minimum(a,d[ids,src])
    gap=a-free
    def best(cost):return np.minimum(a,np.maximum(d,cost).min(1))
    h=saddle(a)
    fixed=np.minimum(a,np.maximum(free,h[ids,src]))
    pred=best(h)
    endpoints=best(np.minimum(a[:,None],a[None,:]))
    rev=perm.argsort()
    fake=best(saddle(a[perm])[rev][:,rev])
    add=pred-free
    flat=gap*(add.sum(dtype='d')/max(1.e-10,gap.sum(dtype='d')))
    shuffled=gap*(add/np.maximum(gap,1.e-8))[perm]
    assert (free<=pred+1e-6).all() and (pred<=fixed+1e-6).all() and (pred<=endpoints+1e-6).all()
    return np.array([a,free,pred,free+flat,free+balance(gap,shuffled,add),
                     fake,free+balance(gap,fake-free,add),endpoints,fixed],'f')
def make(c):
    start=time.monotonic()
    p=data/'cpu'/(c+'.npy')
    prior=data/'cpu'/(c+'.maps.npy')
    assert [sha(p),sha(prior)]==json.loads((data/'cpu/seal.json').read_text())[c]
    x=np.load(p)
    out=np.empty((5,len(arms),64,1024),'f')
    for i,q in enumerate(x[5:]):
        d=1-q@q.T
        d[~far]=np.inf
        perm=np.random.default_rng(20261222+i).permutation(1024)
        for t,r in enumerate(x[:5]):
            a=np.maximum(0,1-q@r.T).min(1)
            out[t,:,i]=rules(a,d,perm)
    np.testing.assert_allclose(out[:,:2],np.load(prior)[:,:2],atol=4e-6)
    for j in (3,4,6):np.testing.assert_allclose(out[:,j].sum(-1,dtype='d'),out[:,2].sum(-1,dtype='d'),atol=.0001,rtol=0)
    f=dest/(c+'.npy')
    np.save(f,out)
    sec=time.monotonic()-start
    print('sealed',c,round(sec,2),'seconds',flush=True)
    return dict(sha=sha(f),features=sha(p),arms=arms,secs=sec)
def verify():
    a=np.random.default_rng(43).uniform(size=1024).astype('f')
    h=saddle(a)
    np.testing.assert_allclose(h[u,v],np.minimum(a[u],a[v]),atol=1e-6)
    # Exhaustive connectivity checks on five superlevel sets.
    from scipy.ndimage import label
    for cutoff in [.1,.3,.5,.7,.9]:
        ids,_=label(a.reshape(32,32)>=cutoff,np.ones((3,3)))
        z=ids.ravel()
        assert np.array_equal(h>=cutoff,(z[:,None]==z[None,:])&(z[:,None]>0))
    print('Connectivity check passed',flush=True)
if __name__=='__main__':
    verify()
    dest.mkdir(exist_ok=True)
    cats=(data/'COHORT.txt').read_text().split()
    with ProcessPoolExecutor(4) as pool:info=dict(zip(cats,pool.map(make,cats)))
    (dest/'sealed.json').write_text(json.dumps(info,indent=1))
