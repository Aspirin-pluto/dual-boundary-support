"""Test compatibility of evidence at one matched location vs unrelated minima."""
import os,sys,hashlib,json
os.environ.update(OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',OMP_NUM_THREADS='4')
from pathlib import Path as P
import numpy as np
os.chdir(P(__file__).resolve().parent)
I=np.arange(1024);far=np.maximum(abs(I[:,None]//32-I//32),abs(I[:,None]%32-I%32))>2
arms=['Free','Self','Local','LocalNN','Independent','Joint','JointNN','Anchored']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def innovation(x):
    y=x.reshape(-1,32,32,384)
    s=np.zeros_like(y);n=np.zeros((1,32,32,1),'f')
    for i in (-1,0,1):
        for j in (-1,0,1):
            if i==0 and j==0:continue
            a=slice(max(i,0),min(32,32+i));b=slice(max(j,0),min(32,32+j))
            h=slice(max(-i,0),min(32,32-i));w=slice(max(-j,0),min(32,32-j))
            s[:,a,b]+=y[:,h,w];n[:,a,b]+=1
    z=(y-s/n).reshape(x.shape)
    return z
def dist(x,y):
    return np.maximum(0,.5*(np.einsum('ij,ij->i',x,x)[:,None]+np.einsum('ij,ij->i',y,y))-x@y.T)
def self_dist(x):
    d=dist(x,x);d[~far]=np.inf
    return d
def compute(c,folder):
    p=folder/(c+'.npy');x=np.load(p)
    assert x.shape==(69,1024,384)
    z=innovation(x)
    scale=[np.median(self_dist(a).min(1))/max(1e-8,np.median(self_dist(b).min(1))) for a,b in zip(x[:5],z[:5])]
    maps=np.zeros((5,len(arms),64,1024),'f')
    for i,(q,k) in enumerate(zip(x[5:],z[5:])):
        dq=self_dist(q);dk=self_dist(k)
        selfonly=dq.min(1)
        for t,(r,h,w) in enumerate(zip(x[:5],z[:5],scale)):
            a=dist(q,r);b=w*dist(k,h)
            free=np.minimum(a.min(1),selfonly)
            local_nn=b.min(1);local=np.minimum(local_nn,w*dk.min(1))
            both=(a+b).min(1)
            other=(dq+w*dk).min(1)
            joint=np.minimum(both,other)
            # Borrow appearance only if the normal image can still account for local contrast.
            anchored=np.minimum(both,np.maximum(other,local_nn+selfonly))
            assert (joint<=anchored+1e-6).all() and (joint>=free+local-1e-5).all()
            maps[t,:,i]=np.stack([free,selfonly,local,local_nn,free+local,joint,both,anchored])
    assert np.isfinite(maps).all()
    if (folder/(c+'.maps.npy')).exists():
        np.testing.assert_allclose(maps[:,0],np.load(folder/(c+'.maps.npy'))[:,1],atol=3e-6)
    dst=folder/(c+'.context.npy');np.save(dst,maps)
    print('PASS',c,flush=True)
    return dict(input=sha(p),maps=sha(dst),scales=list(map(float,scale)),arms=arms)
if __name__=='__main__':
    folder=P(sys.argv[1] if len(sys.argv)>1 else 'cpu')
    cats=P('COHORT.txt').read_text().split() if folder.name=='cpu' else (folder/'cats.txt').read_text().split()
    result={c:compute(c,folder) for c in cats}
    (folder/'context.json').write_text(json.dumps(result,indent=1))
