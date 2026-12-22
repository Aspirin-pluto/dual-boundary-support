"""Backbone-matched controls. Only the secondary arms use the FP16 feature archive."""
import numpy as np,torch,os,json,hashlib
from pathlib import Path
from torch.nn.functional import normalize
from official import run,render,readout,patch_readout,digest
_STATE={}
def execute(src,c,root,out):
    weights=Path.home()/'kdd_dinov2_g_8d0d49f77fb8'
    assert digest(weights/'model.safetensors')=='c03832d44691e99b62ae28c4dfa2f134853a3614b3756c94f525109cce5a5051'
    for name,want in [('config.json','c4d9c0c15ec80cbc6dbbd5bd81086647c1ff95cb'),('preprocessor_config.json','ff5b47c2edcd1d3556d63c01a65d93b58b9efce1')]:
        b=(weights/name).read_bytes()
        assert hashlib.sha1(('blob %d'%len(b)).encode()+bytes(1)+b).hexdigest()==want
    grid,scores,report=run(src,c,weights,out)
    assert grid.shape==(5,64,48,48) and scores.shape==(5,64)
    _STATE.update(out=out,grid=grid,scores=scores,report=report)
def controls(q,r,side=48):
    dev=q.device;n=side**2;pos=torch.arange(n,device=dev)
    rr=pos//side;cc=pos%side
    near=((rr-rr[:,None]).abs()<=3)&((cc-cc[:,None]).abs()<=3)
    f=(rr//(side//2))*2+cc//(side//2)
    g=f.argsort(stable=True).reshape(4,-1)
    top=(q@r.T).topk(4,dim=-1).values
    direct=(1-top).clamp_min(0)
    b=direct.mean(-1)
    d=(1-q@q.transpose(-2,-1)).clamp_min(0).masked_fill(near,torch.inf)
    def mix(local):
        values=torch.cat([direct,local.topk(4,largest=False).values],-1)
        return values.topk(4,largest=False).values.mean(-1)
    v=b[:,g].sort(-1).values;half=v.shape[-1]//2
    med=.5*(v[...,half-1]+v[...,half])
    ids=(torch.arange(4,device=dev)[:,None]+torch.arange(1,4,device=dev))%4
    floor=b-med[:,ids].median(-1).values[:,f]
    w=mix(d);z=mix(torch.maximum(d,floor[:,None]))
    assert (z<=b+1e-6).all() and (w<=z+1e-6).all()
    return torch.stack((direct[...,0],b,w,z),1)
def variants(q,ref,base,free,layers,seed,t):
    grid=_STATE['grid'][t]
    sc=_STATE['scores'][t]
    h=render(grid,448)
    np.testing.assert_array_equal(readout(grid),sc)
    yield 'GiantPCA',h,sc
    yield 'GiantGrid',h,patch_readout(grid)
    yield 'Giant448',h,None
    report=_STATE['report']
    def bank(name,m):
        p=_STATE['out']/'cache'/name
        assert digest(p)==m['sha256']
        a=np.load(p,mmap_mode='r')
        assert a.shape[1:]==(48,48,1536) and list(a.shape)==m['shape']
        return a
    support=bank(str(t)+'.npy',report['references'][t]['cache'])
    test=bank('test.npy',report['queries'])
    def tensor(x):return normalize(torch.tensor(np.asarray(x),dtype=torch.float32,device=free.device),dim=-1)
    r=tensor(support).reshape(-1,1536)
    y=np.concatenate([controls(tensor(test[j:j+2]).reshape(-1,2304,1536),r).cpu().numpy() for j in range(0,64,2)])
    assert y.shape==(64,4,2304)
    for j,name in enumerate(['GiantNN','GiantDirect','GiantPool','GiantBlock']):
        z=y[:,j]
        scores=np.partition(z,-23,axis=1)[:,-23:].mean(1) if j==0 else None
        yield name,render(z.reshape(-1,48,48),448),scores
