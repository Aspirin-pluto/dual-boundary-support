"""Cross-fitted predictor on complementary channel groups. No labels or cohort statistics."""
import numpy as np
import torch
from torch.nn.functional import normalize
from names import EXTRA
def order(device,random=False):
    p=torch.arange(1024)
    g=2*(p//512)+(p%32)//16
    if random:g=g[torch.randperm(1024,generator=torch.Generator().manual_seed(4401))]
    return g.argsort(stable=True).reshape(4,256).to(device)
def ridge(x,y,v):
    # Last two axes are observations and channels. Different images are never pooled.
    mx=x.mean(-2,keepdim=True);my=y.mean(-2,keepdim=True)
    x=x-mx;y=y-my
    gram=x.transpose(-2,-1)@x
    diag=gram.diagonal(dim1=-1,dim2=-2)
    penalty=diag.mean(-1,keepdim=True).clamp_min(1e-6)
    diag.add_(penalty)
    chol=torch.linalg.cholesky(gram)
    coeff=torch.cholesky_solve(x.transpose(-2,-1)@y,chol)
    return my+(v-mx)@coeff
def sq(y):return y.square().sum(-1)
def fit(x,y,idx,more):
    pred={};out=[]
    for t in range(4):
        dst=idx[t]
        src=idx[[s for s in range(4) if s!=t]].flatten()
        a,b=x[:,src],y[:,src];v=x[:,dst];w=y[:,dst]
        result={'CrossPredict':sq(w-ridge(a,b,v))}
        if more:
            result['Offset']=sq(w-b.mean(1,keepdim=True))
            result['OwnBlock']=sq(w-ridge(v,w,v))
            p=torch.randperm(len(src),generator=torch.Generator().manual_seed(4402+t)).to(v.device)
            result['PermuteTarget']=sq(w-ridge(a,b[:,p],v))
        for k,z in result.items():
            if k not in pred:pred[k]=torch.empty(x.shape[:2],device=x.device,dtype=x.dtype)
            pred[k][:,dst]=z
    return pred
def match(x,r):
    return (x@r.T).topk(4,dim=-1,sorted=True).indices
def grids(q,ref):
    device=q.device
    a,b=order(device),order(device,True)
    r=normalize(ref,dim=-1);u=normalize(q,dim=-1)
    j=match(u,r);s={'FullMatch':2*sq(u-r[j].mean(2))}
    for h in [0,1]:
        x=normalize(q[:,:,h::2],dim=-1);y=normalize(q[:,:,1-h::2],dim=-1)
        ra=normalize(ref[:,h::2],dim=-1);rb=normalize(ref[:,1-h::2],dim=-1)
        ids=match(x,ra)
        x=x-ra[ids].mean(2);y=y-rb[ids].mean(2)
        z=fit(x,y,a,True)
        z['RandomBlock']=fit(x,y,b,False)['CrossPredict']
        z['SplitMatch']=sq(y)
        for k,v in z.items():s[k]=s.get(k,0)+v
    return {k:v*.5 for k,v in s.items()}
def variants(q,ref,base,free,layers,seed):
    from native_tools import score448
    device=free.device;buf={}
    r=torch.tensor(np.asarray(ref),device=device).reshape(-1,1024)
    for start in range(0,len(q),4):
        x=torch.tensor(np.asarray(q[start:start+4]),device=device).reshape(-1,1024,1024)
        for k,h in grids(x,r).items():buf.setdefault(k,[]).append(h.cpu().numpy())
    for k in EXTRA[:7]:
        z=np.concatenate(buf[k])
        assert np.isfinite(z).all()
        image=score448(z.reshape(-1,32,32)).reshape(-1,448,448)
        raw=np.partition(image.reshape(len(q),-1),-2007,axis=1)[:,-2007:].mean(1)
        adjusted=np.maximum(0,raw-np.median(z,axis=1))
        yield k,image,adjusted
        if k=='CrossPredict':
            yield 'CrossRaw',image,raw
            pooled=layers[0].flatten(1).topk(2007).values.mean(1).cpu().numpy()
            yield 'CrossBoth',image,np.sqrt(adjusted*pooled)
