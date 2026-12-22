"""ANoCo on cached DINOv2-L. Equations 1, 2, 9, 10 in Seo et al., CVPR 2026."""
import numpy as np
import torch
from names import EXTRA
LAMBDA=1.0
CHUNK=1024

def unit(x):
    n=x.norm(dim=1,keepdim=True)
    return x/n.clamp_min(1e-12),n

def prefix(sim,anchor_sim,threshold):
    """Exact longest passing prefix in (-cosine, reference index) order.

    All points before the first failing point, including equal scores with
    earlier indices, form the retained prefix. If every point passes, the
    sentinel -inf keeps them all. No cap on the number of neighbors.
    """
    fail=sim.masked_fill(anchor_sim>threshold,-torch.inf)
    cutoff,pos=fail.max(1,keepdim=True)
    cols=torch.arange(sim.shape[1],device=sim.device)[None,:]
    return (sim>cutoff)|((sim==cutoff)&(cols<pos))

def graph(q,ref,runit,rnorm):
    qunit,qnorm=unit(q)
    sim=(qunit @ runit.T).clamp_(-1.,1.)
    best,anchor=sim.max(1)
    aa=(runit[anchor] @ runit.T).clamp_(-1.,1.)
    aa.scatter_(1,anchor[:,None],1.)
    selected=prefix(sim,aa,best[:,None])
    unscaled=sim.masked_fill(~selected,0.)
    weight=unscaled*2*qnorm*rnorm.T/(qnorm+rnorm.T).clamp_min(1e-12)
    return weight,unscaled,sim,best,anchor,qnorm,selected

def solve(q,weighted,degree,reg=LAMBDA):
    return (reg*q+weighted)/(reg+degree)

def terms(q,aligned):
    # Eq. 10. Use half the squared normalized difference to avoid cancellation.
    l2=(q-aligned).square().sum(1)
    angle=.5*(unit(q)[0]-unit(aligned)[0]).square().sum(1)
    return l2*angle,l2,angle

def chunk(q,ref,runit,rnorm):
    w,v,sim,best,anchor,n,keep=graph(q,ref,runit,rnorm)
    degree=w.sum(1,keepdim=True)
    weighted=w@ref
    main,l2,ang=terms(q,solve(q,weighted,degree))
    z={'ANoCo':main,'ANoCoL2':l2,'ANoCoCos':ang,
       'ANoCoReg10':terms(q,solve(q,weighted,degree,10.))[0]}
    dv=v.sum(1,keepdim=True)
    z['ANoCoNoNorm']=terms(q,solve(q,v@ref,dv))[0]
    # Fixed 4 and fixed 1 are retrieval controls. Match the same magnitude weights.
    def fixed(scores,ids):
        a=rnorm[:,0][ids]
        wt=scores*2*n*a/(n+a).clamp_min(1e-12)
        d=wt.sum(1,keepdim=True)
        y=solve(q,(wt[:,:,None]*ref[ids]).sum(1),d)
        return terms(q,y)[0],d
    z['ANoCoAnchor'],da=fixed(best[:,None],anchor[:,None])
    z['ANoCoFixed4'],df=fixed(*sim.topk(4,dim=1,largest=True,sorted=True))
    return z,keep.sum(1),torch.stack([degree.min(),dv.min(),da.min(),df.min()]).amin(),(v<0).sum()

def evaluate(q,ref,view_size=1024,batch=CHUNK):
    """One reference, arbitrary independent query rows. Inputs are raw, not unit vectors."""
    ru,rn=unit(ref)
    assert rn.min()>0 and q.norm(dim=1).min()>0 and 0<view_size<=len(ref)
    out={};counts=[];minimum=[];negative=[]
    for x in q.split(batch):
        rows,size,m,neg=chunk(x,ref,ru,rn)
        w,_,_,_,_,_,_=graph(x,ref[:view_size],ru[:view_size],rn[:view_size])
        d=w.sum(1,keepdim=True)
        rows['ANoCoView1']=terms(x,solve(x,w@ref[:view_size],d))[0]
        minimum.append(torch.minimum(m,d.min()))
        counts.append(size);negative.append(neg+(w<0).sum())
        for key,v in rows.items():out.setdefault(key,[]).append(v)
    assert torch.stack(minimum).amin()>-LAMBDA, 'Nonpositive Hessian in a variant'
    return {k:torch.cat(v) for k,v in out.items()},torch.cat(counts),torch.stack(negative).sum()

def variants(q,ref,base,free,layers,seed):
    device=free.device
    q=torch.tensor(np.asarray(q),dtype=torch.float32,device=device).reshape(-1,1024)
    r=torch.tensor(np.asarray(ref),dtype=torch.float32,device=device).reshape(-1,1024)
    raw,n,neg=evaluate(q,r)
    print('ANoCo neighbors min/median/max',int(n.min()),int(n.median()),int(n.max()),
          'negative retained weights across full and original pools',int(neg),flush=True)
    for k in EXTRA:
        z=raw['ANoCo' if k=='ANoCoTop' else k].reshape(64,1024)
        score=z.topk(10,dim=1).values.mean(1) if k=='ANoCoTop' else z.amax(1)
        yield k,z,score.cpu().numpy()
