"""Generate one signed direction per patch. No correction uses the held-out query tile."""
import torch
import torch.nn.functional as F

def design(device):
    a=torch.arange(16,device=device)
    dr,dc=a//4,a%4
    far=torch.maximum((dr[:,None]-dr).abs(),(dc[:,None]-dc).abs())>1
    black=((dr+dc)%2).bool()
    mask=torch.stack([far,far&black,far&~black])
    assert (mask.sum(-1)>0).all()
    w=mask.double()/mask.sum(-1,keepdim=True)
    t=torch.arange(64,device=device)
    edge=((t//8==0)|(t//8==7)|(t%8==0)|(t%8==7)).float()
    return w,edge[None].expand(16,-1)

def propose(ref,external,ds):
    """Each tile contributes at most one match. No global matching or coupled normalization."""
    w,edge=ds
    cols=torch.arange(16,device=ref.device)
    # Each maximum is within ONE exterior block. Exclude halo before any pooling.
    val,idx=(ref.reshape(1024,-1)@external.reshape(1024,-1).T).reshape(16,64,16,64).max(-1)
    tokens=external[cols,idx]
    # [target block, pixel, donor block, channel]
    allowed=w[0].bool()[:,None,:]
    tokens=tokens.masked_fill(~allowed[...,None],0)
    val=val.masked_fill(~allowed,0)
    def avg(mask):
        v=(tokens*mask.float()[:,None,:,None]).sum(2)
        return v-ref*((v*ref).sum(-1,keepdim=True)/ref.square().sum(-1,keepdim=True).clamp_min(1e-12))
    direction=avg(w[0])
    cosine=F.cosine_similarity(avg(w[1]),avg(w[2]),dim=-1,eps=1e-10)
    m=w[0].float()[:,None,:]
    mean=(m*val).sum(-1)
    sd=(m*(val-mean[...,None]).square()).sum(-1).sqrt()
    power=direction.square().sum(-1)
    cohesion=(ref*ref.mean(1,keepdim=True)).sum(-1)
    x=torch.stack([torch.ones_like(mean),mean,sd,cohesion,power.sqrt(),cosine,edge],-1)
    assert torch.isfinite(x).all() and (ref*direction).sum(-1).abs().max()<1e-6
    return x.reshape(1024,7),direction.reshape(1024,-1),power.reshape(-1)
