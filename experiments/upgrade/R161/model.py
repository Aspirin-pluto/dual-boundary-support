"""Predict signed deviations. No losses or interaction between queries here."""
import torch
ARMS=('Zero','Offset','Half','Pool','Average','Safe','Shuffle')

def design(device):
    a=torch.arange(16,device=device)
    row,col=a//4,a%4
    far=torch.maximum((row[:,None]-row).abs(),(col[:,None]-col).abs())>1
    parity=((row+col)%2).bool()
    flags=torch.stack([far,far&~parity,far&parity])
    assert (flags.sum(-1)>0).all() and (flags[1].int()+flags[2].int()==far.int()).all()
    weights=flags.double()/flags.sum(-1,keepdim=True)
    perm=torch.randperm(64,generator=torch.Generator().manual_seed(161)).to(device)
    return weights,perm

def pool(m,x):
    y=m@x.double().reshape(16,-1)
    return y.reshape(3,16,*x.shape[1:])

def minimum(a,b):
    v=a-b
    t=(-(v*b).sum((1,2))/v.square().sum((1,2)).clamp_min(1e-20)).clamp(0,1)
    return b+t[:,None,None]*v,t

class Fit:
    def __init__(self,L,design):
        self.m,self.perm=design
        assert L.shape[:2]==(16,64) and L.shape[-1]==5 and L.dtype==torch.float32
        self.L=L
        self.lc=pool(self.m,L.mean(1))
        l=L.flatten(1,2)
        self.lt=l.transpose(1,2)
        self.ct=self.lc.transpose(-2,-1)
        g=pool(self.m,(self.lt@l)/64)-self.ct@self.lc
        self.g=g+torch.diag_embed(.05*g.diagonal(dim1=-2,dim2=-1).clamp_min(0)+1e-12)

    def __call__(self,y):
        assert y.shape==self.L.shape[:-1] and y.dtype==torch.float32
        yc=pool(self.m,y.mean(1))
        h=pool(self.m,(self.lt@y.reshape(16,-1,1))/64)-self.ct@yc.unsqueeze(-1)
        z=torch.linalg.solve(self.g,h).clamp(-2,2).squeeze(-1)
        offset=yc[0].float()[:,None,:].expand_as(y)
        delta=torch.einsum('itdp,kip->kitd',self.L,z.float())-(self.lc@z[...,None]).squeeze(-1).float()[:,:,None,:]
        p,a,b=delta.unbind(0)
        add,t=minimum(a,b)
        preds=torch.stack([torch.zeros_like(y),offset,offset*.5,offset+p,offset+(a+b)*.5,offset+add,offset+add[:,self.perm]])
        # Diagnostics depend on the reference and the allowed exterior only.
        norm=lambda x:x.square().mean(1).sum(-1).sqrt()
        cosine=torch.nn.functional.cosine_similarity(a.flatten(1),b.flatten(1),dim=1,eps=1e-12)
        audit=torch.stack([cosine,t,norm(a),norm(b),norm(add),norm(offset),norm(p)],dim=-1)
        return preds,audit
