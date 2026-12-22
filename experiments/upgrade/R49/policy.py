"""Measure the inner product of predictions made by disjoint residual dictionaries."""
import torch,numpy as np
from torch.nn.functional import normalize
from names import EXTRA
def groups(dev,rnd=False):
    p=torch.arange(1024)
    k=2*(p//512)+(p%32)//16
    if rnd:k=k[torch.randperm(1024,generator=torch.Generator().manual_seed(4901))]
    return k.argsort(stable=True).reshape(4,256).to(dev)
def project(e,order,rnd=False):
    # e [B,1024,D]. Every source block predicts the other three blocks.
    n,_,dim=e.shape
    b=e[:,order]
    rows=torch.arange(4,device=e.device)
    other=(rows[:,None]+torch.arange(1,4,device=e.device))%4
    v=b[:,other].reshape(n,4,768,dim)
    gram=b@b.transpose(-1,-2)
    diag=gram.diagonal(dim1=-1,dim2=-2)
    diag.add_(diag.mean(-1,keepdim=True).clamp_min(1.e-8))
    coef=torch.cholesky_solve(b@v.transpose(-2,-1),torch.linalg.cholesky(gram))
    z=(coef.transpose(-2,-1)@b).reshape(n,4,3,256,dim)
    # swap the roles of source and target. Axis 2 is now the source expert.
    a=z[:,other,torch.arange(2,-1,-1,device=e.device)]
    idx=order.flatten().argsort()
    def orig(x):return x.reshape(n,-1)[:,idx]
    def energy(x):return x.square().sum(-1)
    def inner(u,v):return (u*v).sum(-1)
    x,y,z=a.unbind(2)
    def cross(w):return (inner(x,y)+inner(x,w)+inner(y,w))/3
    joint=orig(cross(z).clamp_min(0))
    if rnd:return joint
    perm=torch.randperm(256,generator=torch.Generator().manual_seed(4902)).to(e.device)
    return dict(Consensus=joint,SingleTrust=orig(energy(a).mean(2)),
        PooledTrust=orig(energy(a.mean(2))),PermutedTrust=orig(cross(z[:,:,perm,:]).clamp_min(0)))
def matched(d,discount,seed):
    ratio=discount/d.clamp_min(1e-10)
    p=torch.randperm(1024,generator=torch.Generator().manual_seed(seed)).to(d.device)
    shuffled=d*ratio[:,p]
    def total(x):return x.sum(1,keepdim=True,dtype=torch.float64)
    want=total(discount);diff=want-total(shuffled)
    room=torch.where(diff>0,d-shuffled,shuffled)
    adjusted=shuffled+room*(diff/total(room).clamp_min(1e-12)).clamp(-1,1).float()
    return d*(want/total(d).clamp_min(1.e-12)).float(),adjusted.minimum(d).clamp_min(0)
def measures(e,seed):
    d=e.square().sum(-1)
    z=project(e,groups(e.device));z['RandomTiles']=project(e,groups(e.device,True),True)
    assert torch.all(z['Consensus']<=z['PooledTrust']+1e-5)
    assert torch.all(z['PooledTrust']<=z['SingleTrust']+1e-5)
    assert torch.all(z['SingleTrust']<=d+1e-5)
    m,u=matched(d,z['Consensus'],seed)
    for h in [m,u]:
        torch.testing.assert_close(h.double().sum(1),z['Consensus'].double().sum(1),rtol=1e-5,atol=1e-4)
    z.update(SumMatched=m,RandomMatched=u,Direct=torch.zeros_like(d))
    return {k:(d-v).clamp_min(0) for k,v in z.items()}
def variants(q,ref,base,free,layers,seed):
    from native_tools import score448
    device=free.device;buf={}
    def norm(x):return normalize(torch.tensor(np.asarray(x),device=device).reshape(-1,1024,1024),dim=-1)
    r=norm(ref).flatten(0,1)
    for i in range(0,64,4):
        v=norm(q[i:i+4]);j=(v@r.T).topk(4).indices
        for k,h in measures(v-r[j].mean(2),seed).items():buf.setdefault(k,[]).append(h.cpu().numpy())
    for k,parts in buf.items():
        z=np.concatenate(parts)
        image=score448(z.reshape(-1,32,32)).reshape(64,448,448)
        raw=np.partition(image.reshape(64,-1),-2007,axis=1)[:,-2007:].mean(1)
        adjusted=np.maximum(0.,raw-np.median(z,axis=1))
        yield k,image,adjusted
        if k=='Consensus':
            yield 'ConsensusRaw',image,raw
            pooled=layers[0].flatten(1).topk(2007).values.mean(1).cpu().numpy()
            yield 'ConsensusBoth',image,np.sqrt(adjusted*pooled)
