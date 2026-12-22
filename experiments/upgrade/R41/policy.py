"""Cross-fitted quantiles of realized local reconstruction discounts."""
import torch
import torch.nn.functional as F
BRANCH=dict(Dedup=1,One=2,Global=4,Block=5,Gate=6)
def image_total(x):
    return x.flatten(1).sum(1,dtype=torch.float64)[:,None,None]
def groups(device,random=False):
    i=torch.arange(1024,device=device)
    fold=2*(i//512)+(i%32)//16
    if random:
        random_order=torch.randperm(1024,generator=torch.Generator().manual_seed(4101))
        fold=fold[random_order.to(device)]
    return fold.argsort(stable=True).view(4,256)
def barrier(g,order,median_only=False):
    # Each query uses a different set of order statistics.
    blocks=g[:,order].contiguous()
    sorted_values=blocks.sort(-1).values
    if median_only:
        sorted_values=sorted_values[:,:,127:129].mean(-1,keepdim=True)
    peers=torch.stack([sorted_values[:,[j for j in range(4) if j!=r]].median(1).values
                        for r in range(4)],1)
    if median_only:
        q=peers.expand_as(blocks)
    else:
        ranks=torch.searchsorted(sorted_values,blocks,right=True)-1
        q=peers.gather(2,ranks)
    return q.flatten(1)[:,order.flatten().argsort()]
def rate(g,order,median_only=False):
    q=barrier(g,order,median_only)
    return (g-q).clamp_min(0)/g.clamp_min(1.e-12)
def expand(rates):
    return F.interpolate(rates.reshape(-1,1,32,32),scale_factor=14,mode='nearest')[:,0]
def balance(gap,part,target):
    diff=image_total(target)-image_total(part)
    slack=torch.where(diff>0,gap-part,part)
    return (part+slack*(diff/image_total(slack).clamp_min(1.e-15)).clamp(-1,1).float()).clamp_min(0).minimum(gap)
def alternatives(base,free,layers,seed):
    gap=(base-free).clamp_min(0)
    w,ref=layers[0],layers[3]
    for name,j in BRANCH.items():
        yield name,free+gap*((layers[j]-w)/(ref-w).clamp_min(1.e-7)).clamp(0,1)
    g=F.avg_pool2d(gap[:,None],14,14).flatten(1)
    ordered=groups(free.device)
    r=rate(g,ordered)
    add=gap*expand(r)
    yield 'Transport',free+add
    yield 'Median',free+gap*expand(rate(g,ordered,True))
    yield 'RandomFold',free+gap*expand(rate(g,groups(free.device,True)))
    fraction=(image_total(add)/image_total(gap).clamp_min(1.e-15)).clamp(0,1).float()
    yield 'Mass',free+gap*fraction
    z=torch.zeros_like(g)
    for i in range(len(g)):
        active=(g[i]>0).nonzero().flatten()
        order=torch.randperm(len(active),generator=torch.Generator().manual_seed(seed+i)).to(g.device)
        z[i,active]=r[i,active[order]]
    yield 'MatchedRandom',free+balance(gap,gap*expand(z),add)
