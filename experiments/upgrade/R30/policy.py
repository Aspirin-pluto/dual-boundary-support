"""R30-31. Geometry never depends on an evaluation mask or another query."""
import torch
import torch.nn.functional as F
def image_total(x):return x.flatten(1).sum(1,dtype=torch.float64)[:,None,None]
def deposit(gap,rate,target):
    part=gap*rate
    diff=image_total(target)-image_total(part)
    slack=torch.where(diff>0,gap-part,part)
    return (part+slack*(diff/image_total(slack).clamp_min(1.e-10)).float()).clamp_min(0).minimum(gap)
def same_sum(h,target):
    return h*(image_total(target)/image_total(h).clamp_min(1.e-10)).float()
def groups(device):
    ids=torch.arange(1024,device=device)
    quads=2*(ids//512)+(ids%32)//16
    g=torch.Generator(device='cpu').manual_seed(3101)
    order=torch.randperm(1024,generator=g).to(device)
    return quads,quads[order],order
def median(x):
    z=x.sort(-1).values;n=z.shape[-1]
    return .5*(z[...,(n-1)//2]+z[...,n//2])
def centre(x,fold):
    grid=F.avg_pool2d(x[:,None],14,14).flatten(1)
    if fold is None:return median(grid)[:,None,None]
    mids=torch.stack([median(grid[:,fold==i]) for i in range(4)],1)
    peer=torch.stack([mids[:,[k for k in range(4) if k!=i]].median(1).values for i in range(4)],1)
    return F.interpolate(peer[:,fold].reshape(-1,1,32,32),scale_factor=14,mode='nearest')[:,0]
def joint(l,s,fold):
    return torch.sqrt((l.clamp_min(0)*s.clamp_min(0))*(centre(l,fold)/centre(s,fold).clamp_min(1.e-8)))
def alternatives(base,free,layers,donor,seed):
    w,diverse,one,ref,glob,block,flat,rand,shift=layers
    gap=(base-free).clamp_min(0)
    denom=(ref-w).clamp_min(1.e-7)
    def rate(h):return ((h-w)/denom).clamp(0,1)
    for name,h in [('Dedup',diverse),('One',one),('Global',glob),('Flat',flat),('Random',rand)]:
        yield name,free+gap*rate(h)
    add=gap*rate(block)
    L=free+add
    yield 'Block',L
    yield 'Mass',free+gap*(image_total(add)/image_total(gap).clamp_min(1.e-10)).float()
    yield 'MatchedRandom',free+deposit(gap,rate(rand),add)
    quads,rnd,order=groups(free.device)
    J=joint(L,w,quads)
    yield 'Joint',J
    yield 'JointAll',joint(L,w,None)
    yield 'JointFree',joint(free,w,quads)
    yield 'JointRandom',joint(L,w,rnd)
    yield 'JointMass',same_sum(L,J)
    split=F.pixel_unshuffle(w[:,None],14).flatten(2)
    different=F.pixel_shuffle(split[:,:,order].reshape(len(w),196,32,32),14)[:,0]
    yield 'JointShuffle',same_sum(joint(L,different,quads),J)
    yield 'JointShift',joint(L,shift,quads)
    yield 'Ratio',L*(shift/w.clamp_min(1.e-7))
