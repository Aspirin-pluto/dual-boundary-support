"""All comparisons are made within an image. No masks, labels, or class-specific branches."""
import torch
import torch.nn.functional as F
N=448
def image_total(x):return x.flatten(1).sum(1,dtype=torch.float64)[:,None,None]
def deposit(gap,rate,target):
    # Match the exact per-image mass without violating a single pixel's cap.
    part=gap*rate
    diff=image_total(target)-image_total(part)
    slack=torch.where(diff>0,gap-part,part)
    return (part+slack*(diff/image_total(slack).clamp_min(1.e-10)).float()).clamp_min(0).minimum(gap)
def align(free,a):
    # Median is computed per image and stays independent of batch composition.
    def med(x):return torch.quantile(x.flatten(1),.5,dim=1)[:,None,None]
    return a*(med(free)/med(a).clamp_min(1.e-7))
def tile(h):return F.avg_pool2d(h[:,None],14,14).flatten(1)
def spread(x):return F.interpolate(x.reshape(-1,1,32,32),scale_factor=14,mode='nearest')[:,0]
def empirical(order,x):
    # Average rank of ties. Interpolate half ranks in the empirical scale of Free.
    score=tile(x).contiguous()
    ordered=score.sort(dim=1).values.contiguous()
    ranks2=torch.searchsorted(ordered,score)+torch.searchsorted(ordered,score,right=True)-1
    q=.5*(order.gather(1,ranks2//2)+order.gather(1,(ranks2+1)//2))
    return F.interpolate(q.view(-1,1,32,32),size=(448,448),mode='bilinear',align_corners=False)[:,0]
def alternatives(base,free,layers,donor,seed):
    w,mid,late,ref=layers
    u=align(free,w)
    gap=(base-free).clamp_min(0)
    restore=(u-free).clamp_min(0).minimum(gap)
    yield 'Restore',free+restore
    yield 'Mass',free+gap*(image_total(restore)/image_total(gap).clamp_min(1.e-10)).float()
    g=torch.Generator(device=free.device).manual_seed(seed)
    perm=torch.rand((len(free),1024),generator=g,device=free.device).argsort(1)
    def shuffled(m):
        z=F.pixel_unshuffle(m[:,None],14).flatten(2)
        return F.pixel_shuffle(z.gather(2,perm[:,None].expand_as(z)).reshape(len(z),196,32,32),14)[:,0]
    yield 'Shuffle',free+deposit(gap,shuffled(restore/gap.clamp_min(1.e-7)),restore)
    order=tile(free).sort(dim=1).values
    qr=empirical(order,ref)
    qw=empirical(order,w)
    add=(qr-qw).clamp_min(0).minimum(gap)
    yield 'RankGap',free+add
    yield 'RankMass',free+gap*(image_total(add)/image_total(gap).clamp_min(1.e-10)).float()
    yield 'RankShuffle',free+deposit(gap,shuffled(add/gap.clamp_min(1.e-7)),add)
    yield 'RankRef',free+(qr-free).clamp_min(0).minimum(gap)
    def med(h):return torch.quantile(h.flatten(1),.5,dim=1)[:,None,None]
    yield 'RawGap',free+((ref-w)*(med(free)/med(w).clamp_min(1.e-7))).clamp_min(0).minimum(gap)
    yield 'RankMean',(free+qw)*.5
    yield 'Mean',(free+u)*.5
    yield 'RefOnly',free+(align(free,ref)-free).clamp_min(0).minimum(gap)
    yield 'Geo',(free*u).clamp_min(0).sqrt()
