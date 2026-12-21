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
    for name,y in [('Middle',mid),('Deep',late),('RefOnly',ref)]:
        yield name,free+(align(free,y)-free).clamp_min(0).minimum(gap)
    up=tile(u)
    risk=(up-tile(free)).clamp_min(0)/up.clamp_min(1.e-7)
    edge=restore*spread(risk.gather(1,donor))
    yield 'BothEnds',free+edge
    fake=restore*spread(risk.gather(1,donor.gather(1,perm)))
    yield 'FakeDonor',free+deposit(gap,fake/gap.clamp_min(1.e-7),edge)
    yield 'EdgeMass',free+gap*(image_total(edge)/image_total(gap).clamp_min(1.e-10)).float()
    yield 'Unbounded',free.maximum(u)
    geo=(free*u).clamp_min(0).sqrt()
    yield 'Geo',geo
    yield 'Mean',(free+u)*.5
    yield 'Down',free.minimum(geo)
    yield 'Up',free.maximum(geo)
    yield 'GeoRef',(free*align(free,ref)).clamp_min(0).sqrt()
    yield 'GeoShuffle',(free*shuffled(u)).clamp_min(0).sqrt()
    low=F.avg_pool2d(free[:,None],29,1,14,count_include_pad=False)[:,0]
    yield 'Detail',(free-low+(low*u).clamp_min(0).sqrt()).clamp_min(0)
