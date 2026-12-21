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
    w,diverse,one,ref=layers
    gap=(base-free).clamp_min(0)
    denom=(ref-w).clamp_min(1.e-7)
    rate=((diverse-w)/denom).clamp(0,1)
    restore=gap*rate
    yield 'Dedup',free+restore
    yield 'Mass',free+gap*(image_total(restore)/image_total(gap).clamp_min(1.e-10)).float()
    g=torch.Generator(device=free.device).manual_seed(seed)
    perm=torch.rand((len(free),1024),generator=g,device=free.device).argsort(1)
    def shuffled(m):
        z=F.pixel_unshuffle(m[:,None],14).flatten(2)
        return F.pixel_shuffle(z.gather(2,perm[:,None].expand_as(z)).reshape(len(z),196,32,32),14)[:,0]
    yield 'Shuffle',free+deposit(gap,shuffled(rate),restore)
    yield 'One',free+gap*((one-w)/denom).clamp(0,1)
    def med(h):return torch.quantile(h.flatten(1),.5,dim=1)[:,None,None]
    ratio=med(free)/med(w).clamp_min(1.e-7)
    diff=((diverse-w)*ratio).clamp_min(0)
    yield 'Add',free+diff.minimum(gap)
    yield 'Unbounded',free+diff
    yield 'RawGap',free+((ref-w)*ratio).clamp_min(0).minimum(gap)
    yield 'Mean',(free+w*ratio)*.5
    yield 'MeanDiverse',(free+align(free,diverse))*.5
