"""R39 label-free pixel fusion. All controls act on one query image at a time."""
import torch

# R17 contains W,Dedup,One,Ref. Additional grids come from R24/R28/R37/R38.
BRANCH = dict(Dedup=1, One=2, Global=4, Block=5, Gate=6, Count=7, Support=8, Isolate=9)

def image_total(x):
    return x.flatten(1).sum(1, dtype=torch.float64)[:,None,None]

def deposit(gap, rate, target):
    """Match a per-query sum by distributing error in proportion to available slack."""
    part = gap * rate
    diff = image_total(target) - image_total(part)
    slack = torch.where(diff > 0, gap - part, part)
    ratio = (diff / image_total(slack).clamp_min(1.e-15)).clamp(-1,1).float()
    return (part + slack * ratio).clamp_min(0).minimum(gap)

def permute_rates(gap, target, seed):
    """Permute only where Gate can actually change Block, never across images."""
    active = (gap > 0).flatten(1)
    rates = (target / torch.where(gap > 0, gap, torch.ones_like(gap))).flatten(1)
    shuffled = torch.zeros_like(rates)
    for i, row in enumerate(active):
        index = row.nonzero().flatten()
        gen = torch.Generator(device='cpu').manual_seed(seed + i)
        order = torch.randperm(index.numel(), generator=gen).to(index.device)
        shuffled[i,index] = rates[i,index[order]]
    return shuffled.reshape_as(gap)

def alternatives(base, free, layers, seed):
    assert len(layers) == 10
    w, ref = layers[0], layers[3]
    gap = (base-free).clamp_min(0)
    denom = (ref-w).clamp_min(1.e-7)
    def fuse(name):
        return free + gap*((layers[BRANCH[name]]-w)/denom).clamp(0,1)

    for name in ('Dedup','One','Global'):
        yield name, fuse(name)
    block = fuse('Block')
    gate = fuse('Gate').maximum(block)
    yield 'Block', block
    yield 'Gate', gate
    yield 'Count', fuse('Count')
    support = fuse('Support').maximum(block).minimum(gate)
    yield 'Support', support
    yield 'Isolate', fuse('Isolate').maximum(block).minimum(gate)
    span = gate - block
    target = support - block
    fraction = (image_total(target)/image_total(span).clamp_min(1.e-15)).clamp(0,1).float()
    yield 'Mass', (block + span*fraction).minimum(gate)
    shuffle = permute_rates(span, target, seed)
    yield 'MatchedRandom', (block + deposit(span, shuffle, target)).minimum(gate)
