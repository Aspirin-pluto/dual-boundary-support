"""Offline, additive diagnostics for one direct donor per grid position.

Call setup(Path('../bundle3/reliable'), 'vial') once per product. Never pass
the resulting context or these diagnostics to a predictor. Pool like-for-like
masses first, then divide. A zero denominator gives an undefined percentage.
"""
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np


def _same(ctx, donor):
    # Multiple native components can touch one patch. Any shared component
    # counts, while a single score drop is charged only once.
    result = np.zeros(ctx.touch.size, dtype=bool)
    peer = donor.ravel()[ctx.cells].astype(np.int32)
    bits = ctx.bits[ctx.owner, np.maximum(peer, 0) // 8]
    hit = (peer >= 0) & (((bits >> (peer % 8)) & 1) != 0)
    result[ctx.cells[hit]] = True
    return result.reshape(ctx.touch.shape)


def setup(root, cat):
    """Read the bundle3 label geometry and Joint baseline for this product."""
    root = Path(root)
    meta = json.loads((root / 'protocol/manifest.json').read_text())[cat]['test']
    n = len(meta)
    with np.load(root / 'runs' / cat / 'labels.npz') as f:
        gt = f['gt']
    if gt.shape != (n, 448, 448):
        raise ValueError('Expected one 448 x 448 label map per test image')
    touch = gt.reshape(n, 32, 14, 32, 14).any((2, 4))
    del gt
    normal = ~touch.any((1, 2))
    if not np.array_equal(~normal, [bool(t['bad']) for t in meta]):
        raise ValueError('Image label and mask disagree')
    with np.load(root / 'dev' / (cat + '_self.npz')) as f:
        u, index = 0.5 * f['near'], f['index']
    if u.shape != touch.shape or index.shape != touch.shape or not np.isfinite(u).all():
        raise ValueError('Joint grid does not match the label geometry')
    if index.dtype.kind not in 'iu' or np.any((index < 0) | (index >= 1024)):
        raise ValueError('Invalid Joint pointer')
    with np.load(root / 'geometry' / (cat + '.npz')) as g:
        if int(g['side']) != 448 or g['names'].tolist() != [t['file'] for t in meta]:
            raise ValueError('Native component order does not match the manifest')
        pixels, bd = g['positions'].astype(np.int64), g['boundaries']
    span = np.zeros(n, dtype=np.int32)
    # One packed 1024-bit set per native component, with an entry for each
    # eligible recipient. The two endpoints must also touch the 448 mask.
    bits = np.zeros((len(bd) - 1, 128), dtype=np.uint8)
    cells, owners = [], []
    for k, (left, right) in enumerate(zip(bd[:-1], bd[1:])):
        pix = pixels[left:right]
        im = pix[0] // (448 * 448)
        if not np.all(pix // (448 * 448) == im):
            raise ValueError('Native component crosses image boundaries')
        ids = np.unique((pix // 448 % 448 // 14) * 32 + pix % 448 // 14)
        span[im] = max(span[im], np.ptp(ids // 32), np.ptp(ids % 32))
        ids = ids[touch[im].ravel()[ids]]
        if len(ids) < 2:
            continue
        mask = np.zeros(1024, dtype=bool)
        mask[ids] = True
        bits[k] = np.packbits(mask, bitorder='little')
        cells.extend(im * 1024 + ids)
        owners.extend([k] * len(ids))
    ctx = SimpleNamespace(U=u, index=index, touch=touch, normal=normal, span=span,
                          broad=(span > 4) & ~normal, bits=bits,
                          cells=np.asarray(cells, dtype=np.int64),
                          owner=np.asarray(owners, dtype=np.int64))
    ctx.same = _same(ctx, index)
    return ctx


def measure(ctx, c, score, donor):
    """Return additive statistics for one product, one support, one method.

    old = max(C - U, 0) from Joint. new = max(C - score, 0). recovered = old
    minus new summed on the full stratum, including newly suppressed positions.
    'same_fixed' keeps the old suppressed same-component recipients fixed.
    'actual_same' uses actual new donors. 'normal_top' fixes each normal image's
    top floor(1% x 1024) C scores, resolving ties by raster order. The net
    field uses signed C - score to expose increases above C on those sites.
    'broad' restricts defect patches to images with maximum component span > 4.
    Counts and masses include every image once for the given support.
    """
    c, score = np.asarray(c, dtype=np.float64), np.asarray(score, dtype=np.float64)
    donor = np.asarray(donor)
    if c.shape != ctx.U.shape or score.shape != c.shape or donor.shape != c.shape:
        raise ValueError('Use N x 32 x 32 arrays in manifest order')
    if not np.isfinite(c).all() or not np.isfinite(score).all():
        raise ValueError('Non-finite score')
    if donor.dtype.kind not in 'iu' or np.any((donor < -1) | (donor >= 1024)):
        raise ValueError('Expected flattened per-image donor IDs in -1..1023')
    if np.any((score < c) & ((donor < 0) | (donor == np.arange(1024).reshape(1, 32, 32)))):
        raise ValueError('Each decrease must have a distinct actual donor')
    old = np.maximum(c - ctx.U, 0.)
    new = np.maximum(c - score, 0.)
    prev = (old > 0) & ctx.same
    same = (new > 0) & _same(ctx, donor)
    broad = ctx.broad[:, None, None] & ctx.touch
    rows = np.flatnonzero(ctx.normal)
    top = np.argsort(-c[rows].reshape(len(rows), 1024), axis=1, kind='stable')[:, :10]
    pos = (rows[:, None], top // 32, top % 32)
    out = dict(same_old_mass=float(old[prev].sum()),
               same_fixed_mass=float(new[prev].sum()),
               actual_same_mass=float(new[same].sum()),
               actual_same_n=int(same.sum()),
               introduced_same_mass=float(new[same & ~prev].sum()),
               broad_same_mass=float(new[same & broad].sum()),
               broad_images=int(ctx.broad.sum()),
               normal_top_c_mass=float(c[pos].sum()),
               normal_top_net_mass=float((c[pos] - score[pos]).sum()),
               all_old_mass=float(old.sum()), all_new_mass=float(new.sum()))
    for name, where in [('normal', ctx.normal), ('normal_top', pos),
                        ('defect', ctx.touch), ('broad', broad)]:
        before = float(old[where].sum())
        after = float(new[where].sum())
        out[name + '_old_mass'] = before
        out[name + '_new_mass'] = after
        if name in ('defect', 'broad'):
            out[name + '_recovered_mass'] = before - after
    return out
