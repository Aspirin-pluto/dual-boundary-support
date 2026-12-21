"""Annotation-only audit of native small defects and 448-grid top-1% support.

Use setup(root, cat) once per category and evaluate(ctx, grid, scores, per)
after evaluation3.assess. "scores" and "per" are its last two return values.
Pure-small images contain only components at most 1/1000 of the original image.
All native component means retain the original full-episode background thresholds.
"""
from dataclasses import dataclass
import csv
from pathlib import Path
import numpy as np
from native_tools import score448

SIDE = 448
PIXELS = SIDE * SIDE
K = PIXELS // 100

@dataclass
class Context:
    positive: np.ndarray
    gt: np.ndarray                  # area-resized GT, positive rows only
    small_image: np.ndarray         # pure small, no large components
    mixed_image: np.ndarray
    zero_nearest: np.ndarray        # no positive under 448 nearest-neighbor resize
    no_center32: np.ndarray         # misses all central 2x2 groups of 14x14 tokens
    owner: np.ndarray               # native component -> index in query table
    small: np.ndarray
    tiny: np.ndarray
    starts: np.ndarray
    cells: np.ndarray               # native pixel centers on positive 448 grids

def setup(root, cat):
    root = Path(root)
    folder = root / 'runs' / cat
    with (folder / 'test.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    y = np.asarray([bool(int(q['bad'])) for q in rows])
    nearest = np.array([float(r['nearest_pixels']) == 0 if t else False
                        for t, r in zip(y, rows)])
    with np.load(folder / 'labels.npz') as p:
        gt = p['gt']
    if gt.shape != (len(rows), SIDE, SIDE) or not np.array_equal(gt.any((1,2)), y):
        raise ValueError('Unexpected label order, resolution or empty 448 positive.')
    gt = gt[y].astype(bool, copy=False)
    assert np.array_equal(gt.sum((1,2)), [float(q['area_pixels']) for t,q in zip(y,rows) if t])
    miss_center = np.zeros(len(y), bool)
    miss_center[y] = ~gt.reshape(-1, 32, 14, 32, 14)[:, :, 6:8, :, 6:8].any((1,2,3,4))
    with np.load(root / 'geometry' / (cat + '.npz')) as z:
        if z['names'].tolist() != [q['file'] for q in rows] or int(z['side']) != SIDE:
            raise ValueError('The geometry does not match the 448 episode.')
        pos, weight, b = z['positions'], z['mass'], z['boundaries']
        image_area = z['shape'].prod(1, dtype=np.int64)
    assert b[0] == 0 and b[-1] == len(pos) == len(weight) and (np.diff(b)>0).all()
    owner = pos[b[:-1]] // PIXELS
    assert np.array_equal(owner, pos[b[1:]-1] // PIXELS)
    area = np.add.reduceat(weight, b[:-1], dtype=np.int64)
    truth = np.asarray([float(q['raw_pixels']) for t,q in zip(y,rows) if t])
    assert np.array_equal(np.bincount(owner, weights=area, minlength=len(y))[y], truth)
    small = area * 1000 <= image_area[owner]
    tiny = area * PIXELS < image_area[owner]
    has_small = np.bincount(owner[small], minlength=len(y)) > 0
    has_large = np.bincount(owner[~small], minlength=len(y)) > 0
    assert np.array_equal(y, has_small | has_large)
    index = y.cumsum() - 1
    cells = index[pos // PIXELS] * PIXELS + pos % PIXELS
    # Native centre mapping and area-resampled GT are distinct when one dimension is upscaled.
    # Require a common pixel per component, not full cell-by-cell equivalence.
    assert np.logical_or.reduceat(gt.ravel()[cells], b[:-1]).all()
    return Context(y, gt.reshape(len(gt), -1), has_small & ~has_large, has_small & has_large,
                   nearest, miss_center, owner, small, tiny, b[:-1], cells)

def _mean(x):
    return float(x.mean()) if len(x) else np.nan

def _auc(pos, neg):
    if not len(pos) or not len(neg):
        return np.nan
    diff = pos[:, None] - neg
    return 100 * float(((diff > 0) + .5*(diff == 0)).mean())

def evaluate(ctx, grid, scores, per, details=None):
    """Returns a dictionary of scalar episode measures. Missing groups yield NaN.

    details, if supplied, must be a mutable mapping. Its returned image arrays
    are in manifest order and the component arrays follow geometry boundaries.
    """
    y = ctx.positive
    n = len(y)
    scores = np.asarray(scores, dtype=float)
    per = np.asarray(per, dtype=float)
    grid = np.asarray(grid)
    if grid.shape != (n, 32, 32) or scores.shape != (n,) or per.shape != ctx.owner.shape:
        raise ValueError('Unexpected image or native component count.')
    if not np.isfinite(scores).all() or not np.isfinite(per).all():
        raise ValueError('Non-finite evaluation inputs.')
    ids = np.flatnonzero(y)
    mask = np.zeros_like(ctx.gt, bool)
    overlap = np.zeros(n, dtype=np.int32)
    # The same post-processing, exact top-k rule and half-credit ties as the main protocol.
    for start in range(0, len(ids), 24):
        rows = ids[start:start+24]
        batch = score448(np.ascontiguousarray(grid[rows], dtype='f')).reshape(-1, PIXELS)
        for j, p in enumerate(batch):
            i = rows[j]
            sel = np.argpartition(p, -K)[-K:]
            if abs(float(p[sel].mean()) - scores[i]) > 1.e-6:
                raise ValueError(f'Image score mismatch at row {i}.')
            overlap[i] = ctx.gt[start + j, sel].sum()
            mask[start + j, sel] = True
    rhit = np.logical_or.reduceat(mask.ravel()[ctx.cells], ctx.starts)
    hit = overlap > 0
    sm, mixed = ctx.small_image, ctx.mixed_image
    small_in_pure = ctx.small & sm[ctx.owner]
    small_in_mixed = ctx.small & mixed[ctx.owner]
    if details is not None:
        details.update(overlap=overlap, hit=hit, region_hit=rhit, native01=per.copy())
    out = dict(
        normal_images=int((~y).sum()), all_images=int(y.sum()),
        all_hits=int(hit.sum()), all_misses=int((y & ~hit).sum()),
        all_hit_pct=100*_mean(hit[y]), all_auroc=_auc(scores[y],scores[~y]),
        all_native01=_mean(per), all_regions=len(per),
        small_regions=int(ctx.small.sum()), small_region_hits=int(rhit[ctx.small].sum()),
        small_native01=_mean(per[ctx.small]),
        small_native01_pure=_mean(per[small_in_pure]),
        small_native01_mixed=_mean(per[small_in_mixed]),
        tiny_regions=int(ctx.tiny.sum()), tiny_region_hits=int(rhit[ctx.tiny].sum()),
        tiny_native01=_mean(per[ctx.tiny]),
    )
    for key, group in [('small',sm), ('mixed',mixed), ('zero_nearest',ctx.zero_nearest),
                       ('no_center32',ctx.no_center32)]:
        out[key+'_images'] = int(group.sum())
        out[key+'_hits'] = int(hit[group].sum())
        out[key+'_misses'] = int((group & ~hit).sum())
        out[key+'_hit_pct'] = 100*_mean(hit[group])
        out[key+'_auroc'] = _auc(scores[group], scores[~y])
    return out
