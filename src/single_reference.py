"""Minimal NumPy reference for R16 donor selection and the R17 recovery rule.

Use one reference and one query at a time. Inputs contain no target annotations.
The CLI runs a deterministic synthetic example, independent of the benchmark.
"""
import numpy as np


def donor_maps(query, reference, radius=2):
    """Return reference-only, free and spatially diverse distances on H x W grids.

    Each feature vector is normalized here. At most four query donors compete
    with the four closest reference patches. A chosen query donor suppresses
    a local square *only* on the query grid. Reference donors stay eligible.
    """
    q, r = (np.asarray(a, dtype=float) for a in (query, reference))
    if q.ndim != 3 or r.shape != q.shape or q.shape[0] * q.shape[1] < 4:
        raise ValueError("Expected matching H x W x C grids with at least four patches")
    if not isinstance(radius, int) or radius < 0:
        raise ValueError("Expected a non-negative integer radius")
    shape = q.shape[:2]

    def unit(grid):
        vectors = grid.reshape(-1, grid.shape[-1])
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or np.any(norms == 0):
            raise ValueError("Non-finite or zero feature")
        return vectors / norms

    def four(values):
        return np.partition(values, 3, axis=1)[:, :4]

    q, r = unit(q), unit(r)
    xy = np.indices(shape).reshape(2, -1).T
    near = np.max(np.abs(xy[:, None] - xy[None, :]), axis=-1) <= radius
    ref = four(np.maximum(0., 1 - q @ r.T))
    local = np.maximum(0., 1 - q @ q.T)
    local[near] = np.inf
    plain = four(local)
    diverse = np.empty_like(plain)
    for rank in range(4):
        choice = local.argmin(axis=1)
        diverse[:, rank] = local[np.arange(len(q)), choice]
        local[near[choice]] = np.inf

    def mix(donors):
        return four(np.column_stack([ref, donors])).mean(axis=1).reshape(shape)

    return ref.mean(axis=1).reshape(shape), mix(plain), mix(diverse)


def recover(base, free, ref, pooled, diverse):
    """Apply R17 to aligned, rendered maps for ONE image. Return Dedup and Mass."""
    maps = [np.asarray(v, dtype=float) for v in (base, free, ref, pooled, diverse)]
    if any(v.ndim != 2 or v.shape != maps[0].shape or not np.isfinite(v).all() for v in maps):
        raise ValueError("Expected five finite 2D maps on a common grid")
    base, free, ref, pooled, diverse = maps
    gap = np.maximum(base - free, 0.)
    rate = np.clip((diverse - pooled) / np.maximum(ref - pooled, 1e-7), 0., 1.)
    restore = rate * gap
    uniform = restore.sum() / max(gap.sum(), 1e-10)
    return free + restore, free + uniform * gap


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    q, r = rng.normal(size=(2, 12, 12, 16))
    q[1:4, 1:4] = q[8:11, 8:11] = q[0, 0]
    ref, pooled, diverse = donor_maps(q, r)
    base, free = rng.random((2, 12, 12))
    dedup, mass = recover(base, free, ref, pooled, diverse)
    print("Synthetic example | unitless distances, no benchmark data")
    print(f"Changed patches: {np.count_nonzero(diverse > pooled + 1e-8)}/{pooled.size}")
    print(f"Restored mass: Dedup {(dedup - free).sum():.6f} | Mass {(mass - free).sum():.6f}")
