"""Verify cache ties and author/internal LocalPCA numerical differences without reloading source images."""
from pathlib import Path
import json,hashlib,numpy as np
R=Path(__file__).resolve().parent
D=R/'out'
def sha(f):
    with f.open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
inputs=json.loads((R.parent/'dataset'/'manifest.json').read_text())
n=len(inputs['test'])
assert len(inputs['support'])==5
tests=set()
for i in range(5):
    r=json.loads((D/f'{i}.json').read_text())
    assert r['ref']==i and r['n']==n and sha(D/f'{i}.npz')==r['out_sha256']
    assert sha(D/f'{i}.partition.npy')==r['partition_sha256']
    labels=np.load(D/f'{i}.partition.npy',allow_pickle=False)
    assert len(labels)==31*1024 and np.array_equal(np.bincount(labels),r['sizes'])
    assert len(r['sizes'])==128 and min(r['sizes'])>=2
    assert np.array_equal(np.flatnonzero(np.array(r['internal_rank'])!=np.array(r['author_rank'])),r['mismatch_indices'])
    assert len(r['mismatch_indices'])==r['rank_mismatches']
    tests.add(r['test_sha256'])
    with np.load(D/f'{i}.npz') as f:
        x,y,z=f['local'],f['local_author'],f['extra']
        assert all(a.shape==(n,32,32) and a.dtype==np.float32 and np.isfinite(a).all() and np.min(a)>=0 for a in (x,y,z))
        err=np.abs(x-y)
        assert np.max(err)==r['peak_score_diff'] and np.mean(err)==r['mean_score_diff']
        assert bool(np.allclose(x,y,atol=.002,rtol=.001))==r['local_allclose_atol_2e_3_rtol_1e_3']
    print('PASS',i,n,r['rank_mismatches'],r['peak_score_diff'],r['local_allclose_atol_2e_3_rtol_1e_3'])
assert len(tests)==1
