"""Verify compact archive with NumPy and the Python standard library only."""
import json,hashlib,csv,sys,gzip
from pathlib import Path
import numpy as np
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def verify(p):
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    inp=p/'manifest.json'; sel=p/'selected.sha256'
    spec=json.loads(inp.read_text())
    assert all(set(q)=={'file'} for q in spec['test']) and set(spec)=={'category','support','test'}
    c=spec['category']
    n=len(spec['test']);R=len(spec['support'])
    assert n==64 and R==5
    sw=json.loads((p/'software.json').read_text())
    digests=[r.split()[0] for r in sel.read_text().splitlines()]
    assert len(set(digests))==n+R
    assert sw['inputs']['references']==digests[:R] and sw['inputs']['queries']==digests[R:]
    assert max(sw['prefix_difference'])<1e-5
    sealed=json.loads((p/'score_seal.json').read_text())
    assert sealed['manifest']==sha(inp) and sealed['inputs']==sha(sel)
    assert len(sealed['map_sha256'])==R
    assert sealed['sha']==sha(p/(c+'.csv.gz'))
    with gzip.open(p/(c+'.csv.gz'),'rt') as f: rows=list(csv.DictReader(f))
    assert len(rows)==n*R and all('bad' not in q for q in rows)
    with np.load(p/'summary.npz',allow_pickle=False) as z:
        hi=z['top']; x=z['cut']; cal=z['cal']; ids=z['indices']
    assert hi.shape==ids.shape==(R,n,2007) and x.shape==(R,n,32,32) and cal.shape==(R,900)
    assert np.isfinite(hi).all() and np.isfinite(x).all() and np.isfinite(cal).all()
    assert (0<=ids).all() and (ids<448*448).all()
    assert (np.diff(np.sort(ids,axis=-1),axis=-1)>0).all()
    for k,row in enumerate(rows):
        r,j=divmod(k,n)
        assert (r,j)==(int(row['ref']),int(row['view']))
        raw=float(hi[r,j].mean())
        med=float(np.quantile(x[r,j],.5))
        q1,q3=np.quantile(cal[r].astype('d'),[.25,.75])
        gate=bool(q3<=2*q1)
        assert gate==(row['enabled']=='True')
        for name,y in [('H',raw),('H64',float(hi[r,j].mean(dtype='d'))),('med_x',med),('q1',q1),('q3',q3),('F',raw-med if gate else raw)]:
            assert float(row[name])==y,(r,j,name,float(row[name]),y)
    if (p/'bridge.npz').exists():
        with np.load(p/'bridge.npz') as z:
            for k,v in [('H','H'),('M','med_x'),('F','F')]:
                scores=np.array([float(row[v]) for row in rows]).reshape(R,n)
                assert np.array_equal(z[k],scores)
            assert np.array_equal(z['g'],np.array([row['enabled']=='True' for row in rows]).reshape(R,n))
    print('PASS',c,R,n,len(rows),'unlabeled records. All H/H64, med_x, q1/q3, gate and F values verified exactly.')
    print('This checks the score reduction. Full map verification requires the original evidence or a fresh RGB run.')
if __name__=='__main__':verify(Path(__file__).resolve().parent)
