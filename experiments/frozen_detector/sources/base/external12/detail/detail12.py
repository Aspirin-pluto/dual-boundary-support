"""Rebuild R9 and R10 color evidence for the frozen external RGB test.
The adapter only replaces input paths, dataset inventory and output locations.
Run via external12/detail/run.sh after external12/dataset/manifest.json exists.
"""
import json, hashlib
from pathlib import Path

import numpy as np

import predict as old9
import centres
import no_ring
import block10
import region
import reliability

here=Path(__file__).resolve().parent
base=here.parent/'dataset'
out=here/'out'

def run():
    spec=json.loads((base/'manifest.json').read_text())
    c=spec['category']
    refs=spec['support']
    queries=[row['file'] for row in spec['test']]
    assert len(refs)==5 and len(set(refs+queries))==len(refs)+len(queries)
    hashes={k:v for line in (base/'selected.sha256').read_text().splitlines() for v,k in [line.split(maxsplit=1)]}
    def load(path):
        return old9.image([c,str(base),path,None,hashes[path]])
    # R9 uses the unchanged detector and the original 4x4 argmax at each tile.
    X=np.stack([load(p) for p in refs+queries])
    prior=out/'focus9'/'ring'
    prior.mkdir(parents=True,exist_ok=True)
    normal=[old9.describe(im) for im in X[:5]]
    fits=[old9.fit(d) for d in normal]
    peaks=[float(old9.predict(d,m).astype('f2').max()) for d,m in zip(normal,fits)]
    shape=(5,len(queries),64,64)
    z=np.zeros(shape,dtype='f2')
    idx=np.zeros(shape,dtype='u1')
    for j,im in enumerate(X[5:]):
        desc=old9.describe(im)
        for t,m in enumerate(fits):
            z[t,j]=old9.predict(desc,m)
            a,b=centres.pick(desc,m)
            assert np.array_equal(a,z[t,j])
            idx[t,j]=np.where(a>0,b,0)
    assert np.isfinite(z).all() and z.max()<65504
    np.savez_compressed(prior/(c+'.npz'),z=z)
    np.savez_compressed(prior/(c+'_ids.npz'),ids=idx)
    (prior.parent/'envelope.json').write_text(json.dumps({c:peaks},indent=2))
    print('Point',c,shape,flush=True)
    # R10 is run directly, with the five external RGB images as references.
    # The archived jobs() convention yields (root, dataset_name, refs, queries).
    def jobs():
        return {c:(base,'external',refs,queries)}
    def data(cat):
        assert cat==c
        return X
    (out/"local10").mkdir(parents=True,exist_ok=True)
    for mod in (block10,reliability):
        mod.jobs=jobs
        mod.data=data
        mod.BASE=out/'local10'
    block10.build(c,'no_ring',calc=no_ring.baseline,describe=region.colours,make=no_ring.null)
    block10.build(c,'region',calc=region.fit_joint,describe=region.colours,make=region.joint)
    reliability.skill(c)
    a=np.load(out/'local10'/'trust'/(c+'.npy'))
    assert a.shape==(5,len(queries),2) and np.isfinite(a).all()
    for key in ('no_ring','region'):
        with np.load(out/'local10'/key/(c+'.npz')) as d:
            assert d['z'].shape==d['ids'].shape==shape
            assert np.all(d['ids']<16)
            assert np.array_equal(d['refs'],np.arange(5))
            assert d['peaks'].shape==(5,)
    files=sorted(f for f in out.rglob('*') if f.is_file())
    (here/'cache.sha256').write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.relative_to(here).as_posix()+'\n' for f in files))
if __name__=='__main__':run()
