"""Validate the expected number of feature files, their order and numerical contents."""
from pathlib import Path
import json,hashlib
import numpy as np
from get import root,sha
manifest=root.parent/'dataset'/'manifest.json'
meta=json.loads(manifest.read_text())
dst=root/'cache'
info=json.loads((dst/'software.json').read_text())
sig=info['inputs']
assert len(meta['support'])==5
assert sig['references']==[sha(manifest.parent/p) for p in meta['support']]
assert sig['queries']==[sha(manifest.parent/q['file']) for q in meta['test']]
assert max(info['prefix_difference'])<1.e-5
out={}
for stem in ['0','1','2','3','4','test','proj']:
 f=dst/(stem+'.npy')
 a=np.load(f,mmap_mode='r',allow_pickle=False)
 assert a.shape==((len(meta['test']),1024,1024) if stem=='proj' else (len(meta['test']) if stem=='test' else 31,32,32,1024))
 assert a.dtype==np.float32 and all(np.isfinite(x).all() for x in a)
 out[f.name]=dict(shape=list(a.shape),dtype='float32',sha256=sha(f))
 print(f.name,a.shape,a.dtype,out[f.name]['sha256'],flush=True)
 del a
(dst/'checks.json').write_text(json.dumps(out,indent=2)+'\n')
