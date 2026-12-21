"""Check the faster LPCA launcher against a prior full-computation reference."""
from pathlib import Path
import tempfile,sys,subprocess,os,hashlib,json
import numpy as np
r=Path(__file__).resolve().parent
old=Path(sys.argv[1]).resolve()
def h(x):return hashlib.sha256(x).hexdigest()
def arraybytes(a):return memoryview(np.ascontiguousarray(a))
def shaf(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
with tempfile.TemporaryDirectory() as tm:
    root=Path(tm);d=root/'lpca';(d/'out').mkdir(parents=True)
    (root/'large').symlink_to(old/'large')
    for t in ['source','source.lock']:(d/t).symlink_to(old/'lpca'/t)
    subprocess.run([sys.executable,'-B',r/'extra8.py',d,'0'],check=True)
    oldmeta=json.loads((old/'lpca/out/0.json').read_text())
    newmeta=json.loads((d/'out/0.json').read_text())
    keys=['support_sha256','test_sha256','sizes','partition_sha256','internal_rank','reconstruction_roundoff','n','numpy','sklearn']
    for k in keys: assert oldmeta[k]==newmeta[k],k
    a=np.load(old/'lpca/out/0.npz')['extra']
    b=np.load(d/'out/0.npz')['extra']
    assert a.dtype==b.dtype==np.float32 and a.shape==b.shape==(64,32,32)
    assert np.array_equal(a,b) and a.tobytes()==b.tobytes()
    result=dict(product=old.name,reference_ordinal=0,archive='R7',origin_npz=shaf(old/'lpca/out/0.npz'),
               archived_extra_sha256=h(arraybytes(a)),recomputed_extra_sha256=h(arraybytes(b)),
               compared_fields=keys,total_floats=a.size,lpca_launcher_sha256=shaf(r/'extra8.py'))
    print('PASS identical extra',a.shape,a.dtype)
    (r.parent/'extra_check.json').write_text(json.dumps(result,indent=2)+'\n')
