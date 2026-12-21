"""Use the archived, unchanged fit and predict. Emit only the LPCA fields consumed by R12."""
from pathlib import Path
import os,sys,gc,time,ctypes,hashlib,json
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='1'
os.environ['OMP_WAIT_POLICY']='PASSIVE'
R=Path(sys.argv[1]).resolve()
L=R.parent/'large'
sys.path[:0]=[str(R/'source'),str(L/'deps'),str(L/'etc')]
import numpy as np,sklearn
from threadpoolctl import threadpool_limits
from paired import fit,predict
from common import sha,evt,dump,write_np
dest=R/'out'
cache=L/'cache'
def clean():
    gc.collect()
    try:ctypes.CDLL('libc.so.6').malloc_trim(0)
    except Exception:pass
def run(i):
    support=cache/f'{i}.npy';test=cache/'test.npy'
    while not support.is_file():time.sleep(1)
    target=dest/f'{i}.npz'
    if target.exists():
        u=json.loads((dest/f'{i}.json').read_text())
        assert u['support_sha256']==sha(support) and u['test_sha256']==sha(test) and u['out_sha256']==sha(target)
        evt(i,'already verified')
        return
    evt(i,'fit')
    x=np.load(support,allow_pickle=False)
    assert x.shape==(31,32,32,1024) and x.dtype==np.float32 and np.isfinite(x).all()
    x=x.reshape(-1,1024)
    g,m=fit(x,42,128,.99,.95)
    sizes=np.bincount(m.labels)
    assert len(sizes)==128 and np.min(sizes)>1
    del m.G,m.support,x
    partition=dest/f'{i}.partition.npy'
    write_np(m.labels,partition)
    clean()
    ranks=np.array([b.basis.shape[1] for b in m.charts])
    evt(i,'fitted')
    while not test.is_file():time.sleep(1)
    data=np.load(test,mmap_mode='r',allow_pickle=False)
    assert data.shape==(64,32,32,1024) and data.dtype==np.float32
    out=[];err=0.
    for j in range(0,len(data),4):
        y=data[j:j+4].reshape(-1,1024).copy()
        assert np.isfinite(y).all()
        fields,delta,recon=predict(y-g,m)
        err=max(err,recon)
        a=fields['extra']
        assert np.isfinite(a).all() and a.dtype==np.float32
        out.append(a.reshape(-1,32,32))
        del fields,y,delta
        if j%16==0:evt(i,'query',j,'of',len(data))
    z=np.concatenate(out)
    report=dict(ref=i,n=len(data),support_sha256=sha(support),test_sha256=sha(test),
        partition_sha256=sha(partition),sizes=sizes.tolist(),internal_rank=ranks.tolist(),
        reconstruction_roundoff=float(err),sklearn=sklearn.__version__,numpy=np.__version__)
    tmp=dest/f'{i}.tmp.npz';np.savez_compressed(tmp,extra=z)
    report['out_sha256']=sha(tmp);dump(report,dest/f'{i}.json')
    tmp.replace(target)
    evt(i,'done')
def verify():
    checks=json.loads((cache/'checks.json').read_text())
    for i in range(5):
        rec=json.loads((dest/f'{i}.json').read_text())
        assert rec['ref']==i and rec['n']==64
        assert rec['support_sha256']==checks[f'{i}.npy']['sha256']
        assert rec['test_sha256']==checks['test.npy']['sha256']
        assert rec['partition_sha256']==sha(dest/f'{i}.partition.npy')
        labels=np.load(dest/f'{i}.partition.npy')
        assert labels.shape==(31*1024,) and np.array_equal(np.bincount(labels),rec['sizes'])
        assert len(rec['sizes'])==len(rec['internal_rank'])==128 and min(rec['sizes'])>1
        assert rec['out_sha256']==sha(dest/f'{i}.npz')
        x=np.load(dest/f'{i}.npz')['extra']
        assert x.shape==(64,32,32) and x.dtype==np.float32 and np.isfinite(x).all() and x.min()>=0
        evt('PASS',i,len(x),'R12 extra')
if __name__=='__main__':
    for row in (R/'source.lock').read_text().splitlines():
        digest,src=row.split()
        assert sha(R/src)==digest
    if len(sys.argv)>2 and sys.argv[2]=='verify':
        verify()
    else:
        with threadpool_limits(1):
            for a in sys.argv[2:]:
                run(int(a));clean()
