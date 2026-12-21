"""Apply the archived one-reference LPCA routines to RGB feature arrays. No test annotations are read."""
from pathlib import Path
import ctypes, gc, hashlib, json, os, sys, time
R=Path(__file__).resolve().parent
L=R.parent/'large'
sys.path[:0]=[str(R/'source'),str(L/'deps'),str(L/'etc')]
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='1'
os.environ['OMP_WAIT_POLICY']='PASSIVE'
import torch, numpy as np, sklearn
from threadpoolctl import threadpool_limits
from lpca import LocalPCA
from paired import predict,fit
from common import sha,evt,dump,write_np
cache=L/'cache'
dest=R/'out'
dest.mkdir(exist_ok=True)
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
def clean():
    gc.collect()
    try:ctypes.CDLL('libc.so.6').malloc_trim(0)
    except Exception:pass
def need(p):
    if not p.is_file():
        if '--wait' not in sys.argv:raise FileNotFoundError(p)
        evt('Waiting for',p)
        while not p.is_file():time.sleep(2)
@torch.inference_mode()
def run(i):
    support=cache/f'{i}.npy';test=cache/'test.npy'
    need(support)
    if (dest/f'{i}.npz').exists():
        need(test)
        u=json.loads((dest/f'{i}.json').read_text())
        assert u['support_sha256']==sha(support) and u['test_sha256']==sha(test) and u['out_sha256']==sha(dest/f'{i}.npz')
        evt(i,'already verified');return
    evt(i,'fit')
    x=np.load(support,allow_pickle=False)
    assert x.shape==(31,32,32,1024) and x.dtype==np.float32 and np.isfinite(x).all()
    x=x.reshape(-1,1024)
    g,m=fit(x,42,128,.99,.95)
    sizes=np.bincount(m.labels)
    assert len(sizes)==128 and np.min(sizes)>1
    del m.G,m.support
    write_np(m.labels,dest/f'{i}.partition.npy')
    rank=np.zeros(128,dtype=int);blocks=[]
    for ids in np.array_split(np.argsort(sizes),16):
        clusters=[torch.from_numpy(x[m.labels==j]) for j in ids]
        lp=LocalPCA(tau=.99).fit(clusters,device=torch.device('cpu'));lp.CHUNK_ELEMENTS=2**22
        rank[ids]=lp.n_dims.numpy()
        blocks.append(lp)
    del x,clusters;clean()
    ranks=np.array([b.basis.shape[1] for b in m.charts])
    evt(i,'fitted',int(np.sum(rank!=ranks)),'rank differences')
    need(test)
    data=np.load(test,mmap_mode='r',allow_pickle=False)
    assert data.shape[1:]==(32,32,1024) and len(data)>0 and data.dtype==np.float32
    out={k:[] for k in ('local_author','local','extra')};err=0.
    for j in range(0,len(data),4):
        y=data[j:j+4].reshape(-1,1024).copy()
        assert np.isfinite(y).all()
        fields,delta,recon=predict(y-g,m)
        err=max(err,recon)
        v=torch.from_numpy(y)
        la=torch.stack([mod.r2(v).amin(0) for mod in blocks]).amin(0).numpy()
        fields['local_author']=la
        for k in out:
            a=fields[k]
            assert np.isfinite(a).all() and a.dtype==np.float32
            out[k].append(a.reshape(-1,32,32))
        del fields,v,y,delta
        if j%16==0:evt(i,'query',j,'of',len(data))
    z={k:np.concatenate(v) for k,v in out.items()}
    diff=np.abs(z['local_author']-z['local'])
    same=np.allclose(z['local_author'],z['local'],rtol=1.e-3,atol=2.e-3)
    report=dict(ref=i,n=len(data),support_sha256=sha(support),test_sha256=sha(test),
        partition_sha256=sha(dest/f'{i}.partition.npy'),sizes=sizes.tolist(),
        internal_rank=ranks.tolist(),author_rank=rank.tolist(),
        mismatch_indices=np.flatnonzero(rank!=ranks).tolist(),rank_mismatches=int((rank!=ranks).sum()),
        reconstruction_roundoff=float(err),peak_score_diff=float(diff.max()),mean_score_diff=float(diff.mean()),
        local_allclose_atol_2e_3_rtol_1e_3=bool(same),torch=torch.__version__,sklearn=sklearn.__version__,
        numpy=np.__version__)
    tmp=dest/f'{i}.tmp.npz';np.savez_compressed(tmp,**z)
    report['out_sha256']=sha(tmp);dump(report,dest/f'{i}.json')
    tmp.replace(dest/f'{i}.npz')
    evt(i,'done',float(diff.max()),same)
if __name__=='__main__':
    for row in (R/'source.lock').read_text().splitlines():
        digest,src=row.split()
        assert sha(R/src)==digest
    ids=[int(a) for a in sys.argv[1:] if not a.startswith('--')] or range(5)
    with threadpool_limits(1):
        for i in ids:run(i);clean()
