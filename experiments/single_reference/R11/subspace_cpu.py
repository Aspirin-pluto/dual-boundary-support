"""Follow-up on the development set. No labels. CPU-only, one normal reference."""
import os,sys
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
from pathlib import Path as P
import numpy as np,hashlib,json
os.chdir(P(__file__).resolve().parent)
sys.path.insert(0,str(P('official/SubspaceAD-main/src').resolve()))
from subspacead.core.pca import PCAModel
from subspacead.post_process.scoring import calculate_anomaly_scores
import torch
torch.set_num_threads(4)
I=np.arange(1024)
far=np.maximum(abs(I[:,None]//32-I//32),abs(I[:,None]%32-I%32))>2
arms=['SubspaceAD','Tangent','TangentMass','ResidualFloor','OrthOnly','TangentOnly']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def sq(x):return .5*np.einsum('ij,ij->i',x,x)
def one(Q,ref,idx):
    # All arms, including PCA, see the exact same unaugmented unit tokens.
    basis=PCAModel(ev=.99).fit(lambda:iter([ref]),384,1024,1)
    V=basis['components'].astype('f')
    p=calculate_anomaly_scores(Q.reshape(-1,384),basis,'reconstruction').reshape(64,1024)
    out=[]
    for q,j,e in zip(Q,idx,p):
        a=q-ref[(q@ref.T).argmax(1)]
        b=q-q[j]
        base=sq(a)
        free=np.minimum(base,sq(b))
        par=sq(a@V);other=sq(b@V)
        orth=np.maximum(0,base-par)
        # Limit savings in each patch to its in-subspace improvement.
        gain=np.minimum(base-free,np.maximum(0,par-other))
        tangent=base-gain
        mass=base-(base-free)*(gain.sum()/max(1e-7,(base-free).sum()))
        assert np.all(tangent>=orth-1e-5) and np.all(tangent>=free-1e-6)
        assert abs(tangent.sum(dtype='d')-mass.sum(dtype='d'))<.0002
        out.append([e,tangent,mass,np.maximum(free,e*.5),orth,np.minimum(par,other)])
    return np.array(out,dtype='f').transpose(1,0,2),basis['k']
if __name__=='__main__':
    meta={}
    for c in P('COHORT.txt').read_text().split():
        path=P('cpu')/(c+'.npy')
        assert sha(path)==json.loads(P('cpu/seal.json').read_text())[c][0]
        X=np.load(path);Q=X[5:]
        idx=[]
        for q in Q:
            sim=q@q.T;sim[~far]=-np.inf
            idx.append(sim.argmax(1))
        m,k=zip(*(one(Q,r,idx) for r in X[:5]))
        p=P('cpu')/(c+'.pca.npy')
        assert np.isfinite(m).all()
        np.save(p,np.stack(m))
        meta[c]=dict(sha=sha(p),rank=list(map(int,k)),methods=arms)
        print('PASS',c,k,flush=True)
    P('cpu/pca_seal.json').write_text(json.dumps(meta,indent=1))
