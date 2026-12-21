"""Mechanism test on identical DINOv2-S embeddings, separate from A40 R12."""
import os,sys,time
os.environ.update(OPENBLAS_NUM_THREADS='5',MKL_NUM_THREADS='5',OMP_NUM_THREADS='5')
from pathlib import Path as P
import numpy as np,json,hashlib,csv
from scipy.ndimage import uniform_filter
from scipy.stats import rankdata
from PIL import Image
os.chdir(P(__file__).resolve().parent)
cats=P('COHORT.txt').read_text().split()
I=np.arange(1024);far=np.maximum(abs(I[:,None]//32-I//32),abs(I[:,None]%32-I%32))>2
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def predict(q,r,ref):
    d=np.maximum(0,1-q@r.T)
    base=d.min(1)
    same=1-q@q.T;same[~far]=np.inf
    idx=same.argmin(1)
    borrow=np.maximum(0,same[I,idx])
    gap=np.maximum(0,base-borrow)
    pair=np.maximum(d,d[idx]).min(1)
    w=np.minimum(1,ref/np.maximum(pair,1.e-7))**2
    # A clearing decision on the donor must be justified by its own normal match.
    # Taking the larger of the two distances forbids erasing a shared novelty.
    floor=np.minimum(base,np.maximum(borrow,base[idx]))
    match=(w@gap)/max(gap.sum(),1e-7)
    floor_rate=(base-floor).sum()/max(gap.sum(),1.e-7)
    return np.stack([base,base-gap,base-w*gap,base-match*gap,floor,base-floor_rate*gap])
arms=['NN','Free','Witness','WitnessMass','Floor','FloorMass']
def compute():
    meta={}
    for c in cats:
        path=P('cpu')/(c+'.npy')
        for _ in range(360):
            if path.exists():break
            time.sleep(2)
        X=np.load(path)
        maps=[]
        for t,r in enumerate(X[:5]):
            d=1-r@r.T;d[~far]=np.inf
            radius=np.quantile(d.min(1),.95)
            maps.append(np.stack([predict(q,r,radius) for q in X[5:]]))
        a=np.asarray(maps,dtype='f').transpose(0,2,1,3)
        assert a.shape==(5,6,64,1024) and np.isfinite(a).all()
        for i,j in [(2,3),(4,5)]:
            np.testing.assert_allclose(a[:,i].sum(-1,dtype='d'),a[:,j].sum(-1,dtype='d'),atol=.0001)
        dst=P('cpu')/(c+'.maps.npy');np.save(dst,a)
        meta[c]=[sha(path),sha(dst)]
        print('sealed',c,flush=True)
    P('cpu/seal.json').write_text(json.dumps(meta,indent=1))
def auc(y,s):
    n=y.sum();assert n and n<len(y)
    return 100*(rankdata(s)[y].sum()-n*(n+1)/2)/(n*(len(s)-n))
def assess():
    seal=json.loads(P('cpu/seal.json').read_text())
    rows=[];diag=[]
    for c in cats:
        p=P('cpu')/(c+'.maps.npy')
        assert sha(p)==seal[c][1]
        d=np.load(p)
        gt=P('truth')/c
        meta=json.loads((gt/'index.json').read_text())[5:]
        y=np.array([a['bad'] for a in meta],bool)
        masks=np.zeros((64,1024),'f')
        for j in np.flatnonzero(y):
            f=gt/f'{j}.png'
            assert sha(f)==meta[j]['mask_sha256']
            with Image.open(f) as im:
                masks[j]=np.asarray(im.resize((32,32),Image.Resampling.BOX)).ravel()/255
        assert np.array_equal(masks.sum(1)>0,y)
        for t,arr in enumerate(d):
            for arm,m in zip(arms,arr):
                ix=np.argpartition(m,-10,axis=1)[:,-10:]
                def selected(a):return np.take_along_axis(a,ix,axis=1).mean(1)
                raw=selected(m);median=np.median(m,axis=1)
                z=m.reshape(64,32,32)
                ring=(uniform_filter(z,(1,7,7),mode='reflect')*49-uniform_filter(z,(1,3,3),mode='reflect')*9)/40
                local=raw-selected(ring.reshape(m.shape))
                scores={'top10':raw,'median':raw-median,'ring':local,'dual':(raw+local)/2}
                cov=np.take_along_axis(masks,ix,axis=1).sum(1)/np.maximum(masks.sum(1),1.e-8)
                neg=m[~y].ravel()
                # area-weighted defect recall at an empirical normal grid FPR of 1 percent
                thresh=np.quantile(neg,.99)
                tpr=(((m[y]>thresh)*masks[y]).sum(1)/masks[y].sum(1)).mean()
                rows.append(dict(product=c,ref=t,arm=arm,recall=100*tpr,cov=100*cov[y].mean(),
                                 **{k:auc(y,s) for k,s in scores.items()}))
                for j in range(64):
                    diag.append(dict(product=c,ref=t,arm=arm,i=j,y=int(y[j]),coverage=cov[j],**{k:s[j] for k,s in scores.items()}))
    for n,records in [('trial',rows),('per_image',diag)]:
        with open(f'cpu/{n}.csv','w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=records[0].keys());w.writeheader();w.writerows(records)
        print(n,len(records),flush=True)
if __name__=='__main__':
    if '--eval' not in sys.argv:compute()
    assess()
