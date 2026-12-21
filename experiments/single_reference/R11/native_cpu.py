"""Second-stage diagnostic with native 8-connected component masks and one-percent FPR."""
import os,sys
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
from pathlib import Path as P
import csv,json,numpy as np,hashlib,time
from PIL import Image
from scipy.stats import rankdata
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(P(__file__).resolve().parents[2]/'frozen_detector/sources/base/bundle3/externalfit/code'))
from native_tools import component_cells,native_pro,background,score448
os.chdir(P(__file__).resolve().parent)
cats=P('COHORT.txt').read_text().split()
mode=os.environ.get('R11_CONTROLS','cpu')
if mode=='hold':
    cats=P('hold/cats.txt').read_text().split()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def auc(y,s):
    n=y.sum();return 100*(rankdata(s)[y].sum()-n*(n+1)/2)/(n*(len(s)-n))
def write(p,rs):
    with open(p,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def measure(c):
    folder=P(mode);folder.mkdir(exist_ok=True)
    if mode=='cpu':
        p=P('cpu')/(c+'.maps.npy');p2=P('cpu')/(c+'.pca.npy')
        assert sha(p)==json.loads(P('cpu/seal.json').read_text())[c][1]
        meta=json.loads(P('cpu/pca_seal.json').read_text())[c]
        assert sha(p2)==meta['sha']
        arms=['NN','Free','Witness','WitnessMass','Floor','FloorMass']+meta['methods']
        data=np.concatenate((np.load(p),np.load(p2)),axis=1)
    else:
        src=P('cpu') if mode=='context' else folder
        rec=json.loads((src/'context.json').read_text())[c]
        p=src/(c+'.context.npy')
        assert sha(p)==rec['maps']
        arms=rec['arms'];data=np.load(p)
    gt=(P('truth') if mode!='hold' else P('hold/truth'))/c
    records=json.loads((gt/'index.json').read_text())[5:]
    y=np.array([r['bad'] for r in records],bool)
    shapes=[];pos=[];mass=[];counts=[]
    for i,r in enumerate(records):
        shapes.append(r['shape'][::-1])
        if y[i]:
            m=gt/f'{i}.png'
            assert sha(m)==r['mask_sha256']
            with Image.open(m) as im:a=np.asarray(im)>0
            assert a.shape==tuple(shapes[-1])
            j,w,n=component_cells(a,448,i*448*448)
            pos.append(j);mass.append(w);counts.append(n)
    ii,mm=np.concatenate(pos),np.concatenate(mass)
    geo=(background(shapes,448,ii,mm),ii,mm,np.r_[0,np.cumsum(np.concatenate(counts))])
    result=[];images=[]
    for t,maps in enumerate(data):
        for arm,grid in zip(arms,maps):
            h=score448(grid.reshape(-1,32,32))
            pro=native_pro(h,*geo)
            tail=np.partition(h.reshape(64,-1),-2007,axis=1)[:,-2007:].copy()
            s=tail.mean(axis=1);cov=np.zeros(64);fg=np.zeros(64)
            for j,k,w in zip(np.flatnonzero(y),pos,mass):
                cov[j]=np.average(h[k]>=tail[j,0],weights=w)
                fg[j]=np.average(h[k],weights=w)
            wrong=(s<=np.median(s[~y]))
            scores=dict(top=s,med=s-np.median(grid,axis=1),micro=np.partition(tail,-201,axis=1)[:,-201:].mean(axis=1))
            result.append(dict(product=c,ref=t,arm=arm,pro=pro,cov=100*cov[y].mean(),localized=int((cov>=.5).sum()),
                      failed=int((wrong&(cov>=.5)).sum()),**{k:auc(y,v) for k,v in scores.items()}))
            images.extend(dict(product=c,ref=t,arm=arm,i=i,bad=int(y[i]),fg=fg[i],coverage=cov[i],poor=int(wrong[i]),
                       **{k:v[i] for k,v in scores.items()}) for i in range(64))
    write(folder/(c+'.metrics.csv'),result)
    write(folder/(c+'.images.csv'),images)
    print(time.strftime('%H:%M:%S'),'PASS',c,len(images),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:list(pool.map(measure,cats))
