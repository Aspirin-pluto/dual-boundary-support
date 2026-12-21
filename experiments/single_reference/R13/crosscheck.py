"""Independent CPU replay of the adapted AnomalyDINO baseline with weighted native pixel ranks."""
from pack import sha,P,os
import sys,csv,json
os.environ.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
sys.path.insert(0,str(P(__file__).resolve().parents[2]/'frozen_detector/sources/base/bundle3/externalfit/code'))
from native_tools import score448,native_pro,component_cells,background
from PIL import Image
import numpy as np
from concurrent.futures import ProcessPoolExecutor
def one(c):
    root=P('../R11/confirm' if 'confirm' in json.loads(P('groups.json').read_text())[c]['parent'] else '../R11')
    gt=root/'truth'/c
    rows=json.loads((gt/'index.json').read_bytes())[5:]
    y=np.array([r['bad'] for r in rows],bool)
    m=json.loads((root/'large/context.json').read_text())[c]
    p=root/'large'/(c+'.context.npy')
    assert sha(p)==m['maps']
    maps=np.load(p)[:,m['arms'].index('NNv31')]
    shapes=[];pos=[];mass=[];cnt=[]
    for i,r in enumerate(rows):
        shapes.append(r['shape'][::-1])
        if not y[i]:continue
        f=gt/f'{i}.png';assert sha(f)==r['mask_sha256']
        j,w,n=component_cells(np.asarray(Image.open(f))>0,448,i*448**2)
        pos.append(j);mass.append(w);cnt.append(n)
    j=np.concatenate(pos);w=np.concatenate(mass)
    bg=background(shapes,448,j,w);bound=np.r_[0,np.cumsum(np.concatenate(cnt))]
    records=[]
    for t,z in enumerate(maps):
        s=np.sort(z,axis=1)[:,-10:].mean(1)
        pos=s[y,None]-s[None,~y]
        h=score448(z.reshape(-1,32,32))
        # Bin background scores into the sorted unique positive values.
        v,inv=np.unique(h[j],return_inverse=True)
        weights=np.bincount(inv,weights=w)
        cum=np.r_[0,weights.cumsum()]
        def area(side):
            hits=np.bincount(np.searchsorted(v,h,side),weights=bg,minlength=len(v)+1)
            return np.dot(hits,cum[-1]-cum)/(hits.sum()*cum[-1])
        records.append(dict(product=c,ref=t,auc=100*((pos>0)+.5*(pos==0)).mean(),pixel=50*(area('left')+area('right')),
                          pro=native_pro(h,bg,j,w,bound)))
    print('Native ranks checked',c,flush=True)
    return records
if __name__=='__main__':
    P('analysis').mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as pool:rows=sum(list(pool.map(one,json.loads(P('groups.json').read_text()))),[])
    with open('analysis/native_check.csv','w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
