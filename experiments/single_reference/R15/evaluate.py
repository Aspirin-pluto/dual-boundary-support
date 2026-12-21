"""Run only after sealing all predictions. Native pixels carry integer weights."""
from topology import *
import sys,csv
from PIL import Image
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score
sys.path.insert(0,str(P(__file__).resolve().parents[2]/'frozen_detector/sources/base/bundle3/externalfit/code'))
from native_tools import score448,component_cells,native_pro,background
def save(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def pixels(h,b,j,w):
    v,inv=np.unique(h[j],return_inverse=True)
    wt=np.bincount(inv,weights=w)
    below=np.r_[0,wt.cumsum()]
    extra=np.r_[wt,0.]
    values=np.r_[v,np.float32(np.inf)]
    hits=0.
    for k in range(0,len(h),1048576):
        z=h[k:k+1048576]
        x=np.searchsorted(v,z)
        hits+=np.sum((below[x]+.5*(values[x]==z)*extra[x])*b[k:k+len(z)])
    return 100*(1-hits/(b.sum()*wt.sum()))
def one(c):
    raw=dest/(c+'.npy')
    assert sha(raw)==json.loads((dest/'sealed.json').read_bytes())[c]['sha']
    scores=np.load(raw)
    gt=data/'truth'/c
    records=json.loads((gt/'index.json').read_bytes())[5:]
    y=np.array([r['bad'] for r in records],bool)
    shapes=[];ii=[];mm=[];cnt=[]
    for i,r in enumerate(records):
        shapes.append(r['shape'][::-1])
        if y[i]:
            f=gt/f'{i}.png'
            assert sha(f)==r['mask_sha256']
            j,w,n=component_cells(np.asarray(Image.open(f))>0,448,i*448**2)
            ii.append(j);mm.append(w);cnt.append(n)
    j=np.concatenate(ii);w=np.concatenate(mm)
    bg=background(shapes,448,j,w)
    ends=np.r_[0,np.cumsum(np.concatenate(cnt))]
    rows=[];images=[]
    for t,maps in enumerate(scores):
        for name,z in zip(arms,maps):
            h=score448(z.reshape(-1,32,32))
            if name=='NN':original=h[j].copy()
            top=np.partition(h.reshape(64,-1),-2007,axis=1)[:,-2007:]
            s=top.mean(1)
            diff=s[y,None]-s[None,~y]
            if name=='Free':old=(diff>0)+.5*(diff==0)
            if name=='NN':before=(diff>0)+.5*(diff==0)
            val=(diff>0)+.5*(diff==0)
            d=val-old if name!='NN' else val
            coverage=np.zeros(64)
            retained=[]
            for i,a,b in zip(np.flatnonzero(y),ii,mm):
                coverage[i]=np.average(h[a]>=top[i,0],weights=b)
            off=0
            for b in mm:
                base=original[off:off+len(b)]
                cur=h[j[off:off+len(b)]]
                retained.append(np.average(np.minimum(base,cur),weights=b)/max(1e-9,np.average(base,weights=b)))
                off+=len(b)
            cut=np.sort(s[y])[-int(np.ceil(.9*y.sum()))]
            rows.append(dict(product=c,ref=t,arm=name,auc=100*val.mean(),ap=100*average_precision_score(y,s),
                 pro=native_pro(h,bg,j,w,ends),normal_peak=s[~y].mean(),fpr90=100*(s[~y]>=cut).mean(),
                 retained=100*np.mean(retained),coverage=100*coverage[y].mean(),missed=((coverage>=.5)&(s<=np.median(s[~y]))).sum(),
                 corrected=100*np.maximum(0,d).mean(),introduced=100*np.maximum(0,-d).mean()))
            if name=='Free':
                rows[-2].update(corrected=100*np.maximum(0,before-old).mean(),introduced=100*np.maximum(0,old-before).mean())
            images+= [dict(product=c,ref=t,arm=name,i=i,bad=int(y[i]),score=s[i],coverage=coverage[i]) for i in range(64)]
    save(dest/(c+'.images.csv'),images)
    save(dest/(c+'.metrics.csv'),rows)
    print('Image and AUPRO',c,flush=True)
    for row in rows:
        z=scores[row['ref'],arms.index(row['arm'])]
        row['pixel']=pixels(score448(z.reshape(-1,32,32)),bg,j,w)
    save(dest/(c+'.metrics.csv'),rows)
    print('Native pixel ranks',c,flush=True)
if __name__=='__main__':
    assert (dest/'sealed.json').exists()
    cats=(data/'COHORT.txt').read_text().split()
    with ProcessPoolExecutor(4) as pool:list(pool.map(one,cats))
