"""Run only after sealing all predictions. Native pixels carry integer weights."""
from counts import *
import gzip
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
    data=sources[c]
    seals={k:v for name in ['dev','check'] for k,v in json.loads((dest/(name+'.json')).read_bytes()).items()}
    assert sha(raw)==seals[c]['sha']
    stats=(root.parent/'R16/maps')/(c+'.stats.npy')
    assert sha(stats)==seals[c]['counts']
    stat=np.load(stats)
    with gzip.open(root.parent/'R14/analysis/images.csv.gz','rt') as fp:
        source={(int(r['ref']),r['arm'],int(r['i'])):float(r['fixed']) for r in csv.DictReader(fp) if r['product']==c and r['arm'] in ('Free','SmallBoth')}
    def read(arm,t):return np.array([source[t,arm,i] for i in range(64)])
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
    rows=[];images=[];counts=[]
    for i,r in enumerate(records):
        mask=np.zeros(1024,'d')
        if y[i]:
            z,wt,_=component_cells(np.asarray(Image.open(gt/f'{i}.png'))>0,32,0)
            mask=np.bincount(z,weights=wt,minlength=1024)
        for l in [0,1]:
            m=stat[:,l,i].astype('d')
            for region,weights in [('defect',mask),('normal_image',np.ones(1024) if not y[i] else np.zeros(1024))]:
                if weights.sum()==0:continue
                v=np.average(m.mean(0),axis=0,weights=weights)
                counts.append(dict(product=c,i=i,depth=l,region=region,self_pct=25*v[0],overlap_pct=100*v[1],changed_pct=100*v[2]))
    save(dest/(c+'.counts.csv'),counts)
    for t,maps in enumerate(scores):
        for name,z in zip(arms,maps):
            h=score448(z.reshape(-1,32,32))
            if name=='Ref4':original=h[j].copy()
            top=np.partition(h.reshape(64,-1),-2007,axis=1)[:,-2007:]
            small=top.mean(1)
            s=np.sqrt(read('Free',t)*small)
            if name=='Pool4':
                np.testing.assert_allclose(s,read('SmallBoth',t),atol=2.e-6,rtol=4.e-6)
                assert np.array_equal(np.argsort(s),np.argsort(read('SmallBoth',t)))
            gap=small[y,None]-small[None,~y]
            diff=s[y,None]-s[None,~y]
            if name=='Pool4':old=(diff>0)+.5*(diff==0)
            if name=='Ref4':before=(diff>0)+.5*(diff==0)
            val=(diff>0)+.5*(diff==0)
            d=val-old if name!='Ref4' else val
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
            rows.append(dict(product=c,ref=t,arm=name,auc=100*val.mean(),branch_auc=100*((gap>0)+.5*(gap==0)).mean(),ap=100*average_precision_score(y,s),
                 pro=native_pro(h,bg,j,w,ends),normal_peak=small[~y].mean(),fpr90=100*(s[~y]>=cut).mean(),
                 retained=100*np.mean(retained),coverage=100*coverage[y].mean(),missed=((coverage>=.5)&(s<=np.median(s[~y]))).sum(),
                 corrected=100*np.maximum(0,d).mean(),introduced=100*np.maximum(0,-d).mean()))
            if name=='Pool4':
                rows[-2].update(corrected=100*np.maximum(0,before-old).mean(),introduced=100*np.maximum(0,old-before).mean())
            images+= [dict(product=c,ref=t,arm=name,i=i,bad=int(y[i]),score=s[i],branch=small[i],coverage=coverage[i]) for i in range(64)]
    save(dest/(c+'.images.csv'),images)
    save(dest/(c+'.metrics.csv'),rows)
    print('Image and AUPRO',c,flush=True)
    with (root.parent/'R16/maps'/(c+'.metrics.csv')).open() as fp:
        original={(r['arm'],int(r['ref'])):r for r in csv.DictReader(fp)}
    for row in rows:
        if row['arm'] in arms[:3]:
            oldrow=original[row['arm'],row['ref']]
            for key in ['auc','ap','pro','retained','coverage','branch_auc']:
                assert abs(float(oldrow[key])-row[key])<1.e-6
            row['pixel']=float(oldrow['pixel'])
            continue
        z=scores[row['ref'],arms.index(row['arm'])]
        row['pixel']=pixels(score448(z.reshape(-1,32,32)),bg,j,w)
    save(dest/(c+'.metrics.csv'),rows)
    print('Native pixel ranks',c,flush=True)
if __name__=='__main__':
    assert (dest/'check.json').exists()
    with ProcessPoolExecutor(4) as pool:list(pool.map(one,sources))
