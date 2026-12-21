"""Only called in the evaluation pass. Pixel AUC is an exact weighted rank statistic."""
import numpy as np,torch,cv2,hashlib,json
from PIL import Image
from sklearn.metrics import roc_auc_score,average_precision_score
from native_tools import cells,component_cells,background,native_pro
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def geometry(root,c):
    gt=root/'truth'/c
    meta=json.loads((gt/'index.json').read_bytes())
    assert [x['sha256'] for x in meta]==[s.split()[0] for s in (root/'inputs'/c/'selected.sha256').read_text().splitlines()]
    y=np.array([x['bad'] for x in meta[5:]],bool)
    shapes=[];pos=[];mass=[];cnt=[];owners=[]
    for i,r in enumerate(meta[5:]):
        shapes.append(r['shape'][::-1])
        if not y[i]:continue
        p=gt/f'{i}.png';assert sha(p)==r['mask_sha256']
        a=np.asarray(Image.open(p))>0
        assert a.shape==tuple(shapes[-1])
        j,w,n=component_cells(a,448,i*448*448)
        pos.append(j);mass.append(w);cnt.append(n)
        # A cell may intersect multiple native connected components.
        z,wt,sz=component_cells(a,32,0)
        owners.append((i,z,wt,np.r_[0,np.cumsum(sz)]))
    ii=np.concatenate(pos);mm=np.concatenate(mass)
    bg=background(shapes,448,ii,mm)
    cpu=bg,ii,mm,np.r_[0,np.cumsum(np.concatenate(cnt))]
    jj,inv=np.unique(ii,return_inverse=True)
    gpu=[torch.as_tensor(x,device='cuda') for x in [bg,jj,np.bincount(inv,weights=mm)]]
    return y,cpu,gpu,owners,np.r_[0,np.cumsum([len(p) for p in pos])]
def pixel_auc(h,gpu):
    # For each background cell count foreground pixels scoring higher, with half for ties.
    bg,j,w=gpu
    values,idx=h[j].sort()
    counts=torch.nn.functional.pad(w[idx].cumsum(0),(1,0))
    total=torch.zeros((),device=h.device,dtype=torch.float64)
    for v,b in zip(h.split(2097152),bg.split(2097152)):
        lo=torch.searchsorted(values,v)
        hi=torch.searchsorted(values,v,right=True)
        total+=((counts[-1]-.5*(counts[lo]+counts[hi]))*b).sum()
    return float(100*total/(counts[-1]*bg.sum(dtype=torch.int64)))
def locate(geo,h,base):
    y,g,gpu,owners,bounds=geo
    bg,j,w,_=g
    a=h.detach().cpu().numpy().reshape(-1)
    fg=a[j];q=base[j]
    pro=native_pro(a,*g)
    cut=h.flatten(1).topk(2007).values
    peak=cut[:,-1].cpu().numpy()
    hot=cut.mean(1).cpu().numpy()
    coverage=np.zeros(64);signal=np.zeros(64);retain=[]
    for i,k,l in zip(np.flatnonzero(y),bounds[:-1],bounds[1:]):
        weights=w[k:l].astype('d')
        coverage[i]=np.average(fg[k:l]>=peak[i],weights=weights)
        signal[i]=np.average(fg[k:l],weights=weights)
        retain.append(np.average(np.minimum(fg[k:l],q[k:l]),weights=weights)/max(1.e-8,np.average(q[k:l],weights=weights)))
    return dict(pro=pro,pixel=pixel_auc(h.flatten(),gpu),normal_peak=float(hot[~y].mean()),
                retained=100*np.mean(retain),fgmean=signal[y].mean(),coverage=100*coverage[y].mean()),coverage
def classification(y,s,cov):
    kth=int(np.ceil(.90*y.sum()))
    threshold=np.sort(s[y])[-kth]
    return dict(auc=100*roc_auc_score(y,s),ap=100*average_precision_score(y,s),
                fpr90=100*np.mean(s[~y]>=threshold),located=int((cov>=.5).sum()),
                missed=int(((cov>=.5)&(s<=np.median(s[~y]))).sum()))
def edges(owners,donor,base,free):
    # Aggregate within each connected defect only. Mask intersection is a diagnostic proxy.
    out=[]
    for i,idx,wt,cuts in owners:
        d=donor[i]
        gap=(base[i]-free[i]).clip(min=0)
        support=np.zeros(1024,bool);support[idx]=True
        total=same=other=0.;touched=count=0
        for a,b in zip(cuts[:-1],cuts[1:]):
            p=idx[a:b];v=wt[a:b].astype('d')*gap[p]
            hit=np.isin(d[p],p)
            same+=v[hit].sum();total+=v.sum()
            other+=v[~hit&support[d[p]]].sum()
            count+=1;touched+=int((v[hit]>0).any())
        out.append(dict(i=i,total=float(total),within_component=float(same),different_component=float(other),
                   touched=touched,components=count))
    return out
