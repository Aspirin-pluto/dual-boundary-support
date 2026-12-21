"""Run on one idle GPU. Seal and replay every prediction before mask-based scoring."""
import sys,os,hashlib,json,time
from pathlib import Path as P
import numpy as np,torch,cv2,pandas as pd
from forward import runmod
from reuse import base7
from native_tools import score448
from policy import alternatives,image_total
import metrics as eval13
from metrics import sha
cv2.setNumThreads(1);torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.deterministic=True
c=sys.argv[1]
src=P(os.environ['A']);root=P(os.environ['R14'])
out=root/'out'/c;out.mkdir(exist_ok=True)
cache=src/'records'/c
receipts=json.loads((cache/'sealed.json').read_text())
model=runmod(c)
inputs=model.build(c)
layers=np.load(root/'evidence'/(c+'.npy'))
assert layers.shape==(5,4,64,1024)
assert torch.cuda.is_available() and torch.cuda.device_count()==1
device=torch.cuda.get_device_name(0)
print(c,device,torch.__version__,os.environ['CUDA_VISIBLE_DEVICES'],flush=True)
def gpu(x):return torch.from_numpy(np.ascontiguousarray(x)).cuda().float()
def digest(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def dense(grid):
    return score448(grid.reshape(-1,32,32)).reshape(64,448,448)
def score(a):
    return np.array([float(x.ravel()[np.argpartition(x.ravel(),-2007)[-2007:]].mean()) for x in a])
def fetch(t,k):
    n=f'{t}_{k}';p=cache/(n+'.npz')
    assert sha(p)==receipts[n]['score']
    h=np.load(cache/(n+'.npy'))
    assert digest(h)==receipts[n]['heat']
    with np.load(p) as z:s=dict(z)
    return gpu(h),s
def generate(t):
    b,_,grid,_=base7(inputs,t)
    _,j,g,v,u,*rest=b
    donor=np.where(u<v,g,j).reshape(64,-1).astype('int64')
    assert 0<=donor.min() and donor.max()<1024
    freegrid=np.minimum(grid,np.minimum(v,u))
    base,sa=fetch(t,'Base');free,sf=fetch(t,'Free')
    sub=np.load(model.E/'large/cache'/f'aux{t}.npz')['nn'].reshape(64,-1)
    small=[dense(x) for x in layers[t]]
    sw=score(small[0])
    bias=sf['raw']-sf['default']
    np.testing.assert_allclose(bias,np.median(freegrid.reshape(64,-1),axis=1)*receipts[f'{t}_Free']['gate'],atol=.0001)
    yield 'Base',base,sa['default'],None,(donor,grid.reshape(64,-1),freegrid.reshape(64,-1))
    for k in ('Guard','SubspaceAD'):
        h,z=fetch(t,k)
        yield k,h,z['default'],None,None
    h,z=fetch(t,'CosineNN')
    yield 'AnomalyDINO',h,np.partition(sub,-10,axis=1)[:,-10:].mean(1),None,None
    yield 'Free',free,sf['default'],None,None
    yield 'SmallBoth',free,np.sqrt(sf['default']*sw),None,None
    old=np.sqrt(sf['default']*sw)
    mass={}
    for k,h in alternatives(base,free,list(map(gpu,small)),torch.from_numpy(donor).cuda(),t+20261221):
        if k in ('Restore','Mass','Shuffle','RankGap','RankMass','RankShuffle'):
            mass[k]=image_total(h-free).flatten().cpu().numpy()
            target='Restore' if k in ('Mass','Shuffle','Restore') else 'RankGap'
            np.testing.assert_allclose(mass[k],mass[target],rtol=2e-5,atol=.025)
            assert torch.all((h>=free-1.e-4)&(h<=base.maximum(free)+1.e-4))
        raw=score(h.cpu().numpy())
        new=np.sqrt(np.maximum(0.,raw-bias)*sw)
        yield k,h,old,new,None
def seal(h,s,re):
    assert torch.isfinite(h).all() and np.isfinite(s).all() and (re is None or np.isfinite(re).all())
    return [digest(h.cpu().numpy()),digest(s),digest(re) if re is not None else None]
def dump(name,obj):
    p=out/name
    p.with_suffix('.tmp').write_text(json.dumps(obj,sort_keys=True))
    p.with_suffix('.tmp').replace(p)
@torch.inference_mode()
def run():
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    start=time.monotonic();sealed={}
    for t in range(5):
        for k,h,s,re,edge in generate(t):sealed[f'{t}_{k}']=seal(h,s,re)
        print('sealed',c,t,flush=True)
    torch.cuda.synchronize();duration=time.monotonic()-start
    peak=torch.cuda.max_memory_allocated()/2**20
    dump('sealed.json',sealed)
    # Annotations become accessible to evaluation only after all five prediction sets are fixed.
    geo=eval13.geometry(src,c);y=geo[0]
    rows=[];images=[];edges=[]
    for t in range(5):
        for k,h,s,re,edge in generate(t):
            assert sealed[f'{t}_{k}']==seal(h,s,re)
            if k=='Base':
                base=h.cpu().numpy().ravel()
                edges.extend([dict(product=c,ref=t,**x) for x in eval13.edges(geo[3],*edge)])
                free_eval=fetch(t,'Free')[0].flatten()
                # common diagnostic threshold at Free's 1 percent native background rate
                values=free_eval.sort(descending=True)
                bg=geo[2][0].long()
                n=(bg[values.indices].cumsum(0,dtype=torch.int64)<.01*bg.sum(dtype=torch.int64)).sum()
                cut=values.values[n].clone()
                del values,bg
            if k!='SmallBoth':local,cov=eval13.locate(geo,h,base)
            else:assert sealed[f'{t}_Free'][0]==sealed[f'{t}_SmallBoth'][0]
            row=dict(product=c,ref=t,arm=k,**local,**eval13.classification(y,s,cov))
            fresh=s if re is None else re
            row.update({'re_'+field:val for field,val in eval13.classification(y,fresh,cov).items()})
            if k not in ('SubspaceAD','AnomalyDINO'):
                z=h.flatten()
                bg,ii,wt=geo[2]
                restored=(z-free_eval).clamp_min(0)
                row.update(bg_at_cut=float(100*((z>cut)*bg).sum(dtype=torch.float64)/bg.sum(dtype=torch.float64)),
                     fg_add=float((restored[ii]*wt).sum()/wt.sum()),bg_add=float((restored*bg).sum(dtype=torch.float64)/bg.sum(dtype=torch.float64)))
            else:row.update(bg_at_cut=None,fg_add=None,bg_add=None)
            rows.append(row)
            images.append(pd.DataFrame(dict(product=c,ref=t,arm=k,i=np.arange(64),bad=y.astype(int),coverage=cov,fixed=s,recomputed=fresh)))
        print('evaluated',c,t,flush=True)
    for name,df in [('images',pd.concat(images)),('edges',pd.DataFrame(edges)),('metrics',pd.DataFrame(rows))]:
        df.to_csv(out/(name+'.csv'),index=False)
    files={n:sha(out/n) for n in ['sealed.json','images.csv','edges.csv','metrics.csv']}
    dump('done.json',dict(device=device,uid=os.environ['CUDA_VISIBLE_DEVICES'],torch=torch.__version__,cuda=torch.version.cuda,
         elapsed_s=time.monotonic()-start,seal_s=duration,peak_mib=peak,rows=len(rows),files=files,manifest=sha(root/'r14.sha256')))
    print('PASS',c,len(rows),'rows',flush=True)
if __name__=='__main__':run()
