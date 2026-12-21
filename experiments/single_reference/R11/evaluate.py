"""Run only after all categories have sealed predictions."""
from pathlib import Path as P
import sys,json,hashlib,os,zipfile
import numpy as np,pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(P('run/work/bundle3/externalfit/code').resolve()))
from native_tools import background,component_cells,native_pro
base=P('records')
cats=P('COHORT.txt').read_text().split()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(c):
    d=base/c
    meta=json.loads((d/'sealed.json').read_text())
    g=P('truth')/c
    rows=json.loads((g/'index.json').read_text())
    assert [r['sha256'] for r in rows]==[s.split()[0] for s in (P('inputs')/c/'selected.sha256').read_text().splitlines()]
    y=np.array([r['bad'] for r in rows[5:]],dtype=bool)
    shapes=[];pos=[];masses=[];counts=[]
    D=448**2
    for i,r in enumerate(rows[5:]):
        shapes.append(r['shape'][::-1])
        if y[i]:
            p=g/f'{i}.png'
            assert sha(p)==r['mask_sha256']
            mask=np.asarray(Image.open(p))>0
            assert mask.shape==tuple(shapes[-1])
            indices,mass,cnt=component_cells(mask,448,i*D)
            pos.append(indices);masses.append(mass);counts.append(cnt)
    ii=np.concatenate(pos);mm=np.concatenate(masses)
    bg=background(shapes,448,ii,mm)
    geo=bg,ii,mm,np.r_[0,np.cumsum(np.concatenate(counts))]
    summary=[];details=[]
    for key,v in meta.items():
        ref,arm=key.split('_')
        path=d/(key+'.npz')
        assert sha(path)==v['score']
        with np.load(path) as z: scores=dict(z)
        h=np.load(d/(key+'.npy'),mmap_mode='r')
        assert hashlib.sha256(h).hexdigest()==v['heat']
        pro=native_pro(h.ravel(),*geo)
        peak=np.partition(h.reshape(64,-1),-2007,axis=1)[:,-2007].copy()
        recall=np.zeros(64);fg=np.zeros(64);hit=0
        for i,a,m in zip(np.flatnonzero(y),pos,masses):
            f=h.ravel()[a]
            recall[i]=np.average(f>=peak[i],weights=m)
            fg[i]=np.average(f,weights=m)
        s=scores['default']
        poor=s<=np.median(s[~y])
        summary.append(dict(category=c,ref=int(ref),arm=arm,gate=v['gate'],pro=pro,
              cov=100*recall[y].mean(),located=int((recall>=.5).sum()),miss=int(((recall>=.5)&poor).sum()),
              **{k:100*roc_auc_score(y,a) for k,a in scores.items()}))
        details.append(pd.DataFrame(dict(category=c,ref=int(ref),arm=arm,i=np.arange(64),bad=y.astype(int),
                             coverage=recall,fgmean=fg,poor=poor.astype(int),**scores)))
    pd.DataFrame(summary).to_csv(d/'metrics.csv',index=False)
    pd.concat(details).to_csv(d/'pred.csv.gz',index=False)
    print('VERIFIED',c,len(summary),flush=True)
if __name__=='__main__':
    assert all((base/c/'sealed.json').exists() for c in cats)
    with ProcessPoolExecutor(3) as pool:list(pool.map(check,cats))
    with zipfile.ZipFile('result.tmp','w',compression=zipfile.ZIP_DEFLATED) as z:
        for c in cats:
            for n in ('metrics.csv','pred.csv.gz','sealed.json'):
                z.write(base/c/n,c+'/'+n)
            z.write(P('run/work/transfer27/runs')/c/'large/cache/software.json',c+'/device.json')
        z.write('manifest.sha256')
    P('result.tmp').replace('result.zip')
    print('COMPLETE',sha(P('result.zip')),flush=True)
