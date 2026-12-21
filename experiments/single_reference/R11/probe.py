"""Mechanism diagnostic only, using the pretrained patch projection before attention."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',OMP_NUM_THREADS='4')
import numpy as np, json, csv, sys, struct, io,hashlib
from pathlib import Path as P
from PIL import Image
from scipy.stats import rankdata
os.chdir(P(__file__).parent)
def load():
    path=P('../weights/model.safetensors')
    with path.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()=='edccedab2c4e164e80833096de89a32a6e8d7365870499a066a61dbc8894b42b'
    with path.open('rb') as f:
        n=struct.unpack('<Q',f.read(8))[0]
        cfg=json.loads(f.read(n))
        def arr(k):
            d=cfg['embeddings.patch_embeddings.projection.'+k]
            assert d['dtype']=='F32'
            a,b=d['data_offsets'];f.seek(n+8+a)
            return np.frombuffer(f.read(b-a),dtype='<f4').reshape(d['shape'])
        return arr('weight').reshape(1024,-1),arr('bias')
W,bias=load()
I=np.arange(1024)
far=np.maximum(abs(I[:,None]//32-I//32),abs(I[:,None]%32-I%32))>2
def proj(p):
    with Image.open(p) as im:
        a=np.asarray(im.convert('RGB').resize((448,448),Image.Resampling.BICUBIC))
    a=((a/255.).astype('f')-np.array([.485,.456,.406],'f'))/np.array([.229,.224,.225],'f')
    z=a.reshape(32,14,32,14,3).transpose(0,2,4,1,3).reshape(1024,-1)@W.T+bias
    return z/np.maximum(1e-9,np.linalg.norm(z,axis=-1)[:,None])
def nearest(q):
    a=1-q@q.T
    a[~far]=np.inf
    return np.argmin(a,axis=1),np.min(a,axis=1)
def auc(y,s):
    n=y.sum()
    return (rankdata(s)[y].sum()-n*(n+1)/2)/(n*(len(s)-n))
with open('probe.csv','w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['category','ref','image','defect_cells','both_defect','expected_by_chance','weight_fg','weight_bg','weight_both','weight_normal','risk_auc','residual_auc'])
    for c in P('COHORT.txt').read_text().split():
        d=P('inputs')/c/'images'; gt=P('truth')/c
        refs=[proj(d/f'support_{i:03d}.JPG') for i in range(5)]
        rad=[np.quantile(nearest(r)[1],.95) for r in refs]
        for j in range(64):
            p=gt/f'{j}.png'
            if not p.exists():continue
            q=proj(d/f'test_{j:03d}.JPG')
            idx,delta=nearest(q)
            # Predictions precede the mask comparison. Equal weight per abnormal image.
            est=[]
            for r,rr in zip(refs,rad):
                dist=1-q@r.T
                worst=np.maximum(dist,dist[idx]).min(axis=1)
                w=np.minimum(1,rr/np.maximum(worst,1.e-7))**2
                est.append((w,dist.min(axis=1)))
            with Image.open(p) as m:
                mask=np.asarray(m.resize((32,32),Image.Resampling.BOX)).ravel()>0
            if not mask.any() or mask.all():continue
            both=mask & mask[idx]
            normal=(~mask)&~mask[idx]
            chance=(far[mask][:,mask].sum(1)/far[mask].sum(1)).mean()
            for i,(w,dist) in enumerate(est):
                writer.writerow([c,i,j,mask.sum(),both.sum(),chance,w[mask].mean(),w[~mask].mean(),
                                 w[both].mean() if both.any() else '',w[normal].mean() if normal.any() else '',
                                 auc(mask,1-w),auc(mask,dist)])
        print('PASS probe',c,flush=True);f.flush()
