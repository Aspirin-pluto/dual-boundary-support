"""Evaluate a frozen score cache. Labels enter only here.
P01 and PRO30 use the same 300 point FPR-grid convention as the supplied evaluator.
The old E1 exact interpolation used a different definition of P01.
"""
from pathlib import Path
import argparse,json,time,hashlib,os
import numpy as np, pandas as pd
from scipy.ndimage import label as cc
from sklearn.metrics import roc_auc_score,average_precision_score
from PIL import Image
import cv2
cv2.setNumThreads(1)
ARMS=['local','glsf05','nn','radius','reflected','directional']
def load_gt(src,ids,n):
 gt=np.zeros((len(ids),n,n),np.uint8)
 keys=[];records=[]
 for i,name in enumerate(ids):
  p=Path(name)
  if p.parent.name=='good': continue
  folder=src/'ground_truth'/p.parent.name
  mask=folder/(p.stem+('_mask.png' if p.suffix.lower()=='.png' else '.png'))
  with Image.open(mask) as pil:
   gt[i]=np.asarray(pil.convert('L').resize((n,n),Image.Resampling.NEAREST))>0
  if not gt[i].any(): raise ValueError('empty resized mask '+str(mask))
  k,num=cc(gt[i],structure=np.ones((3,3),dtype=int))
  for z in range(1,num+1):
   ix=np.flatnonzero(k.ravel()==z)
   keys.append((i,ix))
   records.append(dict(image=name,component=z,pixels=len(ix)))
 return gt,keys,pd.DataFrame(records)
def overlap(neg,reg,f):
 qs=np.linspace(0,f,301)[1:]
 cuts=neg[np.floor((1.-qs)*(len(neg)-1)).astype(int)]
 fp=(len(neg)-np.searchsorted(neg,cuts,'left'))/len(neg)
 per=np.asarray([1.-np.searchsorted(v,cuts,side='left')/len(v) for v in reg])
 t=np.r_[0.,fp];m=np.r_[0.,per.mean(0)]
 idx=np.searchsorted(t,f,'right')
 if t[-1]>f:
  m=np.r_[m[:idx],np.interp(f,t,m)];t=np.r_[t[:idx],f]
 elif t[-1]<f:m=np.r_[m,m[-1]];t=np.r_[t,f]
 return 100*np.trapezoid(m,t)/f,per[:,-1],float(fp[-1]),float(cuts[-1])
def pool(z,n):
 return np.stack([cv2.GaussianBlur(cv2.resize(a.astype('float32'),(n,n),interpolation=cv2.INTER_LINEAR),(3,3),4.) for a in z])
def scores(x):
 k=max(1,int(x.shape[1]*x.shape[2]*.01))
 return np.array([float(np.mean(u.ravel()[np.argpartition(u.ravel(),-k)[-k:]])) for u in x])
def compare(z,y):
 v=z[y.astype(bool),None]-z[None,~y.astype(bool)]
 return np.where(v>0,1.,np.where(v==0,.5,0.))
def evaluate(cat,a):
 root=Path(a.output)/cat
 start=time.perf_counter()
 while not (root/'grids.npz').is_file():
  if not a.watch or time.perf_counter()-start>3600:raise FileNotFoundError(root/'grids.npz')
  time.sleep(3)
 meta=json.loads((root/'fit.json').read_text())['meta'];n=meta['res'];ids=meta['test']
 gt,keys,regdf=load_gt(Path(a.data)/cat,ids,n)
 y=gt.max((1,2)).astype(bool)
 imdf=pd.DataFrame(dict(image=ids,bad=y.astype(int)))
 rows=[]; pairs={}; parts={}
 with np.load(root/'grids.npz') as raw:
  for tag in ARMS:
   z=raw[tag]
   assert z.shape==(len(y),n//14,n//14)
   x=pool(z,n);v=scores(x)
   imdf[tag]=v; pairs[tag]=compare(v,y)
   neg=x[gt==0];neg.sort()
   pos=[np.sort(x[i].ravel()[idx]) for i,idx in keys]
   p01,region,fp,theta=overlap(neg,pos,.01)
   pro=overlap(neg,pos,.30)[0]
   regdf[tag]=region
   # Pair-count AUROC with the usual half credit for ties.
   vals=np.concatenate(pos)
   p_auc=50.*(np.searchsorted(neg,vals,'left').mean()+np.searchsorted(neg,vals,'right').mean())/len(neg)
   r=dict(category=cat,model=tag,test=len(y),anomalies=int(y.sum()),regions=len(keys),
          image_auroc=100*roc_auc_score(y,v),image_ap=100*average_precision_score(y,v),
          pixel_auroc=p_auc,pro30=pro,pro01=p01,region_recall_1pct=100*region.mean(),
          fpr_realized=fp,threshold_1pct=theta)
   assert abs(r['image_auroc']-100*pairs[tag].mean())<1.e-7
   rows.append(r)
   print(cat,tag,'img',round(r['image_auroc'],4),'p01',round(p01,4),'pro30',round(pro,4),flush=True)
   del x,neg
  # Change in winning charts and score. This is descriptive and never used to select inputs.
  correction=raw['directional']-raw['radius']
  active=correction>1.e-6
  assert correction.min()>-1e-5
  flip=raw['directional_id']!=raw['radius_id']
  parts['affected_fraction']=float(active.mean())
  parts['chart_change_fraction']=float(flip.mean())
  parts['affected_in_normal_images']=float(active[~y].mean())
  parts['in_affected_chart_changed']=float(flip[active].mean()) if np.any(active) else None
  # Compare intervention on identical baseline maps on the SAME physical query pixels.
  maps=pool(raw['directional'],n)-pool(raw['radius'],n)
  parts['mean_score_delta_fg']=float(maps[gt==1].mean())
  parts['mean_score_delta_bg']=float(maps[gt==0].mean())
  del maps
 pd.DataFrame(rows).to_csv(root/'metrics.csv',index=False)
 (root/'movement.json').write_text(json.dumps(parts,indent=2))
 # Diagnostic net AUC decomposition and equal-region contribution at fixed FPR.
 comps=[]
 for new,old in [('directional','radius'),('directional','reflected'),('directional','local'),('directional','glsf05'),('directional','nn'),('radius','local')]:
  delta=pairs[new]-pairs[old];dr=(regdf[new]-regdf[old]).to_numpy()
  plus=np.maximum(delta,0);minus=np.maximum(-delta,0)
  imdf.loc[y,new+'_vs_'+old+'_net_pairs']=delta.sum(1)
  imdf.loc[~y,new+'_vs_'+old+'_net_pairs']=delta.sum(0)
  comps.append(dict(category=cat,method=new,control=old,total_pairs=delta.size,
       corrected_pairs=plus.sum(),broken_pairs=minus.sum(),delta_image_auc=100*delta.mean(),
       regions=len(dr),improved_regions=int((dr>1.e-12).sum()),lost_regions=int((dr< -1.e-12).sum()),
       mean_region_gain=100*np.maximum(dr,0).mean(),mean_region_loss=100*np.maximum(-dr,0).mean(),
       net_region_delta=100*dr.mean()))
 pd.DataFrame(comps).to_csv(root/'paired.csv',index=False)
 regdf.to_csv(root/'regions.csv',index=False);imdf.to_csv(root/'images.csv',index=False)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('categories',nargs='+')
 p.add_argument('--data',default='data');p.add_argument('--output',default='results')
 p.add_argument('--watch',action='store_true')
 a=p.parse_args()
 for cat in a.categories:evaluate(cat,a)
