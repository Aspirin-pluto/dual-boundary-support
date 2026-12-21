from reserve import *
from contrast import contrast
from layout import layout,lquad
from ratio import balanced,bquad
from score_region import prepare
from evaluation3 import native_pro,roc_auc_score,scores
from check import area
import dense8,pandas as pd

def dense(a):
 assert a.shape[1:] in [(32,32),(64,64)] and np.isfinite(a).all() and (a>=0).all()
 out=np.empty((len(a),448,448),np.float32)
 for plane,dst in zip(a,out):
  cv2.GaussianBlur(cv2.resize(plane,(448,448),interpolation=cv2.INTER_LINEAR),(3,3),4.,dst=dst)
 return out
def pro(x,reg):
 pos=[];x=x.reshape(len(reg),-1)
 for i,rs in enumerate(reg):
  for loc in rs:
   pos.append(x[i,loc])
   x[i,loc]=-np.inf
 neg=x.size-sum(map(len,pos))
 ranks=((1.-np.linspace(0,.01,301)[1:])*(neg-1)).astype(np.int64)
 k=neg-ranks[-1];tmp=x.reshape(-1);tmp.partition(len(tmp)-k)
 tail=tmp[-k:];tail.sort()
 cuts=tail[ranks-ranks[-1]];counts=k-np.searchsorted(tail,cuts,side='left')
 counts[cuts==tail[0]]+=np.count_nonzero(tmp[:-k]==tail[0])
 return area(cuts,counts/neg,pos)
def assess(a,y,reg,geo,ctx):
 x=dense(a[0])+dense(a[1]) if isinstance(a,tuple) else dense(a)
 s=scores(x);per=[]
 p=native_pro(x.ravel(),*geo,details=per)
 assert abs(p-np.mean(per))<1e-7
 q={};sm=dense8.evaluate(ctx,x,s,per,details=q)
 val=dict(auroc=100*roc_auc_score(y,s),pro01=pro(x,reg),native01=p)
 assert abs(sm['all_auroc']-val['auroc'])<1.e-6
 return val,s,per,sm,q
def check_baseline(c,t,x,y,reg,geo,ctx):
 test,s,per,sm,q=assess(x,y,reg,geo,ctx)
 old=Path('../appearance7/balanced',c,str(t))
 a=pd.read_csv(old/'runs.csv').query("model=='Calibrated'").iloc[0]
 ob=pd.read_csv(old/'images.csv.gz',float_precision='round_trip').query("model=='Calibrated'")
 assert (s==ob.score.to_numpy()).all() and (q['overlap']==ob.overlap.to_numpy()).all()
 for k,v in {**test,**sm}.items():assert np.isclose(v,a[k],atol=1e-7,rtol=0,equal_nan=True),(c,k,v,a[k])
 log('verified',c,t)
def run(c,mode='results'):
 root,ds,refs,qs=jobs()[c];n=len(refs)
 feat=Path('quad' if mode in ('control','matched','lquad','bquad') else 'tiles',c+'.npy')
 while not feat.exists():time.sleep(3)
 Z=np.load(feat).astype('f')
 assert len(Z)==n+len(qs)
 M=model7(c)
 y,reg,geo,scene=prepare(root,c,ds)
 ctx=dense8.setup(root,c);assert np.array_equal(ctx.positive,y)
 for t in range(n):
  out=Path(mode,c,str(t));out.mkdir(exist_ok=True,parents=True)
  if (out/'runs.csv').exists():continue
  b,x,T,o=base7(M,t)
  if mode=='results' and t==0:check_baseline(c,t,x,y,reg,geo,ctx)
  rows=[];ims=[];rr=[]
  fn=dict(results=frozen,control=quadrant,soft=reliable,reserve=reserve,matched=contrast,layout=layout,lquad=lquad,balance=balanced,bquad=bquad)[mode]
  for name,H in fn(b,x,T,o,Z[n:],Z[t]):
   vals,s,per,sm,q=assess(H if isinstance(H,tuple) else H.astype('f'),y,reg,geo,ctx)
   key=dict(dataset=ds,category=c,trial=t,model=name)
   th=np.sort(s[y])[-int((95*y.sum()+99)//100)]
   fp=(s[~y]>=th).sum()
   rows.append(dict(**key,**vals,**sm,fp=fp,fpr=100*fp/np.sum(~y),threshold_eval=th,weight=o[-1]))
   ims.append(pd.DataFrame(dict(**key,image=np.arange(len(y)),scene=scene,y=y.astype(int),small=ctx.small_image,mixed=ctx.mixed_image,score=s,hit=q['hit'],overlap=q['overlap'],alert=s>=th)))
   rr.append(pd.DataFrame(dict(**key,image=ctx.owner,region=np.arange(len(per)),small=ctx.small,tiny=ctx.tiny,hit=q['region_hit'],native01=per)))
   log(c,t,name,*[round(v,3) for v in vals.values()],sm['small_hits'])
  for name,v in [('images',ims),('regions',rr)]:
   pd.concat(v).to_csv(out/(name+'.csv.gz'),index=False,compression=dict(method='gzip',mtime=0))
  pd.DataFrame(rows).to_csv(out/'runs.tmp',index=False);(out/'runs.tmp').replace(out/'runs.csv')
 log('end',c)
if __name__=='__main__':
 for c in sys.argv[2:]:run(c,sys.argv[1])
