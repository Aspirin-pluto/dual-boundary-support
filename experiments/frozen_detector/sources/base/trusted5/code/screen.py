"""Development diagnostics only. Low-resolution approximation for quick screening, never reported as a final metric."""
from inputs import *
from trust import *
import pandas as pd,cv2
cv2.setNumThreads(1)
def prep(cat):
 root,ds,refs,qs=jobs()[cat]
 z=base(cat)
 gt=np.load(root/'runs'/cat/'labels.npz')['gt']
 y=gt.any((1,2));gm=gt.reshape(len(gt),32,14,32,14).max((2,4)).astype('f');del gt
 data=load(Path('grids',cat+'.npz'))
 return z,data,y,gm
def evalfast(x,y,gm):
 x=x.astype('f');a=np.stack([cv2.resize(b,(96,96),interpolation=cv2.INTER_LINEAR) for b in x]).reshape(len(x),-1)
 s=np.partition(a,-92,axis=1)[:,-92:].mean(1)
 d=s[y,None]-s[~y]
 region=(x[y]*gm[y]).sum((1,2))/gm[y].sum((1,2))
 neg=x[gm==0];thr=np.partition(neg,int(.99*len(neg)))[int(.99*len(neg))]
 hit=(((x[y]>=thr)*gm[y]).sum((1,2))/gm[y].sum((1,2))).mean()
 return dict(auc=100*((d>0)+.5*(d==0)).mean(),recall=100*hit)
def median(x):return np.median(x,axis=(1,2),keepdims=True)
def local(x,r=5):return np.stack([cv2.blur(a,(r,r)) for a in x])
def dev(z,data,t):
 c,j,v,b=inputs(z,t);u=z['baseline'].reshape(c.shape);g=z['nearest'].reshape(c.shape)
 info=data['info'][t];cal=data['cal'][t]
 valid=data['valid']
 e,a,sh,q,mu,l,r=[expand(x,valid) for x in info.transpose(1,0,2)]
 th=np.quantile(cal[0],.95)
 ok=take(e,j)<=th
 h=np.where(ok,b,c)
 cef=np.maximum(0.,e-q)
 out={'C':c,'Blind':b,'Joint':np.minimum(c,u),'U':u,'AcceptEdge':h,'RawLocation':a,'FullLocation':e,'CoherentLocation':sh,'Contrast':cef}
 # Different ways to predict an expected normal background score for the recipient.
 m=median(b)
 bg=local(b)
 out['TailSub']=np.maximum(0.,b-m)
 out['TailRatio']=b/np.maximum(.01,m)
 out['LocalSub']=np.maximum(0.,b-bg)
 out['LocalRatio']=b/np.maximum(.01,bg)
 # Calibrate using reference-consistent regions, without labels.
 trust=(e<=th).astype('f')
 d=(b*trust).sum((1,2),keepdims=True)/np.maximum(1.,trust.sum((1,2),keepdims=True))
 out['Verified']=b/(d+1.e-6)
 out['ContextSub']=np.maximum(0.,b-d)
 return out
def run(cat,which):
 while not Path('grids',cat+'.npz').is_file():time.sleep(2)
 z,data,y,gm=prep(cat);rows=[]
 fun=dev
 if which!='dev':
  from explore import explain
  fun=explain
 for t in range(5):
  for m,x in fun(z,data,t).items():
   rows.append(dict(category=cat,trial=t,model=m,**evalfast(x,y,gm)))
  log(cat,t)
 a=pd.DataFrame(rows);a.to_csv(Path('results',which+'_'+cat+'.csv'),index=False)
 print(a.groupby('model').agg(worst=('auc','min'),avg=('auc','mean'),maskhit=('recall','mean')).round(2).to_string(),flush=True)
if __name__=='__main__':
 for c in sys.argv[2:]:run(c,sys.argv[1])
