from inputs import *
from energy import compute,median
from main5 import compete
from barrier import link
import fixed as ruleB
from trust import take
import cv2
cv2.setNumThreads(1)
def cut(a,data,t):
 c,j,g,v,u,hg,hj,e,th,w=a
 m,b=ruleB.predict(a,data['cal'][t,0],data['valid'])
 prev=m['Bilateral'];top=b['top']
 new=np.where((hg<=median(c))&(np.minimum(c,take(c,g))==hg),top,prev)
 return new,b
def replace(a,c2,linkage=True):
 c,j,g,v,u,hg,hj,e,th,w=a
 if linkage:hg,hj=link(c2,g,j)
 return c2,j,g,v,u,hg,hj,e,th,w
def maps(cat):
 d=load('grids/'+cat+'.npz'); z=base(cat)
 return z,d
def wait(cat):
 while not Path('data',cat+'.npz').exists():time.sleep(1)
 return load('data/'+cat+'.npz')
def summarize(row):
 import pandas as pd
 df=pd.DataFrame(row)
 print(df.groupby('model').agg(low=('auc','min'),avg=('auc','mean'),recall=('recall','mean'),hits=('hits','mean')).round(3).to_string(),flush=True)
 return df
def eval0(x,y,gm):
 x=x.astype('f')
 n=len(x); s=x.reshape(n,-1);k=10
 q=np.argpartition(s,-k,axis=1)[:,-k:];p=np.take_along_axis(s,q,axis=1).mean(1)
 neg=p[~y];pos=p[y]
 diff=pos[:,None]-neg
 hits=np.take_along_axis(gm.reshape(n,-1),q,axis=1).max(1)
 vv=x[gm==0]
 th=np.partition(vv,int(.99*len(vv)))[int(.99*len(vv))]
 hit=((x>=th)*gm).sum((1,2))[y]/gm.sum((1,2))[y]
 return dict(auc=100*((diff>0)+.5*(diff==0)).mean(),recall=100*hit.mean(),hits=int(hits[y].sum()))
def masks(cat):
 root,_,_,_=jobs()[cat]
 gt=np.load(root/'runs'/cat/'labels.npz')['gt']
 return gt.any((1,2)),gt.reshape(len(gt),32,14,32,14).max((2,4))
def test(cat):
 import cooccur
 z,d=maps(cat);y,gm=masks(cat)
 w=wait(cat)
 pc=load('prior/maps/'+cat+'.npz');rows=[]
 for t in range(5):
  a=compute(z,d,t)
  x,b=cut(a,d,t)
  q=w['query'][t].astype('f')
  pk=cooccur.fields(pc['partition'][t],pc['corrected_id'][t])
  v={'Cut':x,'C':a[0],'U':a[4],'V':a[3],'E':a[-3],'ID':pk['surprise'],'ID0':pk['marginal'],'DI':pk['lift']}
  for i,tag in enumerate(['M','P','L']):
   v[tag]=q[:,:,i].mean(1)
   v[tag+'fine']=q[:,:2,i].mean(1)
   v[tag+'coarse']=q[:,-2:,i].mean(1)
   v[tag+'sc']=q[:,:,i].max(1)
  for j,tag in enumerate(['N','R']):
   v[tag]=w['plain'][j,:,:,0].astype('f').mean(1)
  for m,f in v.items():rows.append(dict(category=cat,trial=t,model=m,**eval0(f,y,gm)))
 tab=summarize(rows);tab.to_csv('tables/pilot_'+cat+'.csv',index=False)
if __name__=='__main__':test(sys.argv[1])
