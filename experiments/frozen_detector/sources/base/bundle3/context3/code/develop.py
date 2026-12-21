"""Development uses only AD2/LOCO products already seen in previous rounds."""
from io3 import *
import cv2,pandas as pd
from check import components,replay
cv2.setNumThreads(1)
def grid(v):return v.reshape(-1,32,32)
def alternatives(c,u,d):
 # A larger exclusion radius is a confound for Outer; Far spans its identical pool.
 j=np.minimum(c,u)
 ans={'C':c,'Joint':j,'Fixed':.5*c+.5*u,'Far':np.minimum(c,grid(d['2center']))}
 for r,name in [('1','Inside'),('2','Outer')]:
  v=grid(d[r+'cost'][:,:,0])
  w=grid(d[r+'cost'][:,:,:8].min(2))
  ans[name]=np.minimum(c,v);ans[name+'8']=np.minimum(c,w)
 return ans
def run():
 for folder in ['reliable','holdout']:
  root=Path('..',folder)
  for cat,_ in jobs(folder):
   f=Path('dev',cat+'.csv')
   if f.exists():continue
   wait(dest(cat))
   with np.load(dest(cat)) as z:d={k:z[k] for k in ['1cost','2cost','2center']}
   reg=components(np.load(root/'runs'/cat/'labels.npz')['gt'])
   u=.5*np.load(root/'dev'/(cat+'_self.npz'))['near']
   rows=[]
   for i in range(5):
    c=np.load(root/'runs'/cat/str(i)/'paired.npz')['extra']
    ctrl=pd.read_csv(root/'runs'/cat/str(i)/'metrics.csv').set_index('model')
    for name,x in alternatives(c,u,d).items():
     auc,pro=replay(x,reg)
     if name in ctrl.index:
      assert abs(ctrl.at[name,'auroc']-auc)<1.e-6 and abs(ctrl.at[name,'pro01']-pro)<1.e-6
     rows.append(dict(dataset=folder,category=cat,trial=i,model=name,auroc=auc,pro01=pro,
         share=(x<c).mean(),attenuation=(c-x).mean()))
   pd.DataFrame(rows).to_csv(f.with_suffix('.w'),index=False);f.with_suffix('.w').replace(f)
   emit('scored',cat)
def show():
 p=list(Path('dev').glob('*.csv'))
 if not p:return
 e=pd.concat([pd.read_csv(f) for f in p]);g=e.groupby(['dataset','category','model'])
 v=g[['auroc','pro01','share','attenuation']].mean();v['worst']=g.auroc.min()
 print(v.groupby(level=[0,2]).mean().round(3).to_string())
 print(v.worst.unstack().round(2).to_string())
if __name__=='__main__':
 if len(sys.argv)==1:run()
 show()
