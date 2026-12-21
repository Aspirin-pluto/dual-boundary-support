"""Two limits of evidence. Calibrate the maximum ordinary advantage of a normal fit.
Never let a self edge be the only explanation of two previously unexplained patches."""
from develop import *
from graph import path
Q=(np.arange(32)[:,None]//16)*2+(np.arange(32)[None,:]//16)
def gap(c,u):
 x=u-c
 t=np.stack([np.median(x[:,Q!=j],axis=1) for j in range(4)],axis=1)
 return np.maximum(t[:,Q],0)
def candidates(c,u,ix):
 j=np.minimum(c,u);a=path(c,[(u.reshape(len(c),-1),ix.reshape(len(c),-1))])
 g=gap(c,u);b=np.maximum(u-g,0)
 # Below b, the reference explains more than the typical cross-quadrant gain.
 # Alternative dual calibration moves the apparent trust gain to the terminal.
 return {'Floor':np.maximum(j,b),'RootFloor':np.maximum(a,b),
         'RootShift':path(c+g,[(u.reshape(len(c),-1),ix.reshape(len(c),-1))])}
def run_b():
 for folder in ['reliable','holdout']:
  root=Path('..',folder)
  for cat,_ in jobs(folder):
   f=Path('dev_bound',cat+'.csv')
   if f.exists():continue
   reg=components(np.load(root/'runs'/cat/'labels.npz')['gt'])
   a=np.load(root/'dev'/(cat+'_self.npz'));u=.5*a['near'];ix=a['index']
   rows=[]
   for i in range(5):
    c=np.load(root/'runs'/cat/str(i)/'paired.npz')['extra']
    for name,x in candidates(c,u,ix).items():
     auc,pro=replay(x,reg)
     rows.append(dict(dataset=folder,category=cat,trial=i,model=name,auroc=auc,pro01=pro,
         share=(x<c).mean(),attenuation=(c-x).mean()))
   pd.DataFrame(rows).to_csv(f,index=False)
   emit('scored',cat)
def show_b():
 e=pd.concat([pd.read_csv(f) for f in Path('dev_bound').glob('*.csv')])
 g=e.groupby(['dataset','category','model']);v=g[['auroc','pro01','share','attenuation']].mean();v['worst']=g.auroc.min()
 print(v.groupby(level=[0,2]).mean().round(3).to_string())
if __name__=='__main__':
 if len(sys.argv)==1:run_b()
 show_b()
