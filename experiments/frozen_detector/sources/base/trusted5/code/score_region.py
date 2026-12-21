from inputs import *
import pandas as pd
from evaluation3 import assess,background,components
from measures5 import setup,measure
from trust import inputs,hard
from rule import predict
def prepare(root,cat,ds):
 gt=np.load(root/'runs'/cat/'labels.npz')['gt']
 y=gt.any((1,2));reg=components(gt);del gt
 g=load(root/'geometry'/(cat+'.npz'))
 geo=(background(g['shape'],448,g['positions'],g['mass']),g['positions'],g['mass'],g['boundaries'])
 scene=pd.read_csv(root/'runs'/cat/'test.csv',dtype=dict(scene=str)).scene.to_list()
 if cat=='mt':
  groups=json.load(open(B/'mt3/mt_groups.json'));scene=[groups[t] for t in scene]
 return y,reg,geo,scene
def run(cat,which):
 folder=Path('results',which,cat);folder.mkdir(parents=True,exist_ok=True)
 if (folder/'runs.csv').exists():return
 root,ds,refs,qs=jobs()[cat];z=base(cat)
 if which!='previous':
  while not Path('grids',cat+'.npz').exists():time.sleep(2)
  with np.load(Path('grids',cat+'.npz')) as u:data={k:u[k] for k in ('cal','valid','info')}
 ctx=setup(root,cat);y,reg,geo,scene=prepare(root,cat,ds)
 assert np.all(y==~ctx.normal)
 rows=[];ims=[];met=[]
 log('begin',cat,which)
 old=pd.read_csv(B/'context3/tables/confirmation/all_images.csv.gz',dtype=dict(scene=str))
 old=old[old.category==cat]
 for t,ref in enumerate(refs):
  c,j,v,b=inputs(z,t)
  if which=='hard':maps=hard(z,data,t)
  elif which=='previous':
   n=z['nearest'].reshape(c.shape);u=z['baseline'].reshape(c.shape)
   maps={'Joint':(np.minimum(c,u),n),'Blind':(b,j),'C':(c,np.full_like(j,-1))}
   if t>=5:maps['Proposed']=(predict(c,z),None)
  elif which=='region':
   from region import region
   maps,_=region(z,data,t)
  elif which=='coupled':
   from coupling import coupled
   maps,_=coupled(z,data,t)
  else:
   from main5 import models
   maps=models(z,data,t,which)
  for name,(x,idx) in maps.items():
   a=dict(dataset=ds,category=cat,trial=t,model=name)
   if idx is not None:met.append({**a,**measure(ctx,c,x,idx)})
   if which=='previous' and t<5:continue
   vals,s,_=assess(x,y,reg,geo)
   rows.append(dict(**a,reference=ref.name,**vals))
   ims.append(pd.DataFrame(dict(**a,image=np.arange(len(y)),scene=scene,y=y.astype(int),score=s)))
  log(which,cat,t)
 if ims:pd.concat(ims).to_csv(folder/'images.csv.gz',index=False,compression={'method':'gzip','mtime':0})
 if met:pd.DataFrame(met).to_csv(folder/'measures.csv',index=False)
 pd.DataFrame(rows,columns=['dataset','category','trial','model','reference','auroc','pro01','native01']).to_csv(folder/'runs.csv',index=False)
 log('end',cat,which)
if __name__=='__main__':
 for k in sys.argv[2:]:run(k,sys.argv[1])
