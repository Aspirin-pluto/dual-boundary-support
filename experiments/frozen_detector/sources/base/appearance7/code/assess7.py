from panel import *
from core import score
from score_region import prepare
from evaluation3 import assess
import small7,pandas as pd
def run(cat,method=score,dest='results'):
 root,ds,refs,qs=jobs()[cat];n=len(refs)
 p=Path('evidence',cat+'_nn.npz')
 while not p.is_file():time.sleep(2)
 nn=load(p)['nn']
 iv=load('evidence/'+cat+'.npz')['iv']
 z,data=maps(cat)
 y,reg,geo,scene=prepare(root,cat,ds)
 ctx=small7.setup(root,cat)
 assert np.array_equal(ctx.positive,y)
 log('begin',cat)
 for t in range(n):
  out=Path(dest,cat,str(t));out.mkdir(exist_ok=True,parents=True)
  if (out/'runs.csv').exists():continue
  a=compute(z,data,t);rows=[];ims=[];rr=[]
  for m,x,b in method(a,data,t,iv[n:],iv[t],nn[t]):
   x=x.astype('f')
   vals,s,per=assess(x,y,reg,geo)
   key=dict(dataset=ds,category=cat,trial=t,model=m)
   q={};sm=small7.evaluate(ctx,x,s,per,details=q)
   assert abs(sm['all_auroc']-vals['auroc'])<1.e-6
   th=np.sort(s[y])[-int((95*y.sum()+99)//100)]
   fp=(s[~y]>=th).sum()
   rows.append(dict(**key,**vals,**sm,fp=fp,fpr=100*fp/np.sum(~y),threshold_eval=th,weight=a[-1]))
   ims.append(pd.DataFrame(dict(**key,image=np.arange(len(y)),scene=scene,y=y.astype(int),small=ctx.small_image,mixed=ctx.mixed_image,score=s,hit=q['hit'],overlap=q['overlap'],alert=s>=th)))
   rr.append(pd.DataFrame(dict(**key,image=ctx.owner,region=np.arange(len(per)),small=ctx.small,tiny=ctx.tiny,hit=q['region_hit'],native01=per)))
   log(cat,t,m,*[round(v,3) for v in vals.values()])
  for name,v in [('images',ims),('regions',rr)]:
   pd.concat(v).to_csv(out/(name+'.csv.gz'),index=False,compression=dict(method='gzip',mtime=0))
  pd.DataFrame(rows).to_csv(out/'runs.csv',index=False)
 log('end',cat)
if __name__=='__main__':
 for cat in sys.argv[1:]:run(cat)
