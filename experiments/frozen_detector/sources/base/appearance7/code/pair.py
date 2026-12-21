from spec import *
import ctypes
P0=ctypes.c_void_p
fn=ctypes.CDLL(str(Path(__file__).with_name('paired.so').resolve())).normal
fn.argtypes=[ctypes.c_int,P0,P0];fn.restype=None
def paired(Q,A):
 sim=np.ascontiguousarray(Q@A.T,'f');out=np.empty((len(Q),6,32,32),'f')
 fn(len(Q),sim.ctypes.data,out.ctypes.data)
 return np.maximum(0.,out)
def derive(cat,maxref=10):
 z=tok(cat)
 t=len(jobs()[cat][2]);n=len(z)-t
 for k in range(min(maxref,t)):
  p=Path('cost',cat,str(k)+'.npz')
  if p.exists():continue
  a=unit(z[k].astype('f'));pred=[]
  for j in range(t,len(z),4):
   x=unit(z[j:j+4].astype('f'))
   s=paired(x,a)
   pred.append(s)
  r=np.concatenate(pred,0)
  save(p,res=r)
  log(cat,k,n)
def pilot(cat):
 z=tok(cat);n=len(jobs()[cat][2])
 y,gm=masks(cat);model,data=maps(cat)
 rows=[]
 for t in range(5):
  p=Path('cost',cat,str(t)+'.npz')
  while not p.is_file():time.sleep(1)
  maps0=load(p)['res'].transpose(1,0,2,3)
  a=compute(model,data,t);x,b=cut(a,data,t)
  for tag,v in zip(['NN','Context','BlindPred','Conditional','JointFit','Weak'],maps0):
   rows.append(dict(category=cat,trial=t,model=tag,**eval0(v,y,gm)))
   rr=v/np.maximum(1.e-6,median(v))
   rows.append(dict(category=cat,trial=t,model='Cut_'+tag,**eval0(x*np.sqrt(rr),y,gm)))
  rows.append(dict(category=cat,trial=t,model='Cut',**eval0(x,y,gm)))
 tab=summarize(rows);tab.to_csv('tables/p2_'+cat+'.csv',index=False)
if __name__=='__main__':
 fun=pilot if sys.argv[1]=='pilot' else derive
 for c in sys.argv[2:]:fun(c)
