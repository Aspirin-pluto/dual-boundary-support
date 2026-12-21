"""Estimate the usefulness of matching context to the support, without center matching in the ring."""
from adaptive import *
from panel import *
def coverage(iv,ringcost):
 # Dissimilarity of the best translated reference ring in units of local dispersion.
 # The outer row/column is excluded, since there are no complete rings there.
 mid=lambda a:np.median(a[:,1:-1,1:-1],axis=(1,2),keepdims=True)
 return np.clip(1.-mid(ringcost)/np.maximum(1e-6,mid(iv[:,1])),0.,1.).astype('f')
def allocate(a,q,ref,nn,patch,frac):
 var,hi=patch
 alpha=np.float32(min(1.,2*np.mean(hi>var+1))*a[-1])
 loc,sup=cost(a,q,ref,nn,patch)
 r=loc+(1-alpha)*sup
 v=same_mean(nn,r)
 delta=r+frac*(v-r)
 return delta.astype('f'),r
def calibrate(a,data,t,q,ref,nn,patch,frac):
 delta,r=allocate(a,q,ref,nn,patch,frac)
 change=abs(delta.astype('d')-r)
 assert (delta>=0).all()
 assert np.max(abs((delta.astype('d')-r).mean((1,2))))<1.e-5
 x,b=cut(reprice(a,delta),data,t)
 yield 'Calibrated',x,b
 yield 'First',b['T'],b
 base,b0=cut(a,data,t)
 yield 'Late',base+delta,b0
def evaluate(cat):
 from assess7 import run
 pp=load('color/'+cat+'_cross.npz')['v']
 f=Path('evidence',cat+'_cover.npz')
 if not f.is_file():
  q=load('evidence/'+cat+'.npz')['iv'][len(pp):]
  obs=load('evidence/'+cat+'_cond.npz')['cost']
  save(f,value=np.stack([coverage(q,r[:,0]) for r in obs]))
  del obs,q
 weights=load(f)['value']
 def model(a,data,t,query,ref,nn):
  return calibrate(a,data,t,query,ref,nn,pp[t],weights[t])
 run(cat,model,'balanced')
if __name__=='__main__':
 for cat in sys.argv[1:]:evaluate(cat)
