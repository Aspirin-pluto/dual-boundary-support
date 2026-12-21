"""Support-calibrated center prediction. Pure score functions, no category or label input."""
import numpy as np
from energy import median
from panel import cut,replace
from spec import unit,ring,square
def innovation(inputs):
 X=unit(inputs.astype('f'))
 H=ring(X)   # valid neighbors only, center omitted
 return np.stack([square(X-H), np.maximum(0.,1.-square(H))],axis=1).reshape(-1,2,32,32)
def copies(inputs):
 return np.concatenate([innovation(inputs[k:k+12]) for k in range(0,len(inputs),12)])
def same_mean(x,z):
 return (x*(z.mean((1,2),keepdims=True,dtype='d')/np.maximum(1e-9,x.mean((1,2),keepdims=True,dtype='d')))).astype('f')
def reprice(a,delta,shared=True):
 c,j,g,v,u,hg,hj,e,th,w=replace(a,(a[0]+delta).astype('f'))
 if shared:
  v=(v+delta).astype('f');u=(u+delta).astype('f')
 return c,j,g,v,u,hg,hj,e,th,w
def residual(query,ref):
 d,v=query.transpose(1,0,2,3)
 return d/np.maximum(1e-6,v+np.median(ref[1]))
def score(a,data,t,query,ref,nn=None):
 scale=median(a[4])*a[-1]
 r=(scale*residual(query,ref)).astype('f')
 x,b=cut(a,data,t)
 yield 'Cut',x,b
 yield 'Initial',b['T'],b
 new=reprice(a,r)
 out,f=cut(new,data,t)
 yield 'Predict',out,f
 yield 'NewInitial',f['T'],f
 yield 'RefOnly',*cut(reprice(a,r,False),data,t)
 yield 'NoVariance',*cut(reprice(a,same_mean(query[:,0],r)),data,t)
 if nn is not None:
  yield 'Point',*cut(reprice(a,same_mean(nn,r)),data,t)
