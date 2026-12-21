"""One-shot competitive reconstructions, with a local continuity constraint.
A node gets at most one final source. Sources need no test-set statistics."""
from energy import compute,median
from trust import take,matched
import numpy as np
def compete(c,j,g,v,u,hg,hj,e,th,w):
 x=(c+w*np.maximum(0.,median(u-c))).astype('f')
 free=(u+median(u)*((1-w)/max(w,1.e-6))).astype('f')
 def pick(a,b):
  low=np.minimum(a,b)
  choice=np.where(low<x,np.where(a<b,g,j),-1).astype('i2')
  return np.minimum(x,low),choice
 openmap,k=pick(free,v)
 rare=e>th
 def verify(s,i,r):
  return np.where(rare&take(rare,i),np.maximum(s,r),s)
 protected,h=pick(verify(free,g,hg),verify(v,j,hj))
 assert np.all(openmap<=protected) and np.all(protected<=x)
 return protected,h,openmap,k,x
def models(z,data,t,which):
 c,j,g,v,u,hg,hj,e,th,w=compute(z,data,t)
 y,i,a,k,x=compete(c,j,g,v,u,hg,hj,e,th,w)
 eq=matched(x,y,a)
 if which=='guard':
  fixed,fi=compete(c,j,g,v,u,hg,hj,e,th,.5)[:2]
  return {'Guard':(y,i),'Equal':(eq,k),'Open':(a,k),'Half':(fixed,fi)}
 raise ValueError(which)
