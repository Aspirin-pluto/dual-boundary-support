"""A connected suspect region needs one witnessed site, not necessarily two endpoint witnesses."""
import cv2,numpy as np
from trust import matched
from energy import compute,median
cv2.setNumThreads(1)
def spread(c,rare):
 # Independent channels would be equivalent; pad the inter-image seams with zero in the mask.
 n=len(c)
 bound=np.zeros((n,33,32),'f');bound[:,:32]=c
 s=np.zeros_like(bound);s[:,:32]=c*rare
 mask=bound.reshape(-1,32);f=s.reshape(-1,32)
 for step in range(1024):
  y=np.minimum(mask,cv2.dilate(f,None))
  if np.array_equal(y,f):break
  f=y
 else:raise AssertionError('Propagation did not converge')
 return f.reshape(n,33,32)[:,:32].copy()
def region(z,data,t):
 c,j,g,v,u,hg,hj,e,th,w=compute(z,data,t)
 x=(c+w*np.maximum(0.,median(u-c))).astype('f')
 free=(u+median(u)*((1-w)/max(w,1.e-6))).astype('f')
 def choose(a,b):
  cost=np.minimum(a,b)
  return np.minimum(cost,x),np.where(cost<x,np.where(a<b,g,j),-1).astype('i2')
 om,k=choose(free,v)
 r=spread(c,e>th)
 a,b=np.maximum(free,np.minimum(r,hg)),np.maximum(v,np.minimum(r,hj))
 y,i=choose(a,b);eq=matched(x,y,om)
 assert np.all(om<=y) and np.all(y<=x)
 return {'Region':(y,i),'RegionMass':(eq,k)},x
