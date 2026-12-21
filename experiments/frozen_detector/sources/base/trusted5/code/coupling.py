"""Charge only the difference in single-reference and within-image costs."""
import numpy as np
from trust import take,matched
from energy import compute
from rule import outside
def coupled(z,data,t):
 c,j,g,v,u,hg,hj,e,th,w=compute(z,data,t)
 # Price of one over the other. Avoid target quadrant for each location.
 H=np.maximum(0.,outside(u-c))
 K=outside(u)*float((1-w)/max(w,1.e-6))
 delta=(H-K).astype('f')
 T=c+np.maximum(delta,0)
 V=v+np.maximum(delta,0)
 U=u+np.maximum(-delta,0)
 def choose(Y,Z):
  low=np.minimum(Y,Z)
  return np.minimum(T,low),np.where(low<T,np.where(Y<Z,g,j),-1).astype('i2')
 raw,k=choose(U,V)
 doubtful=e>th
 def enforce(d,i,h):return np.where(doubtful&take(doubtful,i),np.maximum(d,h),d)
 y,i=choose(enforce(U,g,hg),enforce(V,j,hj))
 assert np.all(y>=raw) and np.all(y<=T)
 eq=matched(T,y,raw)
 return {'Coupled':(y,i),'Unprotected':(raw,k),'SameAmount':(eq,k)},T
