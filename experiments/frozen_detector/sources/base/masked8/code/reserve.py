"""Exploratory replacement of the unconditional fine-scale fee. Same old coarse decoder for every arm."""
from normal import *
def allowance(b,o,q,r):
 # The query's per-location coarse price already justified from one normal support.
 m=lift(b[0]-o[0]);avg=m.mean((1,2),keepdims=True)
 assert np.min(m)>=0
 per=np.minimum(m,avg)
 h=q[:,0]/np.maximum(1e-6,q[:,1]+np.median(r[1]))
 p=np.maximum(0,norm(h)-1.)
 return per,p,m
def reserve(b,x,T,o,q,r):
 g,p,m=allowance(b,o,q,r)
 a=g*p
 yield 'Reserve',(x,a)
 yield 'RStart',(T,a)
 # Same total correction as Reserve but without its locations
 yield 'Flat',(x,np.broadcast_to(a.mean((1,2),keepdims=True),a.shape))
 # No upper bound on the per-unit price
 yield 'Uncapped',(x,m*p)
 # Same per-location ceiling. Error does not use neighborhood dispersion in its normalization.
 raw=np.maximum(0,norm(q[:,0])-1.)
 yield 'NoSpread',(x,same_mean(g*raw,a))
