"""Final development candidate. Downweight only if positive layout alignment explains more than half the variance."""
from layout import spatial
from reserve import allowance
import numpy as np
def relative(q,r):
 f=np.clip(spatial(q,r),0.,1.)**2
 return np.minimum(1.,(1.-f)/np.maximum(f,1e-6))
def balanced(b,x,T,o,q,r):
 g,p,m=allowance(b,o,q,r)
 A=relative(q,r)*g*p
 yield 'Balance',(x,A)
 yield 'BStart',(T,A)
 yield 'BFlat',(x,np.broadcast_to(A.mean((1,2),keepdims=True),A.shape))
def bquad(*arg):
 yield 'BQuad',next(balanced(*arg))[1]
