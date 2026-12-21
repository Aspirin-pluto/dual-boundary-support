"""One support, one query. Shared reconstruction costs and two matched controls."""
from core import *
def cost(a,query,ref,nn,patch):
 # fraction of reference tokens whose between-patch color variation
 # exceeds even the local within-token scattering plus one squared gray level.
 var,high=patch
 chroma=np.float32(np.mean(high>var+1))
 u=median(a[4])
 d=np.minimum(median(a[0]),u)
 w=np.float32(a[-1])
 loc=w*u*(2*chroma)*residual(query,ref)
 z=nn/np.maximum(1e-6,median(nn))
 support=w*d*.5*np.maximum(z-1,0.)
 return loc,support
def rules(a,data,t,query,ref,nn,patch):
 loc,sup=cost(a,query,ref,nn,patch)
 delta=loc+sup
 op=lambda q:cut(reprice(a,q),data,t)
 out,b=op(delta)
 yield 'Adapt',out,b
 yield 'Start',b['T'],b
 yield 'Local',*op(loc)
 yield 'Match',*op(sup)
 yield 'Budget',*op(same_mean(nn,delta))
 y,b0=cut(a,data,t)
 yield 'Post',y+delta,b0
 # Alternative arm. Shrink reliance on both new terms when borrowing is rare.
 yield 'Cautious',*op((delta*a[-1]).astype('f'))
