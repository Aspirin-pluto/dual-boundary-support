"""An exploratory single-support estimate of predictability. No query or labels in gate."""
from frozen import *
def consistency(ref):
 # Predict a withheld blind-error ratio from its immediate neighbors on the normal reference.
 s=ref[0]/np.maximum(1e-6,ref[1]+np.median(ref[1]))
 r=s[1:-1,1:-1]
 h=(cv2.boxFilter(s,-1,(3,3),normalize=False)[1:-1,1:-1]-r)/8
 return np.float32(max(0.,1.-np.mean((r-h)**2)/np.maximum(1e-8,np.var(r))))
def reliable(b,x,T,o,q,r):
 a,start,post,c=refine(T,x,median(o[4]),o[-1],q,r)
 g=consistency(r)
 # blend only the detail field, leave coarse calibration and peaks on their original grid
 yield 'Trust', (x,g*(a-c))
 yield 'TrustStart',(T,g*(start-lift(T)))
 yield 'TrustAfter',(x,g*(post-c))
 yield 'Direct',(x,a-c)
def choose(old,fine,r):
 # A zero-skill predictor cannot authorize a change to the parent map.
 return fine if consistency(r)>0 else old
def checked(b,x,T,o,q,r):
 a,start,post,c=refine(T,x,median(o[4]),o[-1],q,r)
 yield 'Check',choose(x,a,r)
 yield 'CheckStart',choose(T,start,r)
 yield 'CheckAfter',choose(x,post,r)
