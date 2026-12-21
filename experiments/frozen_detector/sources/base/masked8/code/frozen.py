"""Locked model after the three-category dev preview. T and C are pre- and post-borrowing."""
from front import *
def lift(x):
 return np.stack([cv2.resize(v,(64,64),interpolation=cv2.INTER_LINEAR) for v in x])
def refine(T,C,unitcost,w,query,support):
 # query and support have only the features from a single reference and the current query.
 d,v=query[:,0],query[:,1]
 innovation=d/np.maximum(1.e-6,v+np.median(support[1]))
 excess=np.maximum(0,norm(innovation)-1)
 e=.25*np.float32(w)*excess
 t,c=lift(T),lift(C)
 add=e*np.sqrt(t*unitcost)
 unresolved=np.maximum(e-lift(pool(e,'mean')),0)
 preliminary=t+add
 # Each child can only claim a fraction of the saving granted by the parent solver.
 saving=np.maximum(t-c,0)
 late=c+add
 fine=late+saving*(unresolved/(1+unresolved))
 assert np.min(fine-late)>=0 and np.max(fine-preliminary)<1e-4
 return fine,preliminary,late,c
def frozen(b,x,y,o,q,r):
 def predict(z,s):return refine(y,x,median(o[4]),o[-1],z,s)
 a,start,post,c=predict(q,r)
 yield 'Start',start
 yield 'Fine',a
 yield 'After',post
 yield 'Lift',c
 yield 'Broad',predict(q[:,2:4],r[2:4])[0]
def quadrant(b,x,y,o,q,r):
 yield 'Quad',refine(y,x,median(o[4]),o[-1],q,r)[0]
