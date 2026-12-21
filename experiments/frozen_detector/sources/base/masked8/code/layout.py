from reserve import *
def spatial(q,r):
 # Overlap of the predictable context dispersion on a 4x4 layout of each image.
 def compress(x):
  a=x.reshape(len(x),4,16,4,16).mean((2,4)).reshape(len(x),16)
  a=a-a.mean(axis=1,keepdims=True)
  return a/np.maximum(1e-8,np.linalg.norm(a,axis=1,keepdims=True))
 return np.sum(compress(q[:,1])*compress(r[1:2]),axis=1,dtype=np.float64).astype(np.float32).reshape(-1,1,1)
if __name__=='__main__':
 for c,(_,ds,r,q) in jobs().items():
  if ds not in ['ad2','loco']:continue
  z=tiles(c);n=len(r)
  a=np.stack([spatial(z[n:],v) for v in z[:5]])
  print(c,*np.percentile(a,[10,25,50,75,90]).round(3))
def layout(b,x,T,o,q,r):
 # The positive part of cosine alignment among mean-centered layout descriptors.
 # 1-cosine equals half the squared distance between unit descriptors.
 gain=np.clip(1.-spatial(q,r),0.,1.)
 g,p,_=allowance(b,o,q,r)
 A=g*p*gain
 yield 'Layout',(x,A)
 yield 'LStart',(T,A)
 yield 'LFlat',(x,np.broadcast_to(A.mean((1,2),keepdims=True),A.shape))
def lquad(b,x,T,o,q,r):
 yield 'LQuad',next(layout(b,x,T,o,q,r))[1]
