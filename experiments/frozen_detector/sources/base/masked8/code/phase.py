"""Four disjoint input lattices. Withhold a target lattice before all learned operations."""
from tokens import *
from spec import unit,square
def split(img):
 # Non-overlapping bins of the source image, then four disjoint phases.
 # The resampling rule is block averaging on integer boundaries (no overlapping taps).
 h,w=img.shape[:2]
 def bins(x,n):
  u=np.arange(n+1,dtype='i')*len(x)//n
  if len(x)<n:raise ValueError('source smaller than grid')
  return np.add.reduceat(x,u[:-1],axis=0,dtype='f')/np.diff(u).astype('f')[:,None,None]
 x=bins(bins(img,896).transpose(1,0,2),896).transpose(1,0,2)
 x=(x/np.float32(255)-np.array([.485,.456,.406],'f'))/np.array([.229,.224,.225],'f')
 return np.ascontiguousarray(x.reshape(32,2,14,32,2,14,3).transpose(1,4,6,0,2,3,5)).reshape(4,1,3,448,448)
def phase_inputs(img,n=64):
 # Bilinear-free, local integration for arbitrary aspect ratio. Every source pixel belongs to one patch.
 h,w=img.shape[:2];H=n*14
 if min(h,w)>=H:return split(img)
 # Tile each source patch into 14x14 using only source samples inside its assigned cell.
 def resample(x):
  starts=np.arange(n+1)*len(x)//n
  ix=starts[:-1,None]+np.arange(14)[None,:]*np.diff(starts)[:,None]//14
  return x[ix.ravel()]
 return split(resample(resample(img).transpose(1,0,2)).transpose(1,0,2))
def weave(X):
 return X.reshape(2,2,32,32,-1).transpose(2,0,3,1,4).reshape(64,64,-1)
def context(X,s=1):
 # Sum over the 8 immediate neighbors. For s>1, include only positions in other phases.
 p=X.shape[0]
 out=np.zeros_like(X);cnt=np.zeros((p,p,1),'f')
 for dy in range(-s,s+1):
  for dx in range(-s,s+1):
   if (dx%2==0 and dy%2==0):continue
   a=slice(max(0,-dy),min(p,p-dy));b=slice(max(0,-dx),min(p,p-dx))
   out[a,b]+=X[slice(max(0,dy),min(p,p+dy)),slice(max(0,dx),min(p,p+dx))]
   cnt[a,b]+=1
 return out/cnt
def predict(Z):
 out=[]
 X=unit(weave(Z))
 for radius in (1,2):
  H=context(X,radius)
  out.extend([square(X-H),np.maximum(1-square(H),0)])
 # Same cell prediction across the other three phases
 U=unit(Z)
 G=(U.sum(0)[None]-U)/3.
 out+=[weave(square(U-G)).squeeze(),weave(np.maximum(1-square(G),0)).squeeze()]
 return np.stack(out)
def get(path,net):
 x=phase_inputs(cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB))
 return predict(np.stack([net([h])[0][0,5:] for h in x]))
def run(cats):
 net=network(threads=int(os.getenv('T_THREADS',3)),precision='f32')
 for c in cats:
  ps=sources(c);dest=Path('tiles',c+'.npy')
  if dest.exists():continue
  a=np.lib.format.open_memmap(dest.with_suffix('.part'),mode='w+',shape=(len(ps),6,64,64),dtype='f2')
  log('start',c,len(a))
  for j,p in enumerate(ps):
   a[j]=get(p,net)
   if j%25==0:log(c,j)
  a.flush();del a
  dest.with_suffix('.part').replace(dest)
  log('done',c)
if __name__=='__main__':run(sys.argv[1:])
