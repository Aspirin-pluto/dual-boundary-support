"""No annotations. Reconstruct raw attention-free ViT projections and one-reference cross matches."""
from inputs import *
from safetensors import safe_open
from PIL import Image
with safe_open(P/'raw/model.safetensors',framework='np') as f:
 W=f.get_tensor('embeddings.patch_embeddings.projection.weight').reshape(1024,-1)
 bias=f.get_tensor('embeddings.patch_embeddings.projection.bias')
def proj(f):
 with Image.open(f) as im:
  x=np.array(im.convert('RGB').resize((448,448),Image.Resampling.BICUBIC))
 t=(x.astype('d')/255.).astype('f')
 t=(t-np.array([.485,.456,.406],'f'))/np.array([.229,.224,.225],'f')
 y=t.reshape(32,14,32,14,3).transpose(0,2,4,1,3).copy().reshape(1024,-1)
 v=y@W.T+bias
 return v/np.maximum(1.e-9,np.sqrt(dot(v,v)))[:,None]
def dot(x,y):return np.einsum('ij,ij->i',x,y)
i=np.arange(1024);u=i//32;v=i%32
interior=i[(v>0)&(v<31)&(u>0)&(u<31)]
overlap=np.maximum(abs(u[:,None]-u),abs(v[:,None]-v))<=2
def offsets():
 for y in (-1,0,1):
  for x in (-1,0,1):
   if y or x:
    a=slice(max(0,-y),min(32,32-y));b=slice(max(0,-x),min(32,32-x))
    c=slice(max(0,y),min(32,32+y));d=slice(max(0,x),min(32,32+x))
    yield (a,b),(c,d)
def mean(z):
 t=z.reshape(32,32,-1);a=np.zeros_like(t);n=np.zeros((32,32,1),'f')
 for dst,src in offsets():a[dst]+=t[src];n[dst]+=1
 return (a/n).reshape(z.shape)
def match(q,r,hold=False):
 # All 8 offsets are used for valid centers. Border cells kept invalid.
 gram=(q@r.T).reshape(32,32,32,32)
 s=np.zeros((30,30,30,30),'f')
 for y in range(3):
  for x in range(3):
   if x!=1 or y!=1:s+=gram[y:y+30,x:x+30,y:y+30,x:x+30]
 s=s.reshape(900,900)
 if hold:s[overlap[np.ix_(interior,interior)]]=-np.inf
 j=s.argmax(1);t=interior[j]
 h=np.maximum(0.,2-.25*s[np.arange(900),j])
 return t,h
def features(q,qm,r,rm,hold=False):
 j,h=match(q,r,hold)
 a=q[interior]-r[j];mu=qm[interior]-rm[j]
 a2=dot(a,a);mu2=dot(mu,mu)
 e=a-mu;lam=np.minimum(1.,mu2/(h+1.e-8))
 sh=a-lam[:,None]*mu
 return np.stack([dot(e,e),a2,dot(sh,sh),h,mu2, dot(q[interior]-qm[interior],q[interior]-qm[interior]),dot(r[j]-rm[j],r[j]-rm[j])]),j
def run(c):
 folder,ds,refs,qs=jobs()[c]
 dest=Path('grids')/(c+'.npz')
 if dest.exists():return
 if ds=='ad2':
  assert np.load(B/'context3/evidence'/(c+'_previous.npz'))['refs'].tolist()==json.load(open('history.json'))[c]
 log('begin',c,len(refs),len(qs))
 r=[proj(f) for f in refs];rm=[mean(a) for a in r]
 cal=np.stack([features(a,b,a,b,True)[0] for a,b in zip(r,rm)])
 yy=np.empty((len(r),len(qs),7,900),np.float32);jj=np.empty((len(r),len(qs),900),np.int16)
 for k,f in enumerate(qs):
  q=proj(f);qm=mean(q)
  for l,(a,b) in enumerate(zip(r,rm)):yy[l,k],jj[l,k]=features(q,qm,a,b)
  if k%50==0:log(c,k)
 assert np.isfinite(yy).all() and (yy>=0).all()
 save(dest,cal=cal,info=yy,ix=jj,valid=interior)
 log('done',c)
if __name__=='__main__':
 for cat in sys.argv[1:]:run(cat)
