from panel import *
from cover import allocate
from core import reprice,same_mean
def model7(cat):
 z,d=maps(cat)
 p=load('color/'+cat+'_cross.npz')['v']
 nn=load('evidence/'+cat+'_nn.npz')['nn']
 iv=load('evidence/'+cat+'.npz')['iv']
 coef=load('evidence/'+cat+'_cover.npz')['value']
 assert len(p)==len(nn)==len(coef)
 return z,d,p,nn,iv,coef
def base7(model,t):
 z,data,p,nn,iv,coef=model
 a=compute(z,data,t)
 delta,_=allocate(a,iv[len(p):],iv[t],nn[t],p[t],coef[t])
 b=reprice(a,delta)
 x,h=cut(b,data,t)
 return b,x,h['T'],a
def pool(a,mode='max'):
 z=a.reshape(len(a),32,2,32,2)
 if mode=='max':return z.max((2,4))
 return z.mean((2,4))
def tiles(cat):
 path=Path('tiles',cat+'.npy')
 while not path.exists():time.sleep(2)
 return np.load(path).astype('f')
def norm(a):
 return (a-median(a))/np.maximum(1.e-6,np.std(a,axis=(1,2),keepdims=True))
def local(q,v):
 y=q.reshape(len(q),-1)
 return y
def conditional(q,r):
 d=q[:,0];v=q[:,1];s=r[1];e=r[0]
 edges=np.quantile(s,np.arange(1,16)/16)
 q0=np.searchsorted(edges,s);q1=np.searchsorted(edges,v)
 loc=np.array([np.median(e[q0==k]) if (q0==k).any() else np.median(e) for k in range(16)],'f')
 scale=np.array([np.median(abs(e[q0==k]-loc[k])) if (q0==k).any() else np.median(abs(e-loc[k])) for k in range(16)],'f')
 return (d-loc[q1])/np.maximum(.025,scale[q1])
def features(q,r):
 d,v=q[:,0],q[:,1];s=np.median(r[1])
 h=d/(v+s)
 R=q[:,2]/(q[:,3]+np.median(r[3]));t=q[:,4]/(q[:,5]+np.median(r[5]))
 c=conditional(q,r)
 def blur(x):return np.stack([cv2.blur(a,(5,5)) for a in x])
 return dict(Raw=pool(d),Ratio=pool(h),Wide=pool(R),Sib=pool(t),Mean=pool(h,'mean'),
   Diff=pool(d-blur(d)),Center=pool(h-blur(h)),Cal=pool(c),Conf=pool(np.minimum(h,R)),Local=pool(d-blur(d))/(.05+pool(v)))
