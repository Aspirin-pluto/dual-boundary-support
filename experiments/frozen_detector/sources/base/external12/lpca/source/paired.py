"""Paired fit. This file never receives a test label, light, mask or scene identifier."""
import numpy as np
from model import calc,fit,sq
from common import *
from threadpoolctl import threadpool_limits
import sys,gc
def fields(x,m):
 l=np.full(len(x),np.inf,np.float32);d=l.copy();f=l.copy()
 chosen=np.zeros(len(x),np.int16)
 for j,c in enumerate(m.charts):
  r,a,b,_=calc(x,c);chosen[r<l]=j
  np.minimum(l,r,out=l);np.minimum(d,a,out=d);np.minimum(f,b,out=f)
 assert (l<=d).all() and (d<=f).all()
 return l,d,f,chosen
def residual(x,m,idx):
 r=np.empty_like(x)
 for j in np.unique(idx):
  c=m.charts[j];mask=idx==j
  a=x[mask]-c.center
  r[mask]=a-(a@c.basis)@c.basis.T
 return r
# Every estimate is computed from the other three quadrants in the same image.
quad=np.array([(i//16)*2+j//16 for i in range(32) for j in range(32)])
def displacements(e):
 e=e.reshape(-1,1024,e.shape[-1]);delta=np.empty((len(e),4,e.shape[-1]),np.float32)
 for i,r in enumerate(e):
  for k in range(4):
   s=r[quad!=k];mu=s.mean(0)
   for _ in range(8):
    w=1/np.maximum(np.sqrt(sq(s-mu)),1e-6)
    mu=(w@s)/w.sum()
   delta[i,k]=mu
 return delta
def A(l,d,f):return np.minimum(f,l+(f-d))
def predict(x,m):
 l,d,f,j=fields(x,m);e=residual(x,m,j)
 err=float(np.max(abs(sq(e)-l)))
 assert np.allclose(sq(e),l,rtol=1e-3,atol=2e-3),err
 t=displacements(e);del e
 adj=x-t[:,quad,:].reshape(x.shape)
 b,h,q,k=fields(adj,m)
 return dict(local=l,radius=d,directional=f,corrected_local=b,corrected_radius=h,corrected_directional=q,extra=A(b,h,q),
   local_id=j,corrected_id=k),t,err
def grids(p,c):
 for j in range(0,len(plan()[c]['test']),4):
  L=[]
  for z in range(j,min(j+4,len(plan()[c]['test'])),2):
   q=p/('q%03d.npy'%z);wait(q);L.append(np.load(q))
  yield j,np.concatenate(L).reshape(-1,1024)
def work(c,i,ref,n):
 p=cache(c);dest=folder(c,i);dest.mkdir(exist_ok=True,parents=True)
 s=p/(str(i)+'.npy')
 wait(s);evt('fit',c,i)
 x=np.load(s).reshape(-1,1024);g,m=fit(x,42,128,.99,.95);del x
 sizes=[len(b.points) for b in m.charts]
 assert len(sizes)==128 and min(sizes)>1,(c,i,min(sizes))
 part=dest/'partition.npy';write_np(m.labels,part)
 dump(dict(reference=ref,support_hash=sha(s),partition=sha(part),ranks=[b.basis.shape[1] for b in m.charts],sizes=sizes),dest/'fit.json')
 evt('ready',c,i)
 buf={};offset=[];err=0
 for j,v in grids(p,c):
  sub,t,e=predict(v-g,m);offset.append(t);err=max(err,e)
  for k,a in sub.items():
   assert np.all(np.isfinite(a))
   buf.setdefault(k,[]).append(a.reshape(-1,32,32))
  if j%40==0:evt('score',c,i,j,n)
 z={k:np.concatenate(a) for k,a in buf.items()}
 assert all(len(v)==n for v in z.values())
 z['delta_norm']=np.linalg.norm(np.concatenate(offset),axis=-1)
 z['reconstruction_error']=np.array(err)
 out=dest/'write.npz';np.savez_compressed(out,**z);out.replace(dest/'paired.npz')
 evt('done',c,i,n,err)
if __name__=='__main__':
 worker,total=map(int,sys.argv[1:3])
 with threadpool_limits(1):
  for h,(c,d) in enumerate(plan().items()):
   for i,ref in enumerate(d['support']):
    if (5*h+i)%total!=worker or (folder(c,i)/'paired.npz').exists():continue
    work(c,i,ref,len(d['test']));gc.collect()
