"""One intervention. Same basis and radial envelope, different directional evidence.
The model never accesses query labels, masks, identities or category text.
"""
from dataclasses import dataclass
import numpy as np
from sklearn.cluster import KMeans
import json
from pathlib import Path
def sq(x):return np.einsum('ij,ij->i',x,x)
def basis(x,tau):
 if x.shape[0]<2:return np.zeros((x.shape[1],0))
 if x.shape[0]>=2*x.shape[1]:
  e,v=np.linalg.eigh(x.T@x);e=np.maximum(0.,e[::-1]);v=v[:,::-1]
 else:
  _,s,vt=np.linalg.svd(x,full_matrices=False);e=s*s;v=vt.T
 if e[0]<=0:return np.zeros((x.shape[1],0))
 s=np.cumsum(e);r=min(int(np.searchsorted(s,tau*s[-1]))+1,int(np.sum(e>1e-12*e[0])))
 return np.ascontiguousarray(v[:,:r])
@dataclass
class Chart:
 center:np.ndarray
 basis:np.ndarray
 points:np.ndarray
 radius:float
@dataclass
class Model:
 support:np.ndarray
 G:np.ndarray
 charts:list
 labels:np.ndarray

def fit(x,seed=42,K=128,tau=.99,q=.95,dtype=np.float32):
 if not np.isfinite(x).all():raise ValueError('nonfinite support')
 x=np.ascontiguousarray(x,dtype=np.float32)
 lab=KMeans(n_clusters=min(K,max(1,len(x)//20)),n_init=1,random_state=seed,algorithm='lloyd').fit_predict(x)
 raw=x.astype(np.float64)
 g=raw.mean(0);s=raw-g
 G=basis(s,tau).astype(dtype)
 charts=[]
 for label in np.unique(lab):
  t=s[lab==label];c=t.mean(0);a=t-c
  U=basis(a,tau);z=a@U;R=float(np.quantile(np.sqrt(sq(z)),q))
  charts.append(Chart(c.astype(dtype),U.astype(dtype),z.astype(dtype),R))
 return g.astype(dtype),Model(s.astype(dtype),G,charts,lab)

def calc(x,c,only_local=False):
 # x has already been centered globally.
 t=x-c.center;p=t@c.basis
 u2=sq(p); orth=np.maximum(0,sq(t)-u2)
 if only_local:return orth
 u=np.sqrt(u2)
 dot=p@c.points.T
 pos=np.divide(np.maximum(0,dot.max(1)),u,out=np.zeros_like(u),where=u>0)
 neg=np.divide(np.maximum(0,-dot.min(1)),u,out=np.zeros_like(u),where=u>0)
 # A zero-length projection has no tangential correction.
 radial=np.maximum(0,u-c.radius)
 direct=np.maximum(radial,u-pos); reverse=np.maximum(radial,u-neg)
 return orth,orth+radial**2,orth+direct**2,orth+reverse**2

def nearest(x,s):
 a=sq(x);b=sq(s);ans=np.full(len(x),np.inf,dtype=x.dtype)
 for i in range(0,len(s),4096):
  # Work in strips to avoid materializing the whole distance matrix.
  dot=x@s[i:i+4096].T;dot*=-2;dot+=b[i:i+4096]
  ans=np.minimum(ans,dot.min(1)+a)
 return np.maximum(0.,ans)
def score(m,x,calib=False,with_nn=True):
 g=np.maximum(0,sq(x)-sq(x@m.G))
 if calib:
  local=np.full(len(x),np.inf,dtype=x.dtype)
  for c in m.charts: np.minimum(local,calc(x,c,True),out=local)
  return np.stack([g,local])
 out=np.full((4,len(x)),np.inf,dtype=x.dtype)
 winners=np.zeros((2,len(x)),dtype='int32')
 for j,c in enumerate(m.charts):
  v=calc(x,c)
  for i in range(2):winners[i,v[i+1]<out[i+1]]=j
  for i in range(4):np.minimum(out[i],v[i],out=out[i])
 assert (out[1]>=out[0]-1.e-6).all() and (out[2:]>=out[1]-1.e-6).all()
 d=dict(global_pca=g,local=out[0],radius=out[1],directional=out[2],reflected=out[3],
       radius_id=winners[0],directional_id=winners[1])
 if with_nn:d['nn']=nearest(x,m.support)
 return d

def scales(m):
 d=np.concatenate([score(m,m.support[i:i+2048],calib=True) for i in range(0,len(m.support),2048)],axis=1)
 return np.median(d,axis=1)+1.e-8
