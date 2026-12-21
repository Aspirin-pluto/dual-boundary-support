"""Strictly exclude the central patch from both context descriptors.
The feature from later transformer layers is read only in the centre cost stage.
"""
from io3 import *
Y,X=np.indices((32,32)).reshape(2,-1)
DIST=np.maximum(abs(Y[:,None]-Y),abs(X[:,None]-X))
IND=np.arange(1024)
def neighbourhood(v):
 # local patch projections are normalized independently. Padding is the zero vector.
 t=np.ascontiguousarray(v/np.sqrt(np.einsum('ij,ij->i',v,v))[:,None].clip(min=1.e-9))
 b=np.zeros((36,36,36,36),'f')
 b[2:34,2:34,2:34,2:34]=(t@t.T).reshape(32,32,32,32)
 return b
def ringcost(b,r):
 out=np.zeros((32,32,32,32),'f')
 for y in range(-r,r+1):
  for x in range(-r,r+1):
   if max(abs(x),abs(y))!=r:continue
   w=slice(2+y,34+y);h=slice(2+x,34+x)
   out+=b[w,h,w,h]
 gram=out.reshape(1024,1024)
 d=np.diag(gram)
 return np.maximum(0.,d[:,None]+d-2*gram)/(8*r)
def top(d,k):
 j=np.argpartition(d,k-1,axis=1)[:,:k]
 order=np.argsort(np.take_along_axis(d,j,1),axis=1,kind='stable')
 return np.take_along_axis(j,order,axis=1)
def evidence(a,v):
 # a is the centre embedding. It is never used to choose the context shortlist.
 s=np.einsum('ij,ij->i',a,a);u=.5*np.maximum(0.,s[:,None]+s-2*(a@a.T))
 orig=u.copy();orig[DIST<=2]=np.inf
 i0=np.argmin(orig,1)
 ans=dict(nearest=i0.astype('i2'),baseline=u[IND,i0])
 b=neighbourhood(v)
 for r in [1,2]:
  t=str(r);delta=ringcost(b,r)
  mask=DIST<=2*r
  eligible=u.copy();eligible[mask]=np.inf
  ix=eligible.argmin(axis=1)
  delta[mask]=np.inf
  j=top(delta,16)
  assert (DIST[IND[:,None],j]>2*r).all()
  cost=np.take_along_axis(u,j,1)
  # For the centre match record the fraction of other remote sites closer in context.
  rank=np.sum(delta<delta[IND,ix,None],axis=1)
  ans.update({t+'index':j.astype('i2'),t+'cost':cost,t+'minctx':delta[IND,j[:,0]],t+'rank':rank.astype('i2'),
      t+'dctx':delta[IND,ix],t+'center':u[IND,ix],t+'n':ix.astype('i2')})
 return ans
def run():
 for folder in sys.argv[1:]:
  for c,paths in jobs(folder):
   if dest(c).exists():continue
   emit('begin',folder,c)
   for i in range(0,len(paths),2):
    f=temp(c,i);h=f.with_suffix('.ready')
    if h.is_file():continue
    wait(f)
    with np.load(f) as p:items=[evidence(a,b) for a,b in zip(p['x'],p['v'])]
    with h.with_suffix('.building').open('wb') as o:np.savez(o,**{k:np.stack([d[k] for d in items]) for k in items[0]})
    h.with_suffix('.building').replace(h)
    if i%40==0:emit(c,i)
    f.unlink()
   items=[]
   for i in range(0,len(paths),2):
    with np.load(temp(c,i).with_suffix('.ready')) as f:items.append(dict(f))
   data={k:np.concatenate([a[k] for a in items],axis=0) for k in items[0]}
   assert len(data['nearest'])==len(paths) and all(np.isfinite(x).all() for x in data.values())
   base=Path('..',folder,'dev',c+'_self.npz')
   if base.exists():
    old=np.load(base);prev=old['near'].reshape(len(paths),-1)*.5
    err=float(abs(prev-data['baseline']).max())
    ndiff=int((old['index'].reshape(len(paths),-1)!=data['nearest']).sum())
    emit('rebaseline',c,'max error',err,'changed neighbor',ndiff)
    assert err<.005
   save(dest(c),**data)
   for i in range(0,len(paths),2):temp(c,i).with_suffix('.ready').unlink()
   emit('done',folder,c,len(paths))
if __name__=='__main__':run()
