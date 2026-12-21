from panel import *
def ring(x):
 p=x.reshape(-1,32,32,x.shape[-1]); n=np.zeros((32,32),'f')
 out=np.zeros_like(p)
 for dy in (-1,0,1):
  for dx in (-1,0,1):
   if not dy and not dx:continue
   a=slice(max(0,-dy),min(32,32-dy));b=slice(max(0,-dx),min(32,32-dx))
   out[:,a,b]+=p[:,slice(max(0,dy),min(32,32+dy)),slice(max(0,dx),min(32,32+dx))]
   n[a,b]+=1
 out/=n[None,:,:,None]
 return out.reshape(x.shape)
def square(x):return np.einsum('...i,...i->...',x,x)
def unit(x):return x/np.maximum(1e-6,np.sqrt(square(x))[...,None])
def tok(c):
 file=Path('tokens',c+'.npy')
 while not file.exists():time.sleep(1)
 return np.load(file,mmap_mode='r')
def train(A,context=True):
 # one normal image. H omits the center feature.
 X=A.astype('d')
 mu=X.mean(0);Y=X-mu
 H=ring(X) if context else np.zeros_like(X)
 mh=H.mean(0);H-=mh
 K=H.T@H
 penalty=np.trace(K)/len(K) if context else 1.
 inv=np.linalg.inv(K+np.eye(len(K))*penalty)
 w=inv@(H.T@Y)
 R=Y-H@w
 cov=R.T@R/len(Y)
 std=(np.trace(cov)/len(cov))**.5
 U=np.linalg.cholesky(cov+np.eye(len(cov))*(std**2))
 return tuple(np.ascontiguousarray(v,'f') for v in [mu,mh,w,np.linalg.inv(U.T),inv])
def infer(m,X,H):
 mu,mh,w,v,inv=m
 h=H-mh;b=X-mu;res=b-h@w
 z=square(res@v);l=np.einsum('...i,...i->...',h@inv,h)
 return dict(err=square(res),local=z,cal=z/(1+l),leverage=l)
def evaluate(cat):
 r,ds,refs,qs=jobs()[cat];n=len(refs);z,d=maps(cat);y,gm=masks(cat)
 Z=tok(cat)
 T=unit(Z[n:].astype('f'))
 H=ring(T);rows=[]
 for t in range(5):
  A=unit(Z[t].astype('f'))
  m=train(A)
  p=infer(m,T,H)
  marg=train(A,False)
  p['Marginal']=square((T-marg[0])@marg[3]);p['Deviation']=square(T-H)
  a=compute(z,d,t);x,b=cut(a,d,t)
  for name,r in p.items():
   r=r.reshape(x.shape)
   rows.append(dict(category=cat,trial=t,model=name,**eval0(r,y,gm)))
   R=r/np.maximum(1e-5,median(r))
   rows.append(dict(category=cat,trial=t,model='Cut_'+name,**eval0(x*np.sqrt(R),y,gm)))
  log(cat,t)
 tab=summarize(rows);tab.to_csv('tables/p1_'+cat+'.csv',index=False)
if __name__=='__main__':
 for c in sys.argv[1:]:evaluate(c)
