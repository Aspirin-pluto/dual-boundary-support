"""One reference. Two alternative single-donor reconstructions competed on a common energy scale."""
from trust import *
from barrier import link
def median(x):return np.median(x,axis=(1,2),keepdims=True)
def context_weight(d):
 p=np.maximum(0.,1.-.5*d)**2
 return (1-p)**2/((1-p)**2+p**2)
def compute(z,data,t):
 c,j,v,b=inputs(z,t);u=z['baseline'].reshape(c.shape);g=z['nearest'].reshape(c.shape)
 info=data['info'][t];cal=data['cal'][t];valid=data['valid']
 e=expand(info[:,0],valid)
 th=np.quantile(cal[0],.95);d=np.quantile(cal[3],.95)
 a=context_weight(d)
 hg,hj=link(c,g,j)
 return c,j,g,v,u,hg,hj,e,th,a
def pilot(z,data,t):
 c,j,g,v,u,hg,hj,e,th,w=compute(z,data,t)
 D=np.maximum(0.,median(u-c));x=c+w*D
 avail=(e>0)
 keep=(e>th)
 def floor(a,i):
  both=keep&take(keep,i)
  return np.where(both,a,0.)
 def choose(x,w):
  penalty=median(u)*(1-w)/max(w,1.e-6)
  l=u+penalty
  out={'Open':np.minimum(x,np.minimum(v,l)),
    'Guard':np.minimum(x,np.minimum(np.maximum(v,floor(hj,j)),np.maximum(l,floor(hg,g)))),
    'LinkAll':np.minimum(x,np.minimum(np.maximum(v,hj),np.maximum(l,hg)))}
  return out
 out=choose(x,w)
 s=(np.minimum(1,e/(th+1.e-8)))**2
 for k,i,a in [('g',g,hg),('j',j,hj)]:
  f=np.minimum(s,take(s,i))
  if k=='j':V=v+f*np.maximum(0,a-v)
  else:U=u+f*np.maximum(0,a-u)
 out['Soft']=np.minimum(x,np.minimum(V,U+median(u)*(1-w)/max(w,1.e-6)))
 # Verify whether context is needed at both endpoints relative to any high-residual pair.
 out['LatentGuard']=np.minimum(x,w*np.maximum(u,floor(hg,g))+(1-w)*np.maximum(v,floor(hj,j)))
 # Same competition with symmetric reference and query context dispersion
 a=np.maximum(w,context_weight(np.quantile(data['info'][t,:,3],.95,axis=1)[:,None,None])).astype('f')
 l=u+median(u)*(1-a)/np.maximum(1.e-6,a)
 out['Sym']=np.minimum(c+a*D,np.minimum(np.maximum(v,floor(hj,j)),np.maximum(l,floor(hg,g))))
 return out
if __name__=='__main__':
 from screen import *
 for cat in sys.argv[1:]:
  z,data,y,gm=prep(cat);rows=[]
  for t in range(5):
   for m,x in pilot(z,data,t).items():rows.append(dict(category=cat,trial=t,model=m,**evalfast(x,y,gm)))
  a=pd.DataFrame(rows);a.to_csv(Path('results','design_'+cat+'.csv'),index=False)
  print(a.groupby('model').agg(worst=('auc','min'),avg=('auc','mean'),maskhit=('recall','mean')).round(2).to_string(),flush=True)
