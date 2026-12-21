from screen import *
def explain(z,data,t):
 c,j,v,b=inputs(z,t);u=z['baseline'].reshape(c.shape);g=z['nearest'].reshape(c.shape)
 info=data['info'][t];cal=data['cal'][t];valid=data['valid']
 e,a,sh,q,mu,l,r=[expand(x,valid) for x in info.transpose(1,0,2)]
 th=np.quantile(cal[0],.95)
 both=(e>th)&(take(e,j)>th)
 strict=np.where(both,c,b)
 # Reconstruction uncertainty. Unit-norm neighborhoods and least-squares projection.
 def orth(m):return 1-np.maximum(0.,1-.5*m)**2
 confidence=orth(np.quantile(cal[3],.95))
 qq=orth(np.quantile(info[:,3],.95,axis=1)[:,None,None])
 # Similarity reliability: fraction explained compared with fraction unexplained.
 def odds(w):return w*w/((1-w)**2+w*w)
 lref=odds(confidence)
 ltest=odds(qq)
 out={'Shared':strict,'Blind':b,'U':u,'Ucenter':np.maximum(0.,u-median(u)),'Uratio':u/(median(u)+1.e-7),
 'Ulocal':np.maximum(0.,u-local(u)),'Urel':u/(local(u)+1.e-7)}
 out['RefDispersion']=(1-lref)*strict+lref*u
 out['LocalDispersion']=(1-odds(orth(q)))*strict+odds(orth(q))*u
 out['CrossDispersion']=(1-ltest)*strict+ltest*u
 out['RefOffset']=(1-lref)*strict+lref*np.minimum(c+np.maximum(0.,median(u-c)),u)
 out['ScaledRef']=(1-lref)*strict/(median(strict)+1.e-6)+lref*u/(median(u)+1.e-6)
 # Allow normal peers that have no evidence of being jointly contaminated.
 out['Corroborated']=np.where((e>th)&(take(e,g)>th),c,np.minimum(c,u))
 return out
