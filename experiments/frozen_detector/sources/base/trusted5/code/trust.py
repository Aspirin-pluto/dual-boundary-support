import numpy as np
def take(a,idx):
 return np.take_along_axis(a.reshape(len(a),1024),idx.reshape(len(a),1024),axis=1).reshape(idx.shape)
def expand(a,valid,fill=0.):
 z=np.full((len(a),1024),fill,'f');z[:,valid]=a
 return z.reshape(len(a),32,32)
def matched(c,x,source):
 old=(c-source).sum((1,2),keepdims=True,dtype='d')
 new=(c-x).sum((1,2),keepdims=True,dtype='d')
 alpha=np.divide(new,old,out=np.zeros_like(new),where=old>0)
 assert np.min(alpha)>=0 and np.max(alpha)<=1.00001
 y=(c-(c-source)*alpha).astype('f')
 assert np.max(np.abs((c-y).sum((1,2),keepdims=True,dtype='d')-new))<.0003
 return y
def inputs(z,t):
 c=z['c'][t];idx=z['1index'][:,:,0].reshape(c.shape);v=z['1cost'][:,:,0].reshape(c.shape)
 return c,idx,v,np.minimum(c,v)
def hard(z,data,t):
 c,j,v,b=inputs(z,t);r=data['info'][t,:,0];e=expand(r,data['valid'],np.inf)
 th=np.quantile(data['cal'][t,0],.95)
 test=take(e,j)<=th
 y=np.where(test,b,c)
 return {'Hard':(y,j),'HardMass':(matched(c,y,b),j)}
