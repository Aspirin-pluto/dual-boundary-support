"""Terminal costs on test image patches are the cost to reach the only normal reference.
Edge costs are pair reconstruction energies. No graph edge in this file requires a label.
"""
import numpy as np
def path(c,edges,limit=1024):
 # Evaluate minimax paths ending at a real reference fit. Start with zero-edge paths.
 z=c.reshape(len(c),1024);s=z
 for n in range(limit):
  t=s
  for w,i in edges:
   if i.ndim==3:
    a=np.maximum(w,np.take_along_axis(s[:,:,None],i,axis=1)).min(2)
   else:a=np.maximum(w,np.take_along_axis(s,i,axis=1))
   t=np.minimum(t,a)
  if np.array_equal(t,s):break
  s=t
 else:
  if limit==1024:raise ArithmeticError('more than 1023 edges')
 return s.reshape(c.shape)
def first(c,edges,S):
 z=c.reshape(len(c),-1);s=S.reshape(z.shape)
 t=z.copy();idx=np.zeros(z.shape,'i2')
 for w,i in edges:
  if i.ndim==3:
   v=np.maximum(w,np.take_along_axis(s[:,:,None],i,axis=1));a=v.min(2)
   j=np.take_along_axis(i,v.argmin(2)[:,:,None],2)[:,:,0]
  else:a=np.maximum(w,np.take_along_axis(s,i,axis=1));j=i
  use=a<t;t[use]=a[use];idx[use]=j[use]
 assert np.array_equal(t,s)
 return idx.reshape(c.shape)
