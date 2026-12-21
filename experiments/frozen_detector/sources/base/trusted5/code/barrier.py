"""8-connected maximin path height, with no use of masks or adjacent images."""
import numpy as np,ctypes
from pathlib import Path
m=ctypes.CDLL(str(Path(__file__).with_name('saddle.so').resolve()))
f=m.saddles
F=np.ctypeslib.ndpointer(np.float32,flags='C_CONTIGUOUS')
H=np.ctypeslib.ndpointer(np.int16,flags='C_CONTIGUOUS')
f.argtypes=[ctypes.c_int,F,H,H,F,F];f.restype=None
def link(x,j,k):
 x=np.ascontiguousarray(x,'f')
 assert x.shape[1:]==(32,32) and np.isfinite(x).all()
 for i in (j,k):assert i.shape==x.shape and i.dtype.kind in 'iu' and i.min()>=0 and i.max()<=1023
 u=np.empty_like(x);v=np.empty_like(x)
 f(len(x),x,np.ascontiguousarray(j,'i2'),np.ascontiguousarray(k,'i2'),u,v)
 return u,v
