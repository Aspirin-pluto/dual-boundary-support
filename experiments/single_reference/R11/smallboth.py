"""Single-reference inference given the frozen Free score and two DINOv2-S feature grids.

Each input grid contains 1024 unit vectors (32x32 row-major). Average the
token activations before normalization over layers 5-8 and 9-12 separately.
The calling detector keeps the original Free heatmap. No annotations required.
"""
import numpy as np
import cv2

_index=np.arange(1024)
_exclude=np.maximum(np.abs(_index[:,None]//32-_index//32),
                    np.abs(_index[:,None]%32-_index%32))<=2

def _check(a):
    a=np.asarray(a,dtype='f')
    if a.shape!=(1024,384) or not np.isfinite(a).all() or np.max(np.abs(np.linalg.norm(a,axis=1)-1))>1e-4:
        raise ValueError('Expected 1024 normalized 384-dimensional DINOv2-S tokens')
    return a

def _four(x,y=None):
    d=np.maximum(0.,1.-x@(x if y is None else y).T)
    if y is None:d[_exclude]=np.inf
    return np.partition(d,3,axis=1)[:,:4]

def _average(a,b):
    return np.partition(np.column_stack((a,b)),3,axis=1)[:,:4].mean(1)

class Query:
    """Reuse only across competing references for the very same query."""
    def __init__(self,mid,late):
        self.tokens=(_check(mid),_check(late))
        self.local=tuple(_four(t) for t in self.tokens)

class SingleReference:
    def __init__(self,mid,late):
        self.tokens=(_check(mid),_check(late))
        a,b=[np.median(_four(t).mean(1)) for t in self.tokens]
        self.scale=a/max(b,np.float32(1e-7))

    def score(self,query,free_score):
        if not np.isfinite(free_score) or free_score<0:
            raise ValueError('Expected a finite non-negative Free score')
        u,v=[_average(_four(x,y),b) for x,y,b in zip(query.tokens,self.tokens,query.local)]
        grid=((u+self.scale*v)*.5).reshape(32,32).astype('f')
        heat=cv2.resize(grid,(448,448),interpolation=cv2.INTER_LINEAR)
        smoothed=cv2.GaussianBlur(heat,(3,3),4.)
        small=float(np.partition(smoothed.ravel(),-2007)[-2007:].mean())
        return float(np.sqrt(float(free_score)*small))
