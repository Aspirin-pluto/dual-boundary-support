"""Render the R191 BB arm only, one chunk of reference maps at a time."""
from pathlib import Path as P
import os, json, hashlib
import numpy as np
import cv2
cv2.setNumThreads(1)
SIDE=448
K=2007
def score448(grids):
    assert grids.ndim==3 and grids.shape[1:]==(32,32) and grids.dtype==np.float32
    out=np.empty((len(grids),SIDE,SIDE),np.float32)
    for plane,dst in zip(grids,out):
        cv2.GaussianBlur(cv2.resize(plane,(SIDE,SIDE),interpolation=cv2.INTER_LINEAR),(3,3),4.,dst=dst)
    return out.reshape(-1)

def old(a):
    return np.array([float(v[np.argpartition(v,-K)[-K:]].mean()) for v in a.reshape(len(a),-1)])
def col(x):return x.astype('f4')[:,None,None]
def render(planes):
    a=np.empty((len(planes),448,448),'f4')
    for v,x in zip(planes,a):
        cv2.GaussianBlur(cv2.resize(v,(448,448),interpolation=cv2.INTER_LINEAR),(3,3),4.,dst=x)
    return a


def fuse(base,free,bias,light,grid):
    """The score and heat map use different readouts, just as in R191."""
    n=len(base)
    b,w,z=[score448(a.reshape(n,32,32)).reshape(n,448,448) for a in light]
    A=free+np.maximum(base-free,0)*np.clip((z-w)/np.maximum(b-w,1.e-7),0,1)
    B=render(grid)
    L=np.sqrt(np.maximum(0,old(A)-bias)*old(w))
    G=old(B)
    score=np.sqrt(L*G)
    heat=.5*(A+B*col(A.mean((1,2))/B.mean((1,2))))
    assert heat.dtype==np.float32 and score.dtype==np.float64
    assert np.isfinite(heat).all() and np.isfinite(score).all()
    return heat,score


def merge(folder,light,giant,offset,n,output,scores):
    def sha(p):
        with p.open('rb') as stream:
            return hashlib.file_digest(stream,'sha256').hexdigest()
    root=folder/'native/impeller'
    rec=json.loads((root/'done.json').read_bytes())
    assert rec['selected']==sha(folder/'inputs/impeller/selected.sha256') and rec['n']==n
    for t in range(5):
        p=root/f'ref{t}.npz'
        assert sha(p)==rec['files'][p.name]
        with np.load(p,allow_pickle=False) as d:
            base,free,bias=d['Base'],d['Free'],d['bias']
        assert base.shape==free.shape==(n,SIDE,SIDE) and bias.shape==(n,)
        for i in range(0,n,8):
            j=min(i+8,n)
            sl=slice(offset+i,offset+j)
            h,v=fuse(base[i:j],free[i:j],bias[i:j],light[t,:,sl],giant[t,sl])
            output[t,sl]=h
            scores[t,sl]=v
        del base,free,bias
    output.flush()
