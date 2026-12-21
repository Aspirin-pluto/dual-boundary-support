"""Evaluate the same 448 scores against the original 8-connected components.

Only diagram geometry and counts, no full native masks, are saved. An original
pixel at location (y,x) takes the 448-cell score that contains its centre.
"""
import csv, os, sys, json, argparse, hashlib
from pathlib import Path
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
from PIL import Image
import cv2
cv2.setNumThreads(1)
HERE=Path(__file__).resolve().parent
DATA=HERE.parent/'freshdata'
STUDY=HERE.parent/'study'
GEOM=HERE/'geometry'
RESULTS=HERE/'results'
SIDE=448
MODELS=('local_author','directional','contrast','corrected_local','extra')
def cells(length,n):
    """Integer-exact half-open cells, including centres on a cell boundary."""
    return ((2*np.arange(length,dtype=np.int64)+1)*n)//(2*length)

def component_cells(mask,n,offset):
    """Sparse (local component, global cell, native count) with 8-connectivity."""
    h,w=mask.shape
    count,comp=cv2.connectedComponents(np.ascontiguousarray(mask,dtype=np.uint8),connectivity=8,ltype=cv2.CV_32S)
    assert count>1
    iy,ix=np.nonzero(mask)
    lab=comp[iy,ix].astype(np.int64)-1
    code=lab*(n*n)+cells(h,n)[iy]*n+cells(w,n)[ix]
    key,mass=np.unique(code,return_counts=True)
    assert np.array_equal(np.unique(key//(n*n)),np.arange(count-1))
    assert mass.sum()==np.count_nonzero(mask)
    return (key%(n*n)+offset).astype(np.int32),mass.astype(np.int32),np.bincount(key//(n*n))

def background(shape,n,positions,mass):
    """Cell multiplicity minus ALL component mass, including repeated indices."""
    weight=np.empty((len(shape),n,n),dtype=np.int16)
    cache={}
    for j,(h,w) in enumerate(shape):
        if (h,w) not in cache:
            a=np.bincount(cells(int(h),n),minlength=n)
            b=np.bincount(cells(int(w),n),minlength=n)
            m=a[:,None]*b[None,:]
            assert m.max()<=np.iinfo(weight.dtype).max
            cache[h,w]=m.astype(weight.dtype)
        weight[j]=cache[h,w]
    weight=weight.reshape(-1)
    np.subtract.at(weight,positions,mass)
    assert weight.min()>=0
    assert weight.sum(dtype=np.int64)+mass.sum(dtype=np.int64)==np.prod(shape,axis=1,dtype=np.int64).sum()
    return weight

def thresholds(scores,weight,limit=.01):
    """Exact order statistics of the virtual expanded background pixel vector."""
    assert scores.ndim==1 and scores.shape==weight.shape and np.isfinite(scores).all()
    N=int(weight.sum(dtype=np.int64))
    assert N>0
    q=np.linspace(0,limit,301)[1:]
    ranks=np.floor((1-q)*(N-1)).astype(np.int64)
    needed=N-int(ranks[-1])
    n=scores.size
    # Only a small number of enough highest scoring cells is normally required.
    # Collapse ALL cells at the pivot to a single weight to bound large ties.
    take=min(n,max(1,int(np.ceil(n*limit*1.5))))
    while True:
        pivot=np.partition(scores,n-take)[n-take]
        selected=(scores>pivot)&(weight>0)
        high_mass=weight[selected]
        equal_mass=weight.sum(where=scores==pivot,dtype=np.int64)
        tail=high_mass.sum(dtype=np.int64)+equal_mass
        if tail>=needed:
            break
        assert take<n
        take=min(n,2*take)
    high=scores[selected]
    order=np.argsort(high)
    values=high[order]
    weights=high_mass[order].astype(np.int64)
    if equal_mass:
        values=np.r_[np.asarray([pivot],dtype=values.dtype),values]
        weights=np.r_[equal_mass,weights]
    cum=np.r_[np.int64(N-tail),np.int64(N-tail)+np.cumsum(weights)]
    assert cum[-1]==N and np.all(weights>0)
    # ranks are zero-based. Include pixels tied at the selected score in the FPR.
    cuts=values[np.searchsorted(cum[1:],ranks,side='right')]
    fpr=(N-cum[np.searchsorted(values,cuts,side='left')])/N
    return cuts,fpr

def native_pro(scores,bg,positions,mass,boundaries,limit=.01,details=None):
    cuts,fp=thresholds(scores,bg,limit)
    fg=scores[positions]
    per=[]
    for a,b in zip(boundaries[:-1],boundaries[1:]):
        v=fg[a:b]
        idx=np.argsort(v)
        count=np.r_[np.int64(0),np.cumsum(mass[a:b][idx],dtype=np.int64)]
        covered=1.-count[np.searchsorted(v[idx],cuts,side='left')]/count[-1]
        per.append(covered)
    t=np.r_[0.,fp]
    if details is not None:
        cov=np.column_stack((np.zeros(len(per)),np.asarray(per)))
        width=np.diff(np.minimum(t,limit))
        frac=np.divide(width,np.diff(t),out=np.zeros_like(width),where=np.diff(t)>0)
        integ=(cov[:,:-1]+.5*frac*np.diff(cov,axis=1))@width+np.maximum(0.,limit-t[-1])*cov[:,-1]
        details.extend((100*integ/limit).tolist())
    m=np.r_[0.,np.mean(per,axis=0)]
    idx=np.searchsorted(t,limit,side='right')
    if t[-1]>limit:
        m=np.r_[m[:idx],np.interp(limit,t,m)]
        t=np.r_[t[:idx],limit]
    elif t[-1]<limit:
        m=np.r_[m,m[-1]]
        t=np.r_[t,limit]
    return float(100*np.trapezoid(m,t)/limit)

def score448(grids):
    assert grids.ndim==3 and grids.shape[1:]==(32,32) and grids.dtype==np.float32
    out=np.empty((len(grids),SIDE,SIDE),np.float32)
    for plane,dst in zip(grids,out):
        cv2.GaussianBlur(cv2.resize(plane,(SIDE,SIDE),interpolation=cv2.INTER_LINEAR),(3,3),4.,dst=dst)
    return out.reshape(-1)

