"""Test a shared colour innovation inside a withheld square. Outside-only signal determines the null."""
from chroma import *
def white(d,m):
    y,h=d
    levels,mu,V=m
    ix=np.clip((np.searchsorted(levels,y,'left')+np.searchsorted(levels,y,'right'))//2-128,0,len(mu)-1)
    return np.einsum('ijk,ijkl->ijl',h-mu[ix],V[ix])
def sumwin(field,n):
    return cv2.boxFilter(field,cv2.CV_32F,(n,n),normalize=False,borderType=cv2.BORDER_CONSTANT) if n>1 else field
def joint(d,m,context=True):
    r=white(d,m)
    u=np.concatenate([r,np.sum(r*r,axis=2,keepdims=True)],2)
    a=np.zeros((256,256),'f')
    for side in (1,3):
        # Leave a one-cell separation band so the interior does not explain its own shift.
        hi=side+4;lo=side+2
        f=(sumwin(u,hi)-sumwin(u,lo))/(hi*hi-lo*lo)
        if not context:f[:]=0.
        d0=sumwin(r,side)/side-f[:,:,:2]*side
        e=np.einsum('ijk,ijk->ij',d0,d0)/(1.+np.maximum(f[:,:,2],0)*.5)
        pad=hi//2
        gap=np.s_[pad:-pad,pad:-pad]
        a[gap]=np.maximum(a[gap],e[gap])
    return pool(np.sqrt(a))
def fit_joint(X,context=True):
    d=colours(X)
    m=material(d)
    raw=joint(d,m,context)[0]
    return m,np.quantile(raw,.99).astype('f'),max(1.e-6,raw.std()),raw.max()
if __name__=='__main__':
    for c in sys.argv[2:]:build(c,sys.argv[1],calc=fit_joint,describe=colours,make=joint)
