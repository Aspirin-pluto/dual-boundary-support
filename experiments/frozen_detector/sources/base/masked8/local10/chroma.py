"""Predict the family of normal chromaticities across brightness from a single support.
The surrounding ring supplies a contextual offset and an extrapolation penalty."""
from block10 import *
def colours(X):
    U=np.log(X+4.)
    l=U.mean(2)
    return l,np.stack((U[:,:,0]-U[:,:,1],U[:,:,2]-U[:,:,1]),2)
def material(d):
    y,h=d
    # Reference-only sorted brightness neighbourhood. Minimum neighbourhood 256 bins.
    k=np.argsort(y.ravel());y=y.ravel()[k];h=h.reshape(-1,2)[k].astype('d')
    # Summed moments over closest brightness quantiles with symmetric rank windows.
    def rolling(x):
        summed=np.cumsum(x,axis=0,dtype='d')
        summed=np.concatenate([np.zeros_like(summed[:1]),summed])
        return (summed[256:]-summed[:-256])/256
    M=rolling(h)
    Q=rolling(h[:,:,None]*h[:,None,:])-M[:,:,None]*M[:,None,:]
    L=np.linalg.cholesky(Q+np.eye(2)*.008**2)
    V=np.linalg.inv(L).transpose(0,2,1)
    return y,M.astype('f'),V.astype('f')
def likelihood(d,m,context=True):
    y,h=d
    levels,mu,V=m
    # Use the same reference prediction for tied levels.
    ix=np.clip((np.searchsorted(levels,y,'left')+np.searchsorted(levels,y,'right'))//2-128,0,len(mu)-1)
    r=np.einsum('ijk,ijkl->ijl',h-mu[ix],V[ix])
    if context:
        avg=np.zeros((252,252,2),'f')
        var=np.zeros((252,252),'f')
        for a,b in [(2,0),(0,2),(2,2),(2,-2),(-2,0),(0,-2),(-2,-2),(-2,2)]:
            u=r[2+a:254+a,2+b:254+b]
            avg+=u
            var+=np.einsum('ijk,ijk->ij',u,u)
        delta=r[2:-2,2:-2]-.125*avg
        z=np.einsum('ijk,ijk->ij',delta,delta)/(1+var/16)
    else:
        u=r[2:-2,2:-2]
        z=np.einsum('ijk,ijk->ij',u,u)
    plane=np.zeros((256,256),'f')
    plane[2:-2,2:-2]=np.sqrt(z)
    return pool(plane)
def fit_material(X,context=True):
    d=colours(X)
    m=material(d)
    raw=likelihood(d,m,context)[0]
    return m,np.quantile(raw,.99).astype('f'),max(1.e-6,raw.std()),raw.max()
if __name__=='__main__':
    for c in sys.argv[2:]:build(c,sys.argv[1],calc=fit_material,describe=colours,make=likelihood)
