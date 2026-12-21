"""A shared normal prediction must explain more chromatic variation than remains unexplained.
Each pair is evaluated alone. No label, image ID, product name, or other reference affects this test."""
from region import *
def relative_error(x,m):
    y,h=colours(x)
    levels,mu,_=m
    ix=np.clip((np.searchsorted(levels,y,'left')+np.searchsorted(levels,y,'right'))//2-128,0,len(mu)-1)
    delta=h.astype('d')-mu[ix]
    gain=h-h.mean((0,1),dtype='d')
    left=np.einsum('ijk,ijk->',delta,delta)
    total=np.einsum('ijk,ijk->',gain,gain)
    return left,total
def skill(c):
    root,ds,r,q=jobs()[c];n=len(r)
    X=data(c)
    U=np.array([[relative_error(h,m) for h in X[n:]] for m in [material(colours(im)) for im in X[:5]]])
    dst=BASE/'trust'
    dst.mkdir(exist_ok=True)
    np.save(dst/(c+'.npy'),U)
    print(c,'usable',np.mean(2.*U[:,:,0]<U[:,:,1]),flush=True)
if __name__=='__main__':
    for c in sys.argv[1:]:skill(c)
