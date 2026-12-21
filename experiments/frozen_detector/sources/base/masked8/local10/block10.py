"""Normal conditional appearance. A whole square stays unseen by the predictor."""
from inputs10 import *
import cv2
cv2.setNumThreads(1)
SCALES=((3,4),(5,8))
def describe10(image,side,r):
    # Only the centre observation sees the held-out region |d|_infty <= r-(side+1)/2.
    h=side//2
    assert r>=side and r-h>h
    A=np.log(cv2.blur(image,(side,side))+8)
    p=np.arange(r+h,256-r-h,2)
    def block(i,j):return A[(p+i*r)[:,None],p+j*r]
    Y=block(0,0)
    P=np.stack([block(i,j) for i,j in [(1,0),(0,1),(1,1),(1,-1),(-1,0),(0,-1),(-1,-1),(-1,1)]],axis=2).reshape(-1,8,3)
    mu=P.mean(1)
    P-=mu[:,None,:]
    L=P.mean(2)
    var=(L**2).mean(1)
    D=(L[:,:4]-L[:,4:])**2
    # Order the four directions by how similar the opposite sides look.
    order=np.argsort(D,axis=1,kind='stable')
    E=np.take_along_axis((P[:,:4]+P[:,4:])*.5,order[:,:,None],axis=1)
    div=np.sqrt(var+0.015**2)
    H=np.column_stack([E.reshape(len(E),12)/div[:,None],np.ones(len(P),'f')])
    Y=(Y.reshape(-1,3)-mu)/div[:,None]
    coherence=(D.min(1)+0.015**2)/(var+0.015**2)
    return H,Y,var,coherence,p
def train(d,conditional=True):
    H,Y,var,coh,p=d
    # Shared bins use only the current normal photograph.
    edges=np.unique(np.quantile(var,np.arange(1,9)/9)) if conditional else np.zeros(0)
    dirs=np.unique(np.quantile(coh,[.25,.5,.75])) if conditional else np.zeros(0)
    grp=np.searchsorted(edges,var)*(len(dirs)+1)+np.searchsorted(dirs,coh)
    W=[];V=[]
    for k in range((len(edges)+1)*(len(dirs)+1)):
        i=(grp==k)
        if i.sum()<64:i=grp//(len(dirs)+1)==k//(len(dirs)+1)
        if i.sum()<64:i=slice(None)
        h=H[i].astype('d');y=Y[i].astype('d')
        K=h.T@h
        pen=np.eye(13)*max(1e-8,np.trace(K[:12,:12])/12)
        pen[-1,-1]=0
        w=np.linalg.solve(K+pen,h.T@y)
        err=y-h@w
        cov=(err.T@err)/len(h)
        # Regularise the conditional covariance. Keep colour residuals.
        v=np.linalg.inv(np.linalg.cholesky(cov+np.eye(3)*max(1e-6,np.trace(cov)/30.))).T
        W.append(w);V.append(v)
    return edges,dirs,np.array(W,'f'),np.array(V,'f')
def predict10(d,fit):
    H,Y,var,coh,p=d
    edges,dirs,W,V=fit
    grp=np.searchsorted(edges,var)*(len(dirs)+1)+np.searchsorted(dirs,coh)
    res=Y-np.einsum('ij,ijk->ik',H,W[grp])
    R=np.einsum('ij,ijk->ik',res,V[grp])
    z=np.sqrt(np.einsum('ij,ij->i',R,R))
    a=np.zeros((256,256),'f')
    a[p[:,None],p]=z.reshape(len(p),len(p))
    return a
def pool(a):
    b=a.reshape(64,4,64,4).transpose(0,2,1,3).reshape(64,64,16)
    return b.max(2),b.argmax(2).astype('u1')
def extract(X):
    return [describe10(X,s,r) for s,r in SCALES]
def generate(ds,model):
    fields=[predict10(d,m) for d,m in zip(ds,model)]
    return pool(np.maximum.reduce(fields))
def fit10(X,conditional):
    ds=extract(X)
    ms=[train(d,conditional) for d in ds]
    raw=generate(ds,ms)[0]
    return ms,np.quantile(raw,.99).astype('f'),max(1e-6,raw.std()),raw.max()
def build(c,name='block',refs=range(5),calc=fit10,describe=extract,make=generate):
    dst=BASE/name;dst.mkdir(exist_ok=True)
    _,ds,r,q=jobs()[c];n=len(r);X=data(c)
    models=[calc(X[t],name!='global') for t in refs]
    z=np.zeros((len(refs),len(q),64,64),'f2')
    ids=np.zeros(z.shape,'u1')
    for j,u in enumerate(X[n:]):
        d=describe(u)
        for b,(m,th,s,top) in enumerate(models):
            raw,k=make(d,m)
            z[b,j]=np.maximum(0.,(raw-th)/s)
            ids[b,j]=np.where(z[b,j]>0,k,0)
    peaks=np.array([(mx-t)/sd for _,t,sd,mx in models],'f2')
    assert np.isfinite(z).all() and np.isfinite(peaks).all()
    np.savez_compressed(dst/(c+'.npz'),z=z,ids=ids,peaks=peaks,refs=np.array(list(refs)))
    print(name,c,peaks,flush=True)
if __name__=='__main__':
    for c in sys.argv[2:]:build(c,sys.argv[1])
