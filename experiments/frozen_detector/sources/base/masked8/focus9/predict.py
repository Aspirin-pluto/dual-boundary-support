"""One normal photograph. Disjoint bins. Predict the centre from two rings, without any query donors."""
import cv2,numpy as np,json,sys,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parents[1]/'appearance7'/'source'
cv2.setNumThreads(1)
def image(row):
    f=SOURCE/row[1]/row[2]
    buf=f.read_bytes()
    assert hashlib.sha256(buf).hexdigest()==row[4]
    im=cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_COLOR)
    def reduce(x):
        k=np.arange(257)*len(x)//256
        assert np.all(np.diff(k)>0)
        return np.add.reduceat(x,k[:-1],axis=0,dtype='f')/np.diff(k).astype('f')[:,None,None]
    return np.ascontiguousarray(reduce(reduce(im).transpose(1,0,2)).transpose(1,0,2))
def describe(x):
    # No padding. Every predictor sees only different bins. Four opposite directional pairs per radius.
    pairs=[];squares=np.zeros((252,252),'f')
    for r in (1,2):
        for i,j in ((r,0),(0,r),(r,r),(r,-r)):
            a=x[2+i:254+i,2+j:254+j]
            b=x[2-i:254-i,2-j:254-j]
            pairs.append((a+b)*.5)
            squares+=np.einsum('...k,...k->...',a-b,a-b)
    mu=sum(pairs[:4])*.25
    E=np.stack(pairs,axis=2)-mu[:,:,None]
    # Mean squared distance of 16 samples to the centre prediction, plus 2 DN noise floor.
    scale=np.sqrt((.25*squares+np.einsum('...jk,...jk->...',E,E))/(8*3)+4.)
    H=(E/scale[:,:,None,None]).reshape(-1,24)
    Y=((x[2:-2,2:-2]-mu)/scale[:,:,None]).reshape(-1,3)
    return H,Y
def score(d,m):
    H,Y=d;w,V=m
    z=(Y-H@w)@V
    e=np.zeros((256,256),'f')
    e[2:-2,2:-2]=np.sqrt(np.einsum('ij,ij->i',z,z)).reshape(252,252)
    return e.reshape(64,4,64,4).max((1,3))
def fit(d):
    H,Y=d
    a=H.astype('d');y=Y.astype('d')
    K=a.T@a
    W=np.linalg.solve(K+np.eye(24)*max(1.e-6,np.trace(K)/24),a.T@y)
    residual=y-a@W
    C=residual.T@residual/len(a)
    V=np.linalg.inv(np.linalg.cholesky(C+np.eye(3)*max(1.e-6,np.trace(C)/3)).T)
    model=(W.astype('f'),V.astype('f'))
    e=score(d,model)
    return model,np.float32(np.quantile(e,.99)),np.float32(max(1.e-6,e.std()))
def predict(d,fit_model):
    m,threshold,scale=fit_model
    return np.maximum(0.,(score(d,m)-threshold)/scale)
def run(c):
    from eval8 import jobs
    _,ds,r,q=jobs()[c];assert ds=='ad2'
    src=json.loads((SOURCE/'selection.json').read_text())[c]
    assert len(src)==len(r)+len(q)
    # Loop sharing only raw query descriptors. No reference can affect another model.
    fits=[fit(describe(image(row))) for row in src[:5]]
    z=np.zeros((5,len(q),64,64),'f')
    for j,row in enumerate(src[len(r):]):
        d=describe(image(row))
        for t,m in enumerate(fits):
            z[t,j]=predict(d,m)
    assert np.isfinite(z).all() and np.max(z)<65504
    np.savez_compressed(ROOT/'ring'/(c+'.npz'),z=z.astype('f2'))
    print(c,len(q),flush=True)
if __name__=='__main__':
    for c in sys.argv[1:]:run(c)
