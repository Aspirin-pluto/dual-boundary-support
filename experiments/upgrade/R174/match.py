"""Only differences are in the S feature vectors. Frozen R57/62/94 retrieval, no labels."""
import os
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path as P
import hashlib,json,numpy as np,sys,time,zipfile,io
from concurrent.futures import ProcessPoolExecutor
here=P(__file__).resolve().parent
os.chdir(here)
def sha(p):
    with P(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(P(p).read_bytes())
cfg=read("../R171/inputs.json")

I=np.arange(1024);quad=I//32//16*2+I%32//16
Q=quad.argsort(kind='stable').reshape(4,-1)
others=np.array([[j for j in range(4) if j!=i] for i in range(4)])
near=(abs(I//32-I[:,None]//32)<=2)&(abs(I%32-I[:,None]%32)<=2)

def four(x):return np.partition(x,3,axis=1)[:,:4]
def same(q):
    d=np.maximum(0,1-q@q.T)
    d[near]=np.inf
    return d
def gain(x):
    return np.median(four(same(x)).mean(1))
# Outside each held quadrant, exclude the 2-token guard in Chebyshev distance.
groups=[[Q[h][~near[np.ix_(Q[h],Q[k])].any(axis=1)] for h in others[k]] for k in range(4)]
assert all(sum(map(len,g))==700 for g in groups)
def transport(q,ref,u):
    d=np.maximum(0,1-q@ref.T)
    anchor=ref[np.argpartition(d,3,axis=1)[:,:4]].mean(1)
    residual=q-anchor
    proj=anchor@u
    angles=[]
    aligned=q.copy()
    for ix,areas in zip(Q,groups):
        v=np.stack([residual[a].mean(0) for a in areas])
        v-=(v@u)[:,None]*u
        gram=v@v.T
        S=float((gram[1,0]+gram[2,0]+gram[2,1])/3.)
        m=v.mean(0)
        length=float(np.linalg.norm(m))
        axis=float(np.mean([proj[a].mean() for a in areas]))
        if min(S,axis,length)<=1.e-10:
            angles.append(0.);continue
        theta=np.arctan2(min(length,S/length),axis)
        angles.append(theta)
        w=m/length
        c,s=np.float32(np.cos(theta)-1.),np.float32(np.sin(theta))
        a,b=q[ix]@u,q[ix]@w
        aligned[ix]+=(c*a+s*b)[:,None]*u+(c*b-s*a)[:,None]*w
    return four(d),four(np.maximum(0,1-aligned@ref.T)),angles
def query(q,ref,unit):
    raw,corrected,angles=transport(q,ref,unit)
    d=same(q)
    close=four(d)
    def match(direct):
        b=direct.mean(1)
        pool=four(np.column_stack((direct,close))).mean(1)
        floor=b-np.median(np.median(b[Q],axis=1)[others],axis=1)[quad]
        block=four(np.column_stack((direct,four(np.maximum(d,floor[None,:]))))).mean(1)
        return np.stack([b,pool,block])
    return np.stack([match(raw),match(corrected)]),angles
def unit(x):
    u=x.mean(0)
    return u/np.linalg.norm(u)
def work(arg):
    p,c,t,stage=arg
    begin=time.monotonic()
    dest=P('grids')/(p+'_'+c)
    dest.mkdir(parents=True,exist_ok=True)
    d=P('../R'+p)
    layers=[d/'cache'/(c+'-'+k+'.npy') for k in ('cpu','late')]
    x,y=[np.load(f,mmap_mode='r') for f in layers];n=len(x)-5
    assert x.shape==y.shape==(n+5,1024,384) and x.dtype==y.dtype=='f4'
    f=dest/f'{t}_{stage}.npy';receipt=f.with_suffix('.json')
    fp=[sha('match.py'),sha(d/'cache'/(c+'.json')),cfg[p][c]['light']]
    if receipt.exists():
        res=read(receipt);assert res['spec']==fp and res['hash']==sha(f)
        return
    name=P('../R'+('105b' if p=='62' else '106b'))/'light'/(c+'.npy')
    assert sha(name)==cfg[p][c]['light']
    frozen=np.load(name,mmap_mode='r')[t]
    r,s=x[t],y[t]
    u,v=unit(r),unit(s)
    alpha=gain(r)/max(1.e-7,gain(s))
    z=np.empty((1,3,n,1024),'f')
    angles=[]; maxerr=0.
    for i in range(n):
        left,l=query(x[5+i],r,u)
        right,h=query(y[5+i],s,v)
        raw,z[0,:,i]=.5*(left+alpha*right)
        maxerr=max(maxerr,float(abs(raw-frozen[:,i]).max()))
        angles.extend(l+h)
    assert maxerr<2.e-6,(arg,maxerr)
    assert np.isfinite(z).all() and z.min()>=0 and np.max(z[:,1]-z[:,2])<2e-6 and np.max(z[:,2]-z[:,0])<2e-6
    tmp=f.with_suffix('.part.npy')
    np.save(tmp,z);tmp.replace(f)
    res=dict(hash=sha(f),spec=fp,error=maxerr,angles=len(angles),active=int(np.count_nonzero(angles)),mean_degrees=float(np.rad2deg(np.mean(angles))),seconds=time.monotonic()-begin)
    receipt.with_suffix('.partial').write_text(json.dumps(res))
    receipt.with_suffix('.partial').replace(receipt)
    print(time.strftime('%T'),p,c,t,'stage',stage,'s',round(res['seconds'],1),'err',maxerr,flush=True)
def verify(p,c):
    d=P('../R'+p)
    info=read(d/'cache'/(c+'.json'))
    assert info['spec'][0]==cfg[p][c]['sel']==sha(d/'inputs'/c/'selected.sha256')
    assert info['spec'][4]==sha('../weights/s.safetensors')
    assert info['hashes']==[sha(d/'cache'/(c+'-'+k+'.npy')) for k in ('cpu','late')]
if __name__=='__main__':
    stage=1
    assert __debug__ and stage==1
    jobs=sorted([(p,c,t,stage) for p in cfg for c in cfg[p] for t in range(5)],key=lambda a:-len(cfg[a[0]][a[1]]['pairs'][0]))
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=8) as ex:
        pending=[]
        for p,c,t,_ in jobs:
            if t==0:verify(p,c)
            pending.append(ex.submit(work,(p,c,t,stage)))
        for f in pending:f.result()
    print('Complete',stage,len(jobs),time.monotonic()-start,flush=True)
