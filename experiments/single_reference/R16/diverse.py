"""Re-use the two cached SmallBoth depths. Query and reference remain disjoint."""
import os,sys
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
from pathlib import Path as P
from concurrent.futures import ProcessPoolExecutor
import numpy as np,json,time,hashlib
root=P(__file__).resolve().parent
dest=root/'maps'
sources={c:r for r in [root.parent/'R11',root.parent/'R11/confirm',root.parent/'R14']
            for c in (r/'COHORT.txt').read_text().split()}
idx=np.arange(1024)
near=np.maximum(abs(idx[:,None]//32-idx//32),abs(idx[:,None]%32-idx%32))<=2
arms=['Ref4','Pool4','Diverse','Rewired','One','Mass','Shuffle']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def four(d):return np.partition(d,3,axis=1)[:,:4]
def diverse(d,ban):
    a=d.copy()
    out=[]
    for n in range(4):
        best=a.argmin(1)
        out.append(a[idx,best])
        if n<3:a[ban[best]]=np.inf
    return np.stack(out,1)
def layer(x,i,permutation):
    q=x[i+5]
    d=np.maximum(0.,1-q@q.T)
    d[near]=np.inf
    plain=four(d)
    spaced=diverse(d,near)
    fake=diverse(d,near[permutation][:,permutation])
    sel=np.argpartition(d,3,axis=1)[:,:4]
    results=[];stats=[]
    for r in x[:5]:
        z=four(np.maximum(0.,1-q@r.T))
        def mix(y):return four(np.column_stack([z,y])).mean(1)
        a=mix(plain)
        h=mix(spaced)
        assert (a<=h+2.e-6).all()
        results.append([z.mean(1),a,h,mix(fake),mix(spaced[:,:1])])
        filled=np.take_along_axis(d,sel,axis=1)<=four(np.column_stack([z,plain])).max(1)[:,None]
        close=np.triu(near[sel[:,:,None],sel[:,None,:]]&filled[:,:,None]&filled[:,None,:],1).any((1,2))
        stats.append(np.stack([filled.sum(1),close,h>a+1e-6],1))
    return np.array(results),np.array(stats)
def make(c):
    start=time.monotonic()
    r=sources[c]
    info=json.loads((r/'layers/context.json').read_text())[c]
    x,y=[r/folder/(c+'.npy') for folder in ['cpu','late']]
    p=r/'layers'/(c+'.context.npy')
    assert info['input']==[sha(x),sha(y)] and sha(p)==info['maps']
    mid,late=np.load(x),np.load(y)
    k=np.asarray(info['scale'],'f')[:,None,None]
    out=np.empty((5,len(arms),64,1024),'f')
    stats=np.empty((5,2,64,1024,3),'uint8')
    for i in range(64):
        rng=np.random.default_rng(1600+i)
        perm=rng.permutation(1024)
        m,sm=layer(mid,i,perm)
        l,sl=layer(late,i,perm)
        stats[:,0,i]=sm
        stats[:,1,i]=sl
        z=(m+k*l)*.5
        out[:,:5,i]=z
        base,free,candidate=z[:,0],z[:,1],z[:,2]
        gap=np.maximum(0,base-free)
        add=np.maximum(0,candidate-free)
        def total(a):return a.sum(1,keepdims=True,dtype='d')
        out[:,5,i]=free+gap*total(add)/np.maximum(1.e-12,total(gap))
        part=gap*(add/np.maximum(1.e-8,gap))[:,rng.permutation(1024)]
        delta=total(add)-total(part)
        room=np.where(delta>0,gap-part,part)
        out[:,6,i]=free+np.clip(part+room*delta/np.maximum(1.e-12,total(room)),0,gap)
    assert np.isfinite(out).all() and (out[:,2]>=out[:,1]-2.e-6).all()
    for n in [5,6]:np.testing.assert_allclose(out[:,2].sum(2,dtype='d'),out[:,n].sum(2,dtype='d'),atol=.0001,rtol=0)
    old=np.load(p,mmap_mode='r')
    for n,a in enumerate(['SeparateNN4','Average']):
        j=info['arms'].index(a)
        np.testing.assert_allclose(out[:,n],old[:,j],atol=4e-6)
        out[:,n]=old[:,j]
    f=dest/(c+'.npy');s=dest/(c+'.stats.npy')
    np.save(f,out);np.save(s,stats)
    sec=time.monotonic()-start
    print('sealed',c,round(sec,2),'seconds',flush=True)
    return dict(sha=sha(f),counts=sha(s),arms=arms,seconds=sec,source=info['input'])
if __name__=='__main__':
    dest.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        for name,cats in [('dev',list(sources)[:10]),('check',list(sources)[10:])]:
            meta=dict(zip(cats,pool.map(make,cats)))
            (dest/(name+'.json')).write_text(json.dumps(meta,indent=1))
