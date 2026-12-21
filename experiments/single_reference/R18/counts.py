"""Same amount of restored response within every (mid count, late count) stratum."""
import os,sys
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
from pathlib import Path as P
from concurrent.futures import ProcessPoolExecutor
import numpy as np,json,time,hashlib
root=P(__file__).resolve().parent
dest=root/'maps'
old=root.parent/'R16/maps'
sources={c:r for r in [root.parent/'R11',root.parent/'R11/confirm',root.parent/'R14']
            for c in (r/'COHORT.txt').read_text().split()}
arms=['Ref4','Pool4','Diverse','ByCount','InBin','Pair','PairMass']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def make(c):
    start=time.monotonic()
    spec=json.loads((old/('dev.json' if c in list(sources)[:10] else 'check.json')).read_bytes())[c]
    path=old/(c+'.npy');stats=old/(c+'.stats.npy')
    assert sha(path)==spec['sha'] and sha(stats)==spec['counts']
    x=np.load(path)
    assert spec['arms'][:3]==arms[:3]
    v=np.load(stats)[...,0].astype('i')
    assert v.max()<=4
    for t in range(5):
        for i in range(64):
            b,w,d=x[t,:3,i].astype('d')
            assert (b>=w-1.e-6).all() and (d>=w-1.e-6).all() and (d<=b+1.e-6).all()
            gap=np.maximum(b-w,0)
            restore=np.clip(d-w,0,gap)
            p=restore/np.maximum(gap,1.e-10)
            k=v[t,:,i]
            key=k[0]*5+k[1]
            def total(a):return np.bincount(key,weights=a,minlength=25)
            target=total(restore)
            match=gap*(target/np.maximum(total(gap),1.e-10))[key]
            rng=np.random.default_rng(1800+i)
            # Stable grouped order with randomized ordering within each stratum.
            a=key.argsort(kind='stable')
            perm=(key+rng.random(len(key))).argsort()
            assert np.array_equal(key[a],key[perm])
            shuffled=np.empty_like(p)
            shuffled[a]=p[perm]
            part=gap*shuffled
            rem=target-total(part)
            room=np.where(rem[key]>0,gap-part,part)
            balanced=np.clip(part+room*(rem/np.maximum(total(room),1.e-10))[key],0,gap)
            pair=gap*(k*(k-1)/12.).mean(0)
            uniform=gap*pair.sum()/max(gap.sum(),1.e-10)
            x[t,3:,i]=w+np.stack([match,balanced,pair,uniform])
            for j in (3,4):
                assert np.max(np.abs(total(x[t,j,i]-w)-total(d-w)))<1.e-4
            assert abs((x[t,5,i]-x[t,6,i]).sum(dtype='d'))<1.e-4
    f=dest/(c+'.npy')
    np.save(f,x)
    return dict(sha=sha(f),source=spec['sha'],counts=spec['counts'],arms=arms,seconds=time.monotonic()-start)
if __name__=='__main__':
    dest.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        for name,cats in [('dev',list(sources)[:10]),('check',list(sources)[10:])]:
            info=dict(zip(cats,pool.map(make,cats)))
            (dest/(name+'.json')).write_text(json.dumps(info,indent=1))
            print(name,len(info),'sealed',flush=True)
