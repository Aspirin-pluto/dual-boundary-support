"""Frozen replication. Categories previously exposed to R11 or R14. No parameter selection."""
import topology as model
from topology import *
import sys
sys.path.insert(0,str(root))
import evaluate as ev
assert P(ev.__file__).resolve()==root/'evaluate.py'
roots=[data/'confirm',root.parent/'R14']
sources={c:r for r in roots for c in (r/'COHORT.txt').read_text().split()}
outdir=root/'replicate'
def more(c):
    r=sources[c]
    p=r/'cpu'/(c+'.npy')
    assert sha(p)==json.loads((r/'layers/context.json').read_bytes())[c]['input'][0]
    start=time.monotonic()
    x=np.load(p)
    maps=np.empty((5,len(arms),64,1024),'f')
    for i,q in enumerate(x[5:]):
        d=1-q@q.T
        d[~far]=np.inf
        perm=np.random.default_rng(20261222+i).permutation(1024)
        for t,re in enumerate(x[:5]):
            a=np.maximum(0,1-q@re.T).min(1)
            maps[t,:,i]=rules(a,d,perm)
            np.testing.assert_allclose(maps[t,1,i],np.minimum(a,d.min(1)),atol=1.e-6)
    for j in (3,4,6):np.testing.assert_allclose(maps[:,j].sum(-1,dtype='d'),maps[:,2].sum(-1,dtype='d'),atol=.0001,rtol=0)
    path=outdir/(c+'.npy')
    np.save(path,maps)
    print('sealed',c,flush=True)
    return dict(sha=sha(path),features=sha(p),arms=arms,secs=time.monotonic()-start)
def check(c):
    ev.data=sources[c]
    ev.dest=outdir
    ev.one(c)
if __name__=='__main__':
    outdir.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        info=dict(zip(sources,pool.map(more,sources)))
        (outdir/'sealed.json').write_text(json.dumps(info,indent=1))
        list(pool.map(check,sources))
