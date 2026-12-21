"""Rebuild each frozen R10 output directly from the R10 and R9 evidence caches."""
from eval10 import *
from ratio import relative
ROOT11=Path(__file__).resolve().parent
TMP11=Path(os.environ.get('TMP11','/tmp/region11'))
def old(group):
    p=BASE/('joint' if group=='first' else 'other')/'scores.csv.gz'
    a=pd.read_csv(p,float_precision='round_trip').query("model=='joint'").copy()
    assert len(a)==5420
    return a
def episodes(c,group):
    root,ds,refs,qs=jobs()[c];n=len(refs)
    assert ds=='ad2' and n==10 and group in ['first','second']
    Z=tiles(c);m=model7(c)
    if group=='first':
        z0=np.load(PRIOR/'ring'/(c+'.npz'))['z'].astype('f')
        ids0=np.load(PRIOR/'ring'/(c+'_ids.npz'))['ids']
        peaks0=json.loads((PRIOR/'envelope.json').read_text())[c]
        fields=sources10(BASE/'joint',c)
    else:
        z0,peaks0,ids0=read_one(BASE/'other'/'point',c,range(5,10))
        fields=sources10(BASE/'repeat',c)
    for s in range(5):
        t=s if group=='first' else s+5
        b,x,T,o=base7(m,t)
        price,p,_=allowance(b,o,Z[n:],Z[t])
        A=relative(Z[n:],Z[t])*price*p
        first,final=restore(b,x,T,o,Z[n:],Z[t],z0[s],peaks0[s],ids0[s])
        t0=dense(T);x0=dense(x)
        for z,peaks,ids in fields:
            render(first,final,t0,x0,price,z[s],peaks[s],ids[s])
        del t0,x0,first
        yield t,final,x,T,A,p,b,o,Z[n:],Z[t],[(z0[s],peaks0[s],ids0[s])]+[(z[s],peaks[s],ids[s]) for z,peaks,ids in fields]
        del final
def verify(c,t,F,archive):
    ob=archive[(archive.category==c)&(archive.ref==t)].sort_values('view')
    assert (ob.view.to_numpy()==np.arange(len(F))).all()
    ctx=dense8.setup(jobs()[c][0],c)
    assert np.array_equal(ctx.positive,ob.bad.values)
    assert np.array_equal(ctx.small_image,ob.small.values)
    checks=[]
    for j,h in enumerate(F):
        a=h.reshape(-1)
        ix=np.argpartition(a,-dense8.K)[-dense8.K:]
        checks.append(float(a[ix].mean()))
    assert np.array_equal(checks,ob.score.to_numpy()),(c,t,np.max(abs(np.array(checks)-ob.score)))
    # Labels are consulted only after the readout is complete.
    overlap=np.zeros(len(F),int)
    for i,gt in zip(np.flatnonzero(ctx.positive),ctx.gt):
        ix=np.argpartition(F[i].ravel(),-dense8.K)[-dense8.K:]
        overlap[i]=gt[ix].sum()
    assert np.array_equal(overlap,ob.overlap.values)
    return checks
