"""One test of whether a deviation beyond all reference maxima can block local borrowing."""
from ring_eval import *
import json
BASE=ROOT
OUT=BASE/'veto'
def make_maps(b,x,T,o,q,r,z,peak):
    g,p,_=allowance(b,o,q,r)
    cost=relative(q,r)*g
    v=np.maximum(z-np.quantile(z,.99,axis=(1,2),keepdims=True).astype('f'),0.)
    accept=(v>peak)&(v>p)&(cost>0)
    A=cost*np.where(accept,v,p)
    return A,accept.astype('f')
def stage(y,reg,geo,ctx,a):
    s=scores(a)
    per=[]
    native=native_pro(a.ravel(),*geo,details=per)
    q={};sm=dense8.evaluate(ctx,a,s,per,details=q)
    vals=dict(auroc=100*roc_auc_score(y,s),native01=native,pro01=pro(a,reg))
    return vals,s,q['overlap']
def evaluate_one(c):
    root,ds,refs,qs=jobs()[c];n=len(refs)
    assert ds=='ad2'
    Z=tiles(c);m=model7(c)
    z=np.load(BASE/'ring'/(c+'.npz'))['z'].astype('f')
    peaks=json.loads((BASE/'envelope.json').read_text())[c]
    y,reg,geo,scene=prepare(root,c,ds)
    ctx=dense8.setup(root,c); ix=np.flatnonzero(ctx.small_image)
    masks=ctx.gt[ctx.small_image[ctx.positive]]
    out=[];runs=[]
    for t in range(5):
        b,x,T,o=base7(m,t)
        A,V=make_maps(b,x,T,o,Z[n:],Z[t],z[t],peaks[t])
        ob=pd.read_csv(Path('balance',c,str(t),'images.csv.gz'),float_precision='round_trip')
        old=ob.query("model=='Balance'").sort_values('image')
        direct=ob.query("model=='BStart'").sort_values('image')
        assert np.array_equal(old.y,y) and np.array_equal(old.small,ctx.small_image)
        entry=pd.read_csv(Path('balance',c,str(t),'runs.csv'),float_precision='round_trip').query("model=='Balance'").iloc[0]
        initial=np.zeros(len(y),dtype=int)
        a=dense(A);first=dense(T)
        if len(ix):
            u=(first[ix]+a[ix]).reshape(len(ix),-1)
            loc=np.argpartition(u,-dense8.K,axis=1)[:,-dense8.K:]
            initial[ix]=np.take_along_axis(masks,loc,axis=1).sum(axis=1)
        final=dense(x)
        assert float(np.max(final-first))<=1.e-4
        saved=np.maximum(0.,first-final)
        del first
        strength=np.clip(dense(V),0.,1.)
        no_cut_control=stage(y,reg,geo,ctx,final+a)
        full=stage(y,reg,geo,ctx,final+a+strength*saved)
        del final,a,saved,strength
        for model,(stats,sc,hits),start in [('Balance',(entry,old.score.values,old.overlap.values),direct.overlap.values),
                                    ('Envelope',no_cut_control,initial),('Veto',full,initial)]:
            key=dict(category=c,ref=t,model=model)
            assert np.isclose(stats['auroc'],100*roc_auc_score(y,sc))
            runs.append(dict(**key,**{k:stats[k] for k in ['auroc','native01','pro01']},
                 initial_hits=int((start[ix]>0).sum()),hits=int((hits[ix]>0).sum()),small=len(ix)))
            out.append(pd.DataFrame(dict(**key,scene=scene,view=np.arange(len(y)),bad=y,small=ctx.small_image,score=sc,
                         overlap=hits,start_small=np.where(ctx.small_image,start,-1))))
        print(c,t,flush=True)
    pd.DataFrame(runs).to_csv(OUT/(c+'.trial'),index=False)
    pd.concat(out).to_csv(OUT/(c+'.imgs'),index=False)
if __name__=='__main__':
    for c in sys.argv[1:]:evaluate_one(c)
