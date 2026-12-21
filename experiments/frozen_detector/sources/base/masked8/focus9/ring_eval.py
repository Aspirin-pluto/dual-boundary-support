from eval8 import *
from ratio import relative
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def upgrade(b,x,T,o,q,r,z):
    g,p,_=allowance(b,o,q,r)
    A=relative(q,r)*g*np.maximum(p,z)
    return A
def run(c):
    root,ds,refs,qs=jobs()[c];n=len(refs)
    assert ds=='ad2'
    Z=tiles(c);m=model7(c)
    z=np.load(ROOT/'ring'/(c+'.npz'))['z'].astype('f')
    y,reg,geo,scene=prepare(root,c,ds)
    ctx=dense8.setup(root,c)
    ix=np.flatnonzero(ctx.small_image)
    masks=ctx.gt[ctx.small_image[ctx.positive]]
    out=[];runs=[]
    for t in range(5):
        b,x,T,o=base7(m,t)
        A=upgrade(b,x,T,o,Z[n:],Z[t],z[t])
        ob=pd.read_csv(Path('balance',c,str(t),'images.csv.gz'),float_precision='round_trip')
        old=ob.query("model=='Balance'").sort_values('image')
        direct=ob.query("model=='BStart'").sort_values('image')
        assert np.array_equal(old.y,y) and np.array_equal(old.small,ctx.small_image)
        entry=pd.read_csv(Path('balance',c,str(t),'runs.csv'),float_precision='round_trip').query("model=='Balance'").iloc[0]
        vals,s,per,sm,q=assess((x,A),y,reg,geo,ctx)
        initial=np.zeros(len(y),dtype=int)
        if len(ix):
            u=(dense(T[ix])+dense(A[ix])).reshape(len(ix),-1)
            loc=np.argpartition(u,-dense8.K,axis=1)[:,-dense8.K:]
            initial[ix]=np.take_along_axis(masks,loc,axis=1).sum(axis=1)
        for model,stats,sc,hits,start in [('Balance',entry,old.score.values,old.overlap.values,direct.overlap.values),
                                        ('Ring',vals,s,q['overlap'],initial)]:
            key=dict(category=c,ref=t,model=model)
            assert np.isclose(stats['auroc'],100*roc_auc_score(y,sc))
            runs.append(dict(**key,**{k:stats[k] for k in ['auroc','native01','pro01']},
                 initial_hits=int((start[ix]>0).sum()),hits=int((hits[ix]>0).sum()),small=len(ix)))
            out.append(pd.DataFrame(dict(**key,scene=scene,view=np.arange(len(y)),bad=y,small=ctx.small_image,score=sc,
                         overlap=hits,start_small=np.where(ctx.small_image,start,-1))))
        print(c,t,flush=True)
    pd.DataFrame(runs).to_csv(ROOT/(c+'.trial'),index=False)
    pd.concat(out).to_csv(ROOT/(c+'.imgs'),index=False)
if __name__=='__main__':
    for c in sys.argv[1:]:run(c)
