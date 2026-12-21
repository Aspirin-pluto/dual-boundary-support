"""A normal reference predicts the centre locally. Preserve its physical coordinate when limiting borrowing."""
from veto import *
OUT=BASE/'point'
def restore(b,x,T,o,q,r,z,peak,idx,repay=True):
    g,p,_=allowance(b,o,q,r)
    orig=relative(q,r)*g*p
    v=np.maximum(z-np.quantile(z,.99,axis=(1,2),keepdims=True).astype('f'),0.)
    active=(v>peak)&(g>0)
    y0=dense(T);y1=dense(x)
    delta=dense(orig)
    start=y0+delta
    final=y1+delta
    # A localized floor for the observed centre. Its maximum is the measured discrepancy.
    # Radius equals the outer ring, in pixel-centre coordinates of the 448 grid.
    radius=2.*448/256
    axis=np.arange(-3,4)
    tent=np.maximum(0.,1.-abs(axis)/radius).astype('f')
    kernel=np.outer(tent,tent)
    for i,j,k in np.argwhere(active):
        off=idx[i,j,k]
        h=int((j*4+int(off)//4+.5)*448/256)
        w=int((k*4+int(off)%4+.5)*448/256)
        assert 3<=h<445 and 3<=w<445
        sl=(i,slice(h-3,h+4),slice(w-3,w+4))
        extra=kernel*(v[i,j,k]*g[i,j,k])
        start[sl]=np.maximum(start[sl],y0[sl]+extra)
        final[sl]=np.maximum(final[sl],y1[sl]+(kernel*np.maximum(0.,y0[sl]-y1[sl]) if repay else 0.)+extra)
    assert (final<=start+1e-4).all()
    return start,final
def point(c,repay=True):
    outdir=OUT if repay else BASE/'allow'
    name='Point' if repay else 'Allow'
    root,ds,refs,qs=jobs()[c];n=len(refs)
    assert ds=='ad2'
    Z=tiles(c);m=model7(c)
    z=np.load(BASE/'ring'/(c+'.npz'))['z'].astype('f')
    ids=np.load(BASE/'ring'/(c+'_ids.npz'))['ids']
    peaks=json.loads((BASE/'envelope.json').read_text())[c]
    y,reg,geo,scene=prepare(root,c,ds)
    ctx=dense8.setup(root,c); ix=np.flatnonzero(ctx.small_image)
    masks=ctx.gt[ctx.small_image[ctx.positive]]
    out=[];runs=[]
    for t in range(5):
        b,x,T,o=base7(m,t)
        first,final=restore(b,x,T,o,Z[n:],Z[t],z[t],peaks[t],ids[t],repay)
        initial=np.zeros(len(y),dtype=int)
        if len(ix):
            u=first[ix].reshape(len(ix),-1)
            loc=np.argpartition(u,-dense8.K,axis=1)[:,-dense8.K:]
            initial[ix]=np.take_along_axis(masks,loc,axis=1).sum(axis=1)
        del first
        stats,sc,hits=stage(y,reg,geo,ctx,final)
        del final
        key=dict(category=c,ref=t,model=name)
        runs.append(dict(**key,**stats,initial_hits=int((initial[ix]>0).sum()),hits=int((hits[ix]>0).sum()),small=len(ix)))
        out.append(pd.DataFrame(dict(**key,scene=scene,view=np.arange(len(y)),bad=y,small=ctx.small_image,score=sc,
                      overlap=hits,start_small=np.where(ctx.small_image,initial,-1))))
        print(c,t,flush=True)
    def join(new,old,ext):
        old=pd.read_csv(BASE/'veto'/old,float_precision='round_trip')
        old=old[(old.category==c)&(old.model=='Balance')]
        pd.concat([old,new]).to_csv(outdir/(c+'.'+ext),index=False)
    join(pd.DataFrame(runs),'by_reference.csv','trial')
    join(pd.concat(out),'predictions.csv.gz','imgs')
if __name__=='__main__':
    for c in sys.argv[1:]:
        if c!='--allow':point(c,'--allow' not in sys.argv)
