"""Reconstruct the exact tenth-round maps with a Point floor. Labels are confined to scoring and pairing."""
from candidate import *
from point import restore,stage
from eval8 import *
def render(start,final,t0,x0,g,z,peak,ids,mode='block',extra=None):
    v=np.maximum(z-np.quantile(z,.99,axis=(1,2),keepdims=True).astype('f'),0.)
    active=(v>peak)&(g>0)
    axis=np.arange(-3,4)
    w=np.maximum(0.,1.-abs(axis)/3.5).astype('f')
    ker=np.outer(w,w)
    for i,j,k in np.argwhere(active):
        off=int(ids[i,j,k]);h=int((j*4+off//4+.5)*448/256);a=int((k*4+off%4+.5)*448/256)
        assert 3<=h<445 and 3<=a<445
        s=(i,slice(h-3,h+4),slice(a-3,a+4))
        inc=ker*(v[i,j,k]*g[i,j,k])
        start[s]=np.maximum(start[s],t0[s]+inc)
        final[s]=np.maximum(final[s],x0[s]+ker*np.maximum(0.,t0[s]-x0[s])+inc)
    assert (final<=start+1.e-4).all()
    return start,final
def evaluate(c,dst):
    root,ds,refs,qs=jobs()[c];n=len(refs)
    assert ds=='ad2'
    Z=tiles(c);m=model7(c)
    z0=np.load(PRIOR/'ring'/(c+'.npz'))['z'].astype('f')
    ids0=np.load(PRIOR/'ring'/(c+'_ids.npz'))['ids']
    peaks0=json.loads((PRIOR/'envelope.json').read_text())[c]
    fields=sources10(dst,c)
    y,reg,geo,scene=prepare(root,c,ds)
    ctx=dense8.setup(root,c);ix=np.flatnonzero(ctx.small_image)
    masks=ctx.gt[ctx.small_image[ctx.positive]]
    runs=[];out=[]
    for t in range(5):
        b,x,T,o=base7(m,t);g=allowance(b,o,Z[n:],Z[t])[0]
        start,final=restore(b,x,T,o,Z[n:],Z[t],z0[t],peaks0[t],ids0[t])
        t0=dense(T);x0=dense(x)
        for z,peaks,ids in fields:
            start,final=render(start,final,t0,x0,g,z[t],peaks[t],ids[t])
        del t0,x0
        initial=np.zeros(len(y),dtype=int)
        if len(ix):
            u=start[ix].reshape(len(ix),-1)
            loc=np.argpartition(u,-dense8.K,axis=1)[:,-dense8.K:]
            initial[ix]=np.take_along_axis(masks,loc,axis=1).sum(axis=1)
        del start
        stats,s,hits=stage(y,reg,geo,ctx,final)
        del final
        key=dict(category=c,ref=t,model=dst.name)
        runs.append(dict(**key,**stats,initial_hits=int((initial[ix]>0).sum()),hits=int((hits[ix]>0).sum()),small=len(ix)))
        out.append(pd.DataFrame(dict(**key,scene=scene,view=np.arange(len(y)),bad=y,small=ctx.small_image,score=s,
                      overlap=hits,start_small=np.where(ctx.small_image,initial,-1))))
    pd.DataFrame(runs).to_csv(dst/(c+'.run'),index=False)
    pd.concat(out).to_csv(dst/(c+'.pred'),index=False)
    print('scored',dst.name,c,flush=True)
if __name__=='__main__':
    for c in sys.argv[2:]:evaluate(c,BASE/sys.argv[1])
