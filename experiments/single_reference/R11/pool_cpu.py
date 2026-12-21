"""Fixed support-count experiment. No labels in nearest-neighbor scoring."""
from context_cpu import P,np,sha,far,json,sys
arms=['NN','Free','NN4','Ref4','Borrow4','Separate4','Pool2','Pool4','Pool8','Pool16','Mass4']

def nearest(d):
    return np.sort(np.partition(d,15,axis=1)[:,:16],axis=1)

def score(x):
    for q in x[5:]:
        d=np.maximum(0,1-q@q.T)
        d[~far]=np.inf
        b=nearest(d)
        lo=b[:,0]
        hi=b[:,:4].mean(1)
        out=[]
        for r in x[:5]:
            a=nearest(np.maximum(0,1-q@r.T))
            nn=a[:,0]
            nn4=a[:,:4].mean(1)
            union=np.sort(np.column_stack((a,b)),axis=1)
            p2,p4,p8,p16=[union[:,:k].mean(1) for k in (2,4,8,16)]
            free=np.minimum(nn,lo)
            ref=np.minimum(nn4,lo)
            both=np.minimum(nn4,hi)
            assert (free<=p4+1e-6).all() and (p4<=both+1e-6).all()
            rate=(nn4-p4).sum(dtype='d')/max(1e-8,(nn4-free).sum(dtype='d'))
            mass=nn4-(nn4-free)*rate
            assert abs(mass.sum()-p4.sum(dtype='d'))<.0001
            out.append([nn,free,nn4,ref,np.minimum(nn,hi),both,p2,p4,p8,p16,mass])
        yield out

def run(folder):
    folder.mkdir(exist_ok=True)
    hold=folder.name=='hold'
    meta={}
    cats=P('hold/cats.txt' if hold else 'COHORT.txt').read_text().split()
    for c in cats:
        src=(folder if hold else P('cpu'))/(c+'.npy')
        if not hold:assert sha(src)==json.loads(P('cpu/seal.json').read_text())[c][0]
        maps=np.asarray(list(score(np.load(src))),dtype='f').transpose(1,2,0,3)
        assert maps.shape==(5,len(arms),64,1024) and np.isfinite(maps).all()
        if not hold:
            orig=np.load(P('rarity')/(c+'.context.npy'))
            np.testing.assert_allclose(maps[:,[1,3,4,7]],orig[:,[0,7,6,5]],atol=3e-6)
        p=folder/(c+'.context.npy')
        np.save(p,maps)
        meta[c]=dict(input=sha(src),maps=sha(p),arms=arms,plan=sha(P('POOL_PLAN.md')),script=sha(P(__file__)))
        print('SEALED',c,flush=True)
    (folder/'context.json').write_text(json.dumps(meta,indent=1))

if __name__=='__main__':run(P(sys.argv[1]))
