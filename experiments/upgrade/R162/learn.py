"""R162 fixed estimator and gates. NumPy only. Training targets never enter act()."""
import numpy as np
RECIPES=('paired','ref','broken')
REASONS=('accept','nonpositive','disagree','source_sensitive','hot_unsafe')
ARMS=('Zero','Offset','Half','Safe161','All','Random','RefOnly','Broken','Guard','Swap')
def product(c):
    return c.split('_',1)[1]
def family(c):
    p=product(c)
    if p.startswith('pcb'):return 'pcb'
    if p.startswith('macaroni'):return 'macaroni'
    if p in ('pipe_fryum','fryum'):return 'fryum'
    return p

def paired_table(d,recipe):
    """Use all three off-diagonal partners with equal weight for the broken pairing."""
    j=np.arange(4)
    a,b=(np.where(~np.eye(4,dtype=bool)) if recipe=='broken' else (j,j))
    idx=np.argsort(-d['zero'][:,a],kind='stable',axis=-1)[...,:11]
    if recipe=='ref':
        x=np.broadcast_to(d['x0'][:,None],(5,4,1024,7))
        p=np.broadcast_to(d['power0'][:,None],(5,4,1024))
        h=d['inner0']
    else:
        x,p,h=d['x'][:,b],d['power'][:,b],d['inner'][:,a,b]
    assert x.shape==(*h.shape,7) and p.shape==h.shape
    def moment(x,p,h):
        X=x.reshape(-1,7).astype('f8')
        P=p.reshape(-1).astype('f8')
        H=h.reshape(-1).astype('f8')
        return X.T@np.column_stack((P[:,None]*X,H))/len(X)
    return np.stack([moment(x,p,h),moment(np.take_along_axis(x,idx[...,None],2),
            np.take_along_axis(p,idx,2),np.take_along_axis(h,idx,2))])

def compress(source):
    return np.stack([paired_table(source,k) for k in RECIPES])

def train(sources,held):
    # Refuse target-group statistics even if included by the caller.
    assert sources and all(family(c)!=held for c in sources)
    fams=sorted({family(c) for c in sources})
    assert len(fams)==11
    grouped=[]
    for f in fams:
        cats=sorted({product(c) for c in sources if family(c)==f})
        grouped.append(np.mean([np.mean([sources[c] for c in sources if product(c)==p],axis=0) for p in cats],axis=0))
    v=np.stack(grouped)
    means=np.stack([v.mean(0)]+[np.delete(v,t,axis=0).mean(0) for t in range(len(fams))])
    g,h=means[...,:7].copy(),means[...,7:]
    idx=np.arange(7)
    g[...,idx,idx]+=g[...,idx,idx]*.01+1e-12
    beta=np.linalg.solve(g,h)[...,0].transpose(1,2,0,3)
    assert beta.shape==(3,2,12,7) and np.isfinite(beta).all()
    return beta,['full']+fams

def act(x,beta):
    """Return candidate intensity, protected intensity and first veto. No y, p or h."""
    assert x.shape[-2:]==(1024,7) and beta.shape==(2,12,7)
    pred=(x.astype('f8')@beta.reshape(24,7).T).reshape(*x.shape[:-1],2,12)
    a=np.clip(pred[...,0,0],0.,1.)
    reason=np.select([a<=0,x[...,5]<=0,2*pred[...,0,:].min(-1)<=a,2*pred[...,1,:].min(-1)<=a],
                     [1,2,3,4],default=0).astype('u1')
    return a,np.where(reason==0,a,0.),reason

def random_control(a,guard):
    """One fixed random permutation restricted to eligible positions within each block."""
    order=np.random.default_rng(162).permutation(64)
    full=a.reshape(-1,64)
    accepted=(guard>0).reshape(-1,64)
    keep=np.zeros_like(accepted)
    for row,src,dst in zip(full,accepted,keep):
        eligible=row>0
        shuffled=order[eligible[order]]
        dst[eligible]=src[shuffled]
    assert (keep.sum(1)==accepted.sum(1)).all()
    return a*keep.reshape(a.shape)

def forecast(x,x0,beta):
    a,g,r=act(x,beta[0])
    null=act(x0,beta[1])[1]
    broken=act(x,beta[2])[1]
    return dict(All=a,Guard=g,Reason=r,Random=random_control(a,g),RefOnly=null,Broken=broken)

def decision(rows):
    assert len(rows)==len({r['product'] for r in rows})==9
    def avg(k):return float(np.mean([r[k] for r in rows]))
    wins=sum(int(r['Guard']<r['Offset']) for r in rows)
    basic={f'beat_{m}':avg('Guard')<avg(m) for m in ['Swap','Zero','Offset','Half']}
    basic.update(five_offset=wins>=5)
    basic.update({f'tail_le_{m}':avg('Guard_tail')<=avg(m+'_tail') for m in ['Zero','Half','Offset']})
    external={f'beat_{m}':avg('Guard')<avg(m) for m in ['RefOnly','Broken']}
    refusal=dict(accept=avg('accept')>0,active_rejection=avg('eligible')>avg('accept'),
                 beat_random=avg('Guard')<avg('Random'),tail_le_random=avg('Guard_tail')<=avg('Random_tail'),
                 tail_le_all=avg('Guard_tail')<=avg('All_tail'))
    result=dict(basic=basic,external=external,refusal=refusal)
    return dict(**result,offset_wins=wins,passed=all(all(t.values()) for t in result.values()))
