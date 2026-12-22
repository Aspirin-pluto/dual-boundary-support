"""Factor check. No original approval/stop oracle. Outputs compared only after sealing."""
from ledger import *
from standalone import cumul,q,verify_sign
from consequence import toff
from fractions import Fraction as F
from concurrent.futures import ProcessPoolExecutor
import time
def paths(key):
    if direct_mode:
        b,n=[np.asarray(direct_scores()[key][i]) for i in ('FF','BB')]
    else:
        ds,p,c,j=key.split(':')
        b,n=np.array([[bysource(ds)[p,c,r,32*int(j)+i] for i in range(32)] for r in range(5)]).transpose(2,0,1)
    A,ts,starts,_=curve(b,b-n)
    ts[0]=F(0)
    if len(ts)>1:ts[-1]=F(1)
    widths=[r-l for l,r in zip(starts,starts[1:]+[1])]
    seq=list(dict.fromkeys([len(A)-1,0]+sorted(range(len(A)),key=lambda i:(-widths[i],-ts[i]))))
    energy=((A.astype(np.int64)-A[0])**2).sum(axis=1)
    w=[math.fsum(float(a)*int(z) for a,z in zip(widths,col)) for col in energy.T]
    order=sorted(range(32),key=lambda i:(-w[i],i))
    assert order==quarters()[key]['Move']
    return A[:,:,order].astype(np.int64),ts,seq,order
def run(A,ts,seq,ask):
    n=len(A)
    rows,idx=np.unique(A.reshape(-1,32),axis=0,return_inverse=True)
    idx=idx.reshape(n,5)
    diff=rows[:,None,:]-A[0][None,:,:]
    ds=A-A[0]
    low=cumul(diff[...,24:])
    own_tail=np.minimum(0,ds[:,:,24:]).sum(-1)
    answers=[]
    rng=np.arange(5)
    for k in range(25):
        p=sum(answers);a=np.asarray(answers,np.int64)
        part=diff[...,:k]@a
        v=part[...,None]+cumul(diff[...,k:])
        good=(v.max(1)>=q(p+np.arange(33-k))).all(axis=-1)
        need=~good[idx[0]]
        assert need.any()
        paid=part[idx,rng]+np.minimum(0,ds[...,k:]).sum(axis=-1)
        ok=(good[idx]&(paid>=0))[:,need].all(1)
        hit=next((i for i in seq if ok[i]),None)
        if hit is not None:return k,str(ts[hit]),int(sum(1<<r for r in rng[need]))
        if k==24:break
        allowed=False
        best=part.copy();inc=np.sort(diff[...,k:24])[...,::-1]
        for j in range(25-k):
            if j:best+=inc[...,j-1]
            gain=((best[...,None]+low).max(1)>=q(p+j+np.arange(9))).all(-1)
            paired=best[idx,rng]+own_tail>=0
            if ((gain[idx]&paired)|gain[idx[0]]).all(1).any():
                allowed=True;break
        if not allowed:break
        answers.append(ask(k))
    return k,None,0
def one(k):
    A,t,s,order=paths(k)
    key=k if direct_mode else toff(k)
    y=read(here/'direct/labels.json')[key]
    lines=[]
    for grid,M,T,S in [('Quarter',np.array(quarters()[k]['A'],np.int64),[F(i,4) for i in range(5)],[4,3,2,1,0]),('Path',A,t,s)]:
        seen=[]
        def ask(l):
            assert len(seen)==l<24
            seen.append(y[order[l]])
            return seen[-1]
        start=time.perf_counter()
        m,wt,mask=run(M,T,S,ask)
        assert len(seen)==m
        lines.append(dict(key=k,grid=grid,k=m,t=wt,mask=mask,ms=1000*(time.perf_counter()-start),observed=seen))
    return lines
def sign():
    with ProcessPoolExecutor(7) as pool:
        lines=[l for a in pool.map(one,list(quarters())) for l in a]
    p=here/(prefix+'factor_signed.json')
    p.write_text(json.dumps(lines),encoding='utf8')
    (here/(prefix+'factor_seal.json')).write_text(json.dumps({i.name:sha(i) for i in (p,here/'factor.py',here/'FACTOR_CHECK.md')}),encoding='utf8')
def check():
    for f,h in read(here/(prefix+'factor_seal.json')).items():assert sha(here/f)==h
    shared={r['key']:r for r in read(here/'standalone_signed.json') if r['task']==('ff' if direct_mode else 'near')}
    out=[]
    for a in read(here/(prefix+'factor_signed.json')):
        g=a['grid'];k=a['key'];m=a['k'];mask=a['mask'];t=F(a['t'] or 0)
        z=k if direct_mode else toff(k)
        y=np.array(read(here/'direct/labels.json')[z],np.int64)[quarters()[k]['Move']]
        assert y[:m].tolist()==a['observed']
        if g=='Quarter':
            ref=shared[k]
            assert (m,t,mask)==(ref['queries'],F(ref['t4'],4),ref['mask'])
            continue
        group,plan,o,c,e=ledger()[k]
        go=mask!=0
        assert not go or (e['decision']=='GO' and m>=e['cost'])
        orig_go=e['decision']=='GO'
        same=int(go and e['mask']==mask and e['cost']==m and F(e['t'])==t)
        B,T,_,_=paths(k)
        old=B[0];selected=old.copy()
        cover=0;safe=None
        if go:
            for r in range(5):
                if mask>>r&1:selected[r]=B[T.index(t),r]
            cover=verify_sign(old,selected,y,m)
        before=old@y;after=selected@y
        coef=50/(sum(y)*(32-sum(y)))
        out.append(dict(key=k,group=dict(history='History',mono='ELPV',poly='ELPV',cloth='AFID03')[group],
             queries=m,go=int(go),original_go=int(orig_go),identical=same,t=str(t),mask=mask,checked=cover,
             gain=coef*(after-before).mean(),W=coef*(after.min()-before.min()),ms=a['ms']))
    save(here/(prefix+'factor.csv'),out)
    summary=[]
    for g in ['History','ELPV','AFID03','all']:
        x=[r for r in out if r['group']==g or g=='all']
        d=dict(group=g,n=len(x),**{k:sum(r[k] for r in x) for k in ('queries','go','original_go','identical','checked')},
               gain=np.mean([r['gain'] for r in x]),W=np.mean([r['W'] for r in x]))
        summary.append(d);print(d)
    save(here/(prefix+'factor_summary.csv'),summary)
if __name__=='__main__':
    assert not quarter
    if '--check' not in sys.argv:sign()
    check()
