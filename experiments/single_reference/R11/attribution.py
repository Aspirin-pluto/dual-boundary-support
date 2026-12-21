"""Post hoc mask interventions only. Never used to produce detector scores."""
from native_cpu import P,np,Image,sha,cats,auc,write,score448,json,ProcessPoolExecutor
from native_tools import cells
from scipy.stats import rankdata

def inspect(c):
    spec=json.loads(P('direction/context.json').read_text())[c]
    edge=P('direction')/(c+'.edge.npz')
    p=P('direction')/(c+'.context.npy')
    assert sha(p)==spec['maps'] and sha(edge)==spec['edge']
    x=np.load(p)
    with np.load(edge) as z:j=z['j'];risk=z['cos']
    d=P('truth')/c
    samples=json.loads((d/'index.json').read_text())[5:]
    y=np.array([s['bad'] for s in samples],bool)
    mask=np.zeros((64,1024),bool)
    for i in np.flatnonzero(y):
        p=d/f'{i}.png'
        assert sha(p)==samples[i]['mask_sha256']
        with Image.open(p) as im:r=np.asarray(im)>0
        h,w=np.nonzero(r)
        mask[i,cells(r.shape[0],32)[h]*32+cells(r.shape[1],32)[w]]=True
    both=mask&np.take_along_axis(mask,j,axis=1)
    rows=[]
    for t in range(5):
        base,free=x[t,:2]
        gap=base-free
        active=gap>1e-7
        def score(a):
            h=score448(a.reshape(64,32,32)).reshape(64,-1)
            return np.partition(h,-2007,axis=1)[:,-2007:].mean(1)
        s=score(free)
        inside=score(np.where(both,base,free))
        anyfg=score(np.where(mask,base,free))
        np.testing.assert_allclose(s[~y],anyfg[~y],atol=1e-6)
        assert (s<=inside+2e-6).all() and (inside<=anyfg+2e-6).all()
        disc=[]
        for i in np.flatnonzero(y):
            z=both[i,active[i]]
            if 0<z.sum()<len(z):disc.append(auc(z,risk[t,i,active[i]]))
        rows.append(dict(product=c,ref=t,affected_fg=int((mask&active).sum()),affected_both=int((both&active).sum()),
                         fg_savings=float(gap[mask].sum()),both_savings=float(gap[both].sum()),
                         evaluable=len(disc),cos_auc=np.mean(disc) if disc else None,free=auc(y,s),
                         oracle_both=auc(y,inside),oracle_anyfg=auc(y,anyfg),
                         mean_good_drop=float((score(base)-s)[~y].mean()),mean_bad_drop=float((score(base)-s)[y].mean())))
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:rows=sum(list(pool.map(inspect,cats)),[])
    write('posthoc_only.csv',rows)
    for key in ['free','oracle_both','oracle_anyfg']:
        print(key,np.mean([r[key] for r in rows]))
