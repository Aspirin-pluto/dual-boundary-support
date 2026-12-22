"""Post-hoc audit restricted to the R38 high-risk and random donor samples."""
from predict import *
import pandas as pd
from PIL import Image
out=home/'analysis'
old=home.parent/'R38'
def cells(length):
    return ((2*np.arange(length,dtype='i8')+1)*32)//(2*length)
def labels(c):
    base=sources[c]/'truth'/c
    a=json.loads((base/'index.json').read_bytes())[5:]
    bad=np.array([v['bad'] for v in a],bool)
    fg=np.zeros((64,1024),bool)
    for i in np.flatnonzero(bad):
        p=base/f'{i}.png'
        assert sha(p)==a[i]['mask_sha256']
        m=np.asarray(Image.open(p))>0
        y,x=np.where(m)
        fg[i,32*cells(m.shape[0])[y]+cells(m.shape[1])[x]]=True
    assert np.array_equal(fg.any(1),bad)
    return np.where(bad[:,None],np.where(fg,'defect','background'),'normal')
def test(c):
    event=old/'events'/(c+'.npz')
    prior=old/'single'/c/'donors.csv.gz'
    assert sha(event)==json.loads((old/'maps'/(c+'.json')).read_bytes())['events']
    m=json.loads((dest/(c+'.json')).read_bytes())
    assert m['arms']==names and m['spec'][0]==sha(home/'predict.py')
    x,y,sc,files=load(c)
    assert m['spec'][-2:]==files
    with np.load(event) as bank:
        t,i,r,u,l,bit=bank['keys'].astype('i').T
        assert (bank['delta']>0).all()
    flags=np.zeros((len(t),4),bool)
    close=np.zeros(len(t),bool)
    for code,(layer,X,Y) in enumerate((('late_to_mid',y,x),('mid_to_late',x,y))):
        for j in range(5):
            ii=np.flatnonzero((t==j)&(l==code))
            if not len(ii):continue
            w,b,_=fit(X[j],Y[j])
            m0=m[layer][j];q=np.asarray(m0['limits'],'f')
            tab=(m0['lower'],m0['upper'],np.asarray(m0['cuts'],'f'),q)
            # Batched differences cancel the intercept. Count numerical boundary cases separately.
            for k in range(0,len(ii),2048):
                a=ii[k:k+2048]
                images=i[a]+5
                px=X[images,r[a]]-X[images,u[a]]
                py=Y[images,r[a]];qy=Y[images,u[a]]
                d=np.maximum(0,1-np.einsum('ij,ij->i',py,qy))
                diff=py-qy
                pred=px@w
                obs=np.column_stack((d,.5*sq(diff-pred[:,:384]),.5*sq(px),.5*sq(diff-pred[:,384:])))
                _,flags[a]=exceed(obs,tab)
                loc=np.searchsorted(tab[2],d,side='right')
                gap=np.min(abs(obs[:,[1,1,2,3]]-q[loc]),axis=1)
                bins=np.sort(np.r_[tab[0],tab[2],tab[1]])
                close[a]=np.minimum(gap,np.min(abs(d[:,None]-bins[None,:]),axis=1))<1e-6
    sites=labels(c)
    data=pd.DataFrame(dict(ref=t,i=i,donor=u,receiver=r,donor_site=sites[i,u],receiver_site=sites[i,r],near_cut=close,
                           **{name:flags[:,j].astype('i') for j,name in enumerate(arms_edge)}))
    donors=pd.read_csv(prior)
    donors['outcome']=np.where(donors.signed_wins>0,'gain',np.where(donors.signed_wins<0,'loss','unchanged'))
    assert np.array_equal(donors.flips.to_numpy()>0,donors.signed_wins.to_numpy()!=0)
    rows=[];edges=[]
    for arm,mask in [('Gate',1),('Count',2)]:
        selected=data.loc[(bit&mask)>0]
        key=['ref','i','donor']
        prev=donors[donors.arm.eq(arm)]
        z=selected.merge(prev[key+['outcome','site']],on=key,how='left',validate='many_to_one')
        assert z.site.eq(z.donor_site).all()
        n=z.groupby(key).receiver.nunique()
        assert n.equals(prev.set_index(key).receivers.sort_index()) or np.array_equal(n.to_numpy(),prev.set_index(key).receivers.sort_index().to_numpy())
        meta=['outcome','donor_site','receiver_site']
        sums=z.groupby(meta)[arms_edge+['near_cut']].sum()
        sums['edges']=z.groupby(meta).size()
        edges.append(sums.reset_index().assign(product=c,sample=arm))
        share=z.groupby(key+['outcome','donor_site'])[arms_edge].mean().reset_index()
        assert len(share)==len(prev)
        for outcome,g in share.groupby('outcome'):
            for name in arms_edge:
                rows.append(dict(product=c,sample=arm,outcome=outcome,rule=name,donors=len(g),
                             any_drop=int((g[name]>0).sum()),all_drop=int((g[name]==1).sum()),total_share=g[name].sum()))
    return pd.DataFrame(rows),pd.concat(edges),dict(events=sha(event),donors=sha(prior),r52=sha(dest/(c+'.json')))
def run():
    receipt=json.loads((out/'verified.json').read_bytes())
    checks={};stats=[];all_edges=[]
    for c in sources:
        d,e,check=test(c)
        assert check['r52']==receipt['seals'][c]['prediction']
        checks[c]=check
        stats.append(d);all_edges.append(e)
        print('DONORS',c,flush=True)
    all_stats=pd.concat(stats)
    e=pd.concat(all_edges)
    all_stats.to_csv(out/'donor_products.csv',index=False)
    e.to_csv(out/'donor_edge_products.csv',index=False)
    g=all_stats.drop(columns='product').groupby(['sample','outcome','rule']).sum().reset_index()
    g['any_pct']=100*g.any_drop/g.donors;g['all_pct']=100*g.all_drop/g.donors;g['share_pct']=100*g.total_share/g.donors
    g.to_csv(out/'donor_summary.csv',index=False)
    z=e.drop(columns=['product','outcome']).groupby(['sample','donor_site','receiver_site']).sum().reset_index()
    for name in arms_edge:z[name+'_pct']=100*z[name]/z.edges
    z.to_csv(out/'donor_edges.csv',index=False)
    print(g[g.rule.isin(['Conditional','Other'])].round(4).to_string(index=False))
    paths=[P(__file__),home/'DONOR_AUDIT.md',out/'verified.json',*out.glob('donor*.csv')]
    (out/'donor_receipt.json').write_text(json.dumps(dict(products=checks,files={str(f.relative_to(home)):sha(f) for f in paths}),indent=1))
    print('PASS R38 event and R52 donor join')
if __name__=='__main__':
    assert __debug__
    run()
