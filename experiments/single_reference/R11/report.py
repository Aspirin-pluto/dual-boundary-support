"""Paired comparisons at fixed reference and fixed test order, aggregated by category."""
import os,sys,glob
from pathlib import Path as P
import numpy as np,pandas as pd
os.chdir(P(__file__).resolve().parent)
out=P('analysis')
out.mkdir(exist_ok=True)
def load(folder):
    if folder=='a40':
        m=pd.read_csv('a40/metrics.csv').rename(columns={'category':'product','default':'top','located':'localized','miss':'failed'})
        p=pd.read_csv('a40/images.csv.gz',float_precision='round_trip').rename(columns={'category':'product','default':'top'})
    else:
        m,p=[pd.concat([pd.read_csv(f,float_precision='round_trip') for f in sorted(glob.glob(folder+'/*.'+s+'.csv'))],ignore_index=True) for s in ['metrics','images']]
    assert m.ref.nunique()==5 and len(p)==len(m)*64
    assert len(m)==m.arm.nunique()*m['product'].nunique()*5
    return m,p

def compare(p,a,b):
    # All same-category image pairs, no independence assumed. No averaging of
    # scores across references. Each reference is one separate deployment.
    x=p[p.arm.isin([a,b])].pivot(index=['product','ref','i','bad'],columns='arm',values='top').reset_index()
    assert not x.isna().any().any()
    rows=[]
    for c,block in x.groupby('product'):
        aa=block[a].to_numpy().reshape(5,64)
        bb=block[b].to_numpy().reshape(5,64)
        y=block.bad.to_numpy().reshape(5,64).astype(bool)
        assert (y==y[0]).all()
        y=y[0]
        def margin(z):return z[:,y,None]-z[:,None,~y]
        def win(z):return (z>0)+.5*(z==0)
        u,v=margin(aa),margin(bb)
        delta=win(u)-win(v)
        old=(v<0).all(0);new=(u<0).all(0)
        rows.append(dict(product=c,candidate=a,baseline=b,pairs=old.size,
                         fixed_per100=100*delta.clip(0).mean(),lost_per100=100*(-delta).clip(0).mean(),
                         net=100*delta.mean(),persistent_before=int(old.sum()),persistent_after=int(new.sum()),
                         new_persistent=int((~old&new).sum()),resolved_persistent=int((old&~new).sum()),
                         flips_before=int(((v.min(0)<0)&(v.max(0)>0)).sum()),
                         flips_after=int(((u.min(0)<0)&(u.max(0)>0)).sum()),
                         ties_before=int((v==0).sum()),ties_after=int((u==0).sum())))
    return pd.DataFrame(rows)

def table(folder,comparisons=()):
    m,p=load(folder)
    g=m.groupby(['arm','product'])
    per=g[['top','pro','cov']].mean().assign(worst=g.top.min(),located=g.localized.sum(),miss=g.failed.sum())
    means=per.groupby(level=0)[['top','pro','worst','cov']].mean()
    means=means.join(per.groupby(level=0)[['located','miss']].sum()).sort_values('top',ascending=False)
    means.to_csv(out/(folder+'_summary.csv'))
    per.to_csv(out/(folder+'_by_class.csv'))
    effects=[];pairs=[]
    for a,b in comparisons:
        d=per.loc[a]-per.loc[b]
        pair=compare(p,a,b).set_index('product').loc[d.index]
        np.testing.assert_allclose(pair.net,d.top,atol=1.e-5)
        pairs.append(pair)
        for key in ['top','pro','worst']:
            x=d[key].to_numpy()
            boot=np.random.default_rng(20261221).choice(x,(20000,len(x)),replace=True).mean(1)
            loo=(x.sum()-x)/(len(x)-1)
            effects.append(dict(candidate=a,baseline=b,metric=key,delta=x.mean(),
                                wins=(x>1e-7).sum(),losses=(x< -1e-7).sum(),simultaneous=((d.top>0)&(d.pro>0)).sum(),
                                min_leave_one_out=loo.min(),max_leave_one_out=loo.max(),
                                descriptive_p025=np.quantile(boot,.025),descriptive_p975=np.quantile(boot,.975)))
    if comparisons:
        pd.DataFrame(effects).to_csv(out/(folder+'_effects.csv'),index=False)
        pd.concat(pairs).to_csv(out/(folder+'_pairs.csv'))
    if folder=='a40':
        scores=['top','raw','always','small','annulus','dual']
        m.groupby('arm')[scores].mean().join(m.groupby(['arm','product'])[scores].min().groupby(level=0).mean().add_prefix('worst_')).to_csv(out/'a40_readouts.csv')
        m.groupby(['arm','product'])[scores].mean().to_csv(out/'a40_readout_by_class.csv')
    return means
def main():
    if 'gpu' in sys.argv:
        a=table('a40',[(arm,'Guard') for arm in ['Base','Free','Witness','Release','SubspaceAD','CosineNN']]+
                [('Free','Base'),('Witness','EqualMass'),('Witness','Free'),('Witness','DonorOnly'),('Free','SubspaceAD')])
        print(a.round(3))
        if P('large/context.json').exists() and len(list(P('large').glob('*.metrics.csv')))==len(P('COHORT.txt').read_text().split()):
            d=table('large',[('Pool4v'+v,t+'v'+v) for t in ['NN4','Borrow','Separate4','Mass4'] for v in ['1','31']])
            print(d.round(3))
            m,p=load('a40');b,q=load('large')
            k=['product','ref','i']
            s=p[p.arm=='CosineNN'].set_index(k).sort_index()
            t=q[q.arm=='NNv31'].set_index(k).sort_index()
            assert s.index.equals(t.index)
            np.testing.assert_allclose(s.top,t.top,rtol=.00001,atol=1e-6)
            np.testing.assert_allclose(a.loc['CosineNN',['top','pro']],d.loc['NNv31',['top','pro']],atol=.005)
            print('PASS common nearest-neighbor predictions')
            joins=pd.concat([p[k+['bad','arm','top']],q[k+['bad','arm','top']]],ignore_index=True)
            pd.concat([compare(joins,x,y) for x in ('Pool4v31','Pool4v1') for y in ('Guard','Free','SubspaceAD')]).to_csv(out/'large_system_pairs.csv',index=False)
    else:
        for folder in ('cpu','context','rarity','support'):table(folder)
        table('layers',[('Shared','Mid'),('Shared','Average'),('Shared','SharedMass')])
        table('direction',[('CenterCos','Free'),('CenterCos','CenterMass')]+[('Free','Shuffle'+str(i)) for i in range(5)])
        for folder in ('pool','hold'):
            table(folder,[('Pool4',b) for b in ('NN4','Free','Separate4','Mass4')]+[('Free','NN')])
        print('PASS local paired comparisons')
if __name__=='__main__':main()
