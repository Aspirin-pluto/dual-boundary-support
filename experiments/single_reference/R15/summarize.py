"""Summaries for the two CPU studies. Use the main Python environment with pandas."""
from pathlib import Path as P
import numpy as np,pandas as pd,json,sys,hashlib
root=P(__file__).resolve().parent.parent
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def summarize(n):
    folder=root/n
    out=folder/'analysis'
    out.mkdir(exist_ok=True)
    groups=json.loads((root/'R14/groups.json').read_text())
    records=[];samples=[];costs=[];regions=[]
    for c,g in groups.items():
        stage='transfer' if g['parent']=='fresh' else 'history' if 'confirm' in g['parent'] else 'development'
        src=folder/(('pilot' if stage=='development' else 'replicate') if n=='R15' else 'maps')
        a=json.loads((src/('sealed.json' if n=='R15' else 'dev.json' if stage=='development' else 'check.json')).read_text())[c]
        assert sha(src/(c+'.npy'))==a['sha']
        costs.append(dict(product=c,stage=stage,seconds=a['secs' if n=='R15' else 'seconds']))
        metrics=pd.read_csv(src/(c+'.metrics.csv'))
        images=pd.read_csv(src/(c+'.images.csv'),float_precision='round_trip')
        assert len(metrics)==5*len(a['arms']) and len(images)==64*len(metrics)
        assert not images.duplicated(['arm','ref','i']).any()
        assert 'pixel' in metrics and np.isfinite(metrics.select_dtypes('number')).all().all()
        assert metrics.pixel.between(0,100).all() and metrics.pro.between(0,100).all()
        for (k,t),h in images.groupby(['arm','ref']):
            v=h.score.to_numpy()
            y=h.bad.astype(bool).to_numpy()
            delta=v[y,None]-v[None,~y]
            got=100*((delta>0)+.5*(delta==0)).mean()
            r=metrics.loc[(metrics.ref==t)&(metrics.arm==k)].iloc[0]
            np.testing.assert_allclose(r.auc,got,atol=1e-7)
            check='Free' if n=='R15' else 'Pool4'
            auc0=metrics.loc[(metrics.ref==t)&(metrics.arm==check),'auc'].iloc[0]
            np.testing.assert_allclose(r.corrected-r.introduced,got-auc0,atol=1.e-7)
        samples.append(images.assign(stage=stage))
        records.append(metrics.assign(stage=stage))
        if n in ('R16','R18'):
            assert sha(root/'R16/maps'/(c+'.stats.npy'))==a['counts']
            regions.append(pd.read_csv(src/(c+'.counts.csv')).assign(stage=stage))
    x=pd.concat(records)
    x.to_csv(out/'metrics.csv',index=False)
    pd.concat(samples).to_csv(out/'images.csv.gz',index=False)
    pd.DataFrame(costs).to_csv(out/'times.csv',index=False)
    if n in ('R16','R18'):
        prior=pd.read_csv(root/'R14/analysis/metrics.csv').query("arm=='SmallBoth'").set_index(['product','ref']).sort_index()
        local=x[x.arm=='Pool4'].set_index(['product','ref']).sort_index()
        assert prior.index.equals(local.index)
        cols=['auc','ap','fpr90']
        np.testing.assert_allclose(prior[cols],local[cols],atol=1.e-6)
        stats=pd.concat(regions)
        stats.to_csv(out/'counts.csv',index=False)
        stats.groupby(['stage','region','product'])[['self_pct','overlap_pct','changed_pct']].mean().groupby(level=[0,1]).mean().to_csv(out/'occupancy.csv')
    for stage,g in x.groupby('stage'):
        d=out/stage
        d.mkdir(exist_ok=True)
        by=g.groupby(['arm','product'])
        per=by.mean(numeric_only=True).drop(columns='ref').assign(worst=by.auc.min(),missed=by.missed.sum())
        per.to_csv(d/'classes.csv')
        avg=per.groupby(level=0).mean()
        avg.missed=per.missed.groupby(level=0).sum()
        avg.to_csv(d/'summary.csv')
        print(n,stage,avg[['auc','pro','pixel','worst','fpr90']].round(2).to_string())
        candidate='Saddle' if n=='R15' else 'Diverse'
        rows=[]
        for arm in avg.index:
            if arm==candidate:continue
            diff=per.loc[candidate]-per.loc[arm]
            for metric in ('auc','ap','pro','worst','pixel','fpr90','retained'):
                a=diff[metric].to_numpy()
                loo=(a.sum()-a)/(len(a)-1)
                boot=np.random.default_rng(133).choice(a,(10000,len(a))).mean(1)
                rows.append(dict(candidate=candidate,control=arm,metric=metric,delta=a.mean(),
                         win=(a>1.e-7).sum(),loss=(a< -1.e-7).sum(),joint=((diff.pro>1.e-7)&(diff.auc>1.e-7)).sum(),
                         min_loo=loo.min(),max_loo=loo.max(),p025=np.quantile(boot,.025),p975=np.quantile(boot,.975)))
        if n=='R18':
            for k in ('auc','ap','pro','worst','pixel','fpr90','retained'):
                diff=per.loc['Pair']-per.loc['PairMass']
                a=diff[k].to_numpy()
                loo=(a.sum()-a)/(len(a)-1)
                boot=np.random.default_rng(133).choice(a,(10000,len(a))).mean(1)
                rows.append(dict(candidate='Pair',control='PairMass',metric=k,delta=a.mean(),
                         win=(a>1.e-7).sum(),loss=(a< -1.e-7).sum(),joint=((diff.pro>1.e-7)&(diff.auc>1.e-7)).sum(),
                         min_loo=loo.min(),max_loo=loo.max(),p025=np.quantile(boot,.025),p975=np.quantile(boot,.975)))
        pd.DataFrame(rows).to_csv(d/'effects.csv',index=False)
if __name__=='__main__':
    for k in sys.argv[1:] or ['R15','R16']:summarize(k)
