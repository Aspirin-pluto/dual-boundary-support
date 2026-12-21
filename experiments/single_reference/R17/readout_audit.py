"""Post-hoc algebraic readout analysis. This never changes the sealed predictions."""
from pathlib import Path as P
import numpy as np,pandas as pd
base=P(__file__).resolve().parent/'analysis'
def wins(diff):
    return (diff>0)+.5*(diff==0)
def pair_boot(x,y,rng):
    # Draw each physical query index only once per replicate, shared by methods
    # and by all five reference settings. Positive and negative strata are fixed.
    a=x[:,y,None]-x[:,None,~y]
    raw=wins(a)
    def weights(n):
        return rng.multinomial(n,np.full(n,1/n),size=3000)/n
    wa,wb=weights(y.sum()),weights((~y).sum())
    return np.einsum('ri,ij,rj->r',wa,raw.mean(0),wb)*100
def audit():
    p=pd.read_csv(base/'images.csv.gz',float_precision='round_trip')
    rows=[];cis=[]
    for stage,z in p.groupby('stage'):
        diffs={}
        for c,g in z.groupby('product'):
            m=g.pivot(index=['ref','i','bad'],columns='arm',values='recomputed').sort_index()
            y=m.index.get_level_values('bad').values.reshape(5,64)[0].astype(bool)
            def scores(name):
                return m[name].values.reshape(5,64)
            f=scores('Free')
            s=scores('SmallBoth')
            assert min(f.min(),s.min())>0
            sub=s**2/f
            def auc(x):
                return 100*wins(x[:,y,None]-x[:,None,~y]).mean((1,2))
            af=auc(f)
            for arm in ['SmallBoth','Dedup','Mass','One','Add','MeanDiverse']:
                x=scores(arm)
                dense=x*x/sub
                if arm=='SmallBoth':np.testing.assert_allclose(f,dense,atol=.00001)
                ad=auc(dense)
                ax=auc(x)
                for i in range(5):
                    rows.append(dict(stage=stage,product=c,arm=arm,ref=i,Free=af[i],small_only=auc(sub)[i],
                              map_only=ad[i],full=ax[i],map_change=ad[i]-af[i],fusion_change=ax[i]-ad[i]))
            seed=20261222+sum(c.encode())
            for a,b in [('Dedup','Free'),('Dedup','SmallBoth'),('Dedup','Mass'),('SmallBoth','Free'),('Dedup','Guard'),('Dedup','Shuffle')]:
                delta=pair_boot(scores(a),y,np.random.default_rng(seed))-pair_boot(scores(b),y,np.random.default_rng(seed))
                diffs.setdefault((a,b),[]).append(delta)
        for (a,b),d in diffs.items():
            x=np.mean(d,axis=0)
            cis.append(dict(stage=stage,arm=a,baseline=b,estimate_boot=x.mean(),p025=np.quantile(x,.025),p975=np.quantile(x,.975)))
    df=pd.DataFrame(rows)
    df.to_csv(base/'head_diagnostic.csv',index=False)
    print(df.groupby(['stage','arm'])[['Free','small_only','map_only','full','map_change','fusion_change']].mean().round(3))
    ci=pd.DataFrame(cis)
    ci.to_csv(base/'query_boot.csv',index=False)
    print(ci.round(3))
if __name__=='__main__':audit()
