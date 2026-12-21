"""All aggregations are reference-wise then product-macro. No pooling across products."""
from check import dest,pd,np,P
def respond(stage,m,p,edges):
    folder=dest/stage;folder.mkdir(exist_ok=True)
    group=m.groupby(['arm','product'])
    cols=['auc','ap','pro','pixel','normal_peak','retained','fgmean','coverage','fpr90','re_auc','re_ap','re_fpr90']
    per=group[cols].mean().assign(worst=group.auc.min(),re_worst=group.re_auc.min(),missed=group.missed.sum(),re_missed=group.re_missed.sum())
    per.to_csv(folder/'classes.csv')
    macro=per.groupby(level=0).mean()
    macro[['missed','re_missed']]=per.groupby(level=0)[['missed','re_missed']].sum()
    macro=macro.sort_values('pro',ascending=False)
    macro.to_csv(folder/'summary.csv')
    print(stage,macro[['auc','pro','pixel','retained','re_auc','re_worst']].round(3).to_string())
    e=edges.groupby('product')[['total','within_component','different_component','components','touched']].sum()
    e['within_pct']=100*e.within_component/e.total.replace(0,np.nan)
    e['cross_pct']=100*e.different_component/e.total.replace(0,np.nan)
    e.to_csv(folder/'attribution.csv')
    effects=[]
    baseline='SmallBoth'
    tests=[(a,baseline) for a in macro.index if a!=baseline]
    tests.extend([('Restore','Mass'),('Restore','Shuffle'),('Restore','Geo'),('BothEnds','FakeDonor'),('BothEnds','EdgeMass'),
                  ('Geo','Mean'),('Geo','GeoRef'),('Geo','GeoShuffle'),('Geo','Down'),('Geo','Up'),('Detail','Geo')])
    for a,b in tests:
        diff=per.loc[a]-per.loc[b]
        for k in ['pro','pixel','re_auc','re_ap','re_worst','re_fpr90','retained']:
            x=diff[k].to_numpy()
            loo=(x.sum()-x)/(len(x)-1)
            boot=np.random.default_rng(133).choice(x,(10000,len(x)),replace=True).mean(1)
            effects.append(dict(arm=a,baseline=b,metric=k,delta=x.mean(),win=(x>1e-7).sum(),loss=(x< -1e-7).sum(),
                  joint=((diff.pro>1e-7)&(diff.re_auc>1e-7)).sum(),min_loo=loo.min(),max_loo=loo.max(),
                  p025=np.quantile(boot,.025),p975=np.quantile(boot,.975)))
    pd.DataFrame(effects).to_csv(folder/'effects.csv',index=False)
    pair=[]
    for c,g in p.groupby('product'):
        mat=g.pivot(index=['ref','i','bad'],columns='arm',values='recomputed').sort_index()
        y=mat.index.get_level_values('bad').to_numpy().reshape(5,64)[0].astype(bool)
        def ranks(a):
            x=mat[a].to_numpy().reshape(5,64)
            return x[:,y,None]-x[:,None,~y]
        def win(v):return (v>0)+.5*(v==0)
        old=ranks(baseline)
        for a in macro.index:
            cur=ranks(a);d=win(cur)-win(old)
            np.testing.assert_allclose(100*d.mean(),per.loc[(a,c),'re_auc']-per.loc[(baseline,c),'re_auc'],atol=1.e-6)
            pair.append(dict(product=c,arm=a,corrected=100*d.clip(0).mean(),introduced=100*(-d).clip(0).mean(),
                persistently_wrong=(cur<0).all(0).sum(),flips=((cur.min(0)<0)&(cur.max(0)>0)).sum(),pairs=cur[0].size))
    pd.DataFrame(pair).to_csv(folder/'ranks.csv',index=False)
    joins=pd.DataFrame({k:per.loc[k].pro for k in ['Base','Free','Restore','Mass','Geo','Down','Up','Detail']})
    joins=joins.join(e[['within_pct','cross_pct']])
    joins.to_csv(folder/'mechanism.csv')
def main():
    pilot=pd.concat(pd.read_csv(f) for f in sorted(P('pilot').glob('*.csv')))
    pilot.groupby('arm')[['auc','ap','pro','normal','fg']].mean().assign(worst=pilot.groupby(['arm','product']).auc.min().groupby(level=0).mean()).to_csv(dest/'pilot.csv')
    m,p,e=[pd.read_csv(dest/f,float_precision='round_trip') for f in ['metrics.csv','images.csv.gz','edges.csv']]
    for stage in ('development','history'):
        respond(stage,m[m.stage==stage],p[p.stage==stage],e[e.stage==stage])
if __name__=='__main__':main()
