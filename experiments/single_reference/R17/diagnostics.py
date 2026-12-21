"""Post-hoc diagnostics, conditional on donor counts and on the observed products."""
import numpy as np,pandas as pd
from pathlib import Path as P
d=P(__file__).resolve().parent/'analysis'
r=pd.read_csv(d/'mask_only_pairs.csv')
byimage=r.groupby(['stage','product','i'])[['raw','matched','two_or_more','support','eligible']].mean()
byclass=byimage.groupby(level=[0,1]).mean()
byclass.to_csv(d/'mask_only_classes.csv')
byclass.groupby(level=0).mean().to_csv(d/'mask_only_stages.csv')
rows=[]
members=pd.read_csv(d/'metrics.csv')
assert len(members)==17*5*15
for stage,g in members.groupby('stage'):
    for ref in ['SmallBoth','Mass','Shuffle','Free','Guard']:
        p=g.pivot(index=['product','ref'],columns='arm',values=['re_auc','pro','pixel','re_fpr90','retained'])
        x=p.xs('Dedup',axis=1,level=1)-p.xs(ref,axis=1,level=1)
        for k in x.columns:
            a=x[k].unstack()
            rows.append(dict(stage=stage,comparison=ref,measure=k,mean=a.mean(axis=1).mean(),
                     all_five_positive=int((a.min(axis=1)>1.e-7).sum()),all_five_negative=int((a.max(axis=1)<-1.e-7).sum()),
                     mixed=int(((a.min(axis=1)<-1.e-7)&(a.max(axis=1)>1.e-7)).sum()),products=len(a)))
pd.DataFrame(rows).to_csv(d/'reference_variability.csv',index=False)
image=pd.read_csv(d/'images.csv.gz',float_precision='round_trip')
rows=[]
for (stage,c,t),z in image.groupby(['stage','product','ref']):
    v=z.pivot(index=['i','bad'],columns='arm',values='recomputed')
    y=v.index.get_level_values('bad').to_numpy().astype(bool)
    base=v.Free.to_numpy()
    aux=v.SmallBoth.to_numpy()**2/base
    for name in ['Free','Dedup','Mass','One','Add']:
        s=base if name=='Free' else v[name].to_numpy()**2/aux
        diff=s[y,None]-s[None,~y]
        auc=100*((diff>0)+.5*(diff==0)).mean()
        h=s[None,:]>=s[y,None]
        ap=100*(h[:,y].sum(1)/h.sum(1)).mean()
        cut=np.sort(s[y])[-int(np.ceil(.9*y.sum()))]
        rows.append(dict(stage=stage,product=c,ref=t,arm=name,auc=auc,ap=ap,fpr90=100*(s[~y]>=cut).mean()))
m=pd.DataFrame(rows)
m.to_csv(d/'map_only_posthoc.csv',index=False)
g=m.groupby(['stage','arm','product'])
res=g[['auc','ap','fpr90']].mean().assign(worst=g.auc.min()).groupby(level=[0,1]).mean()
res.to_csv(d/'map_only_stages.csv')
print(res.loc[(slice(None),['Free','Dedup']),:].round(3))
