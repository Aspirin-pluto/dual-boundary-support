"""Independent check of returned rows, sample pairs and reference-wise AUC/AP."""
from pack import sha,P,os
import json,io,hashlib,zipfile
import pandas as pd,numpy as np
dest=P('analysis');dest.mkdir(exist_ok=True)
def H(buf):return hashlib.sha256(buf).hexdigest()
def stats(y,v):
    delta=v[y,None]-v[None,~y]
    auc=100*np.mean((delta>0)+.5*(delta==0))
    higher=v[None,:]>=v[y,None]
    ap=100*(higher[:,y].sum(1)/higher.sum(1)).mean()
    fpr=100*(v[~y]>=np.sort(v[y])[-int(np.ceil(.9*y.sum()))]).mean()
    return auc,ap,fpr
def verify():
    p=P('result.zip')
    assert f'RETURN {p.stat().st_size} {sha(p)}' in P('transfer.log').read_text(encoding='utf8')
    manifest=P('r17.sha256')
    for ln in manifest.read_text().splitlines():
        h,f=ln.split('  ');assert sha(P(f))==h
    groups=json.loads(P('groups.json').read_bytes())
    a=[];b=[];d=[];devices=[]
    with zipfile.ZipFile(p) as z:
        assert z.testzip() is None and z.read('r17.sha256')==manifest.read_bytes()
        assert len(set(z.namelist()))==len(z.namelist())
        for c,info in groups.items():
            stage='transfer' if info['parent'].startswith('kdd_r14_') else 'history' if 'confirm' in info['parent'] else 'development'
            root=P('../R14' if stage=='transfer' else '../R11/confirm' if stage=='history' else '../R11')
            if stage!='transfer':assert sha(root/'manifest.sha256')==info['manifest']
            assert sha(root/'inputs'/c/'selected.sha256')==info['inputs']
            def read(n):return z.read('out/'+c+'/'+n)
            meta=json.loads(read('done.json'))
            assert meta['manifest']==sha(manifest) and 'A40' in meta['device']
            for f,h in meta['files'].items():assert H(read(f))==h
            def df(f):return pd.read_csv(io.BytesIO(read(f+'.csv')),float_precision='round_trip')
            metrics,images,edges=map(df,['metrics','images','edges'])
            keys=['ref','arm']
            assert len(images)==len(metrics)*64 and len(metrics)==meta['rows']==5*metrics.arm.nunique()
            assert not images.duplicated(keys+['i']).any() and not metrics.duplicated(keys).any()
            assert set(metrics['product'])==set(images['product'])=={c}
            assert metrics.pixel.between(0,100).all() and metrics.pro.between(0,100).all()
            extra=['bg_at_cut','fg_add','bg_add']
            incomparable=metrics.arm.isin(['SubspaceAD','AnomalyDINO'])
            assert metrics.loc[incomparable,extra].isna().all().all()
            assert np.isfinite(metrics.loc[~incomparable,extra]).all().all()
            assert np.isfinite(metrics.drop(columns=extra).select_dtypes('number')).all().all()
            assert metrics.loc[metrics.arm=='Free','bg_at_cut'].between(.96,1.00001).all()
            metrics.loc[incomparable,'retained']=np.nan
            sealed=json.loads(read('sealed.json'))
            assert set(sealed)=={f'{t}_{k}' for t,k in metrics[keys].values}
            gt=json.loads((root/'truth'/c/'index.json').read_bytes())[5:]
            y=np.array([row['bad'] for row in gt],bool)
            assert len(edges)==int(y.sum())*5
            m=metrics.set_index(keys)
            for k,g in images.groupby(keys):
                g=g.sort_values('i')
                assert np.array_equal(g.i,np.arange(64)) and np.array_equal(g.bad,y)
                for field,prefix in [('fixed',''),('recomputed','re_')]:
                    v=g[field].to_numpy()
                    vals=stats(y,v)
                    np.testing.assert_allclose(vals,[m.loc[k,prefix+j] for j in ['auc','ap','fpr90']],atol=1e-7)
            # Match old AUROCs and exact score ordering for each frozen method.
            if stage!='transfer':
                original=pd.read_csv(root/'a40/metrics.csv').query('category==@c').set_index(['ref','arm'])
                frozen=pd.read_csv(root/'fusion/frozen.csv',float_precision='round_trip').query('product==@c').sort_values(['ref','i'])
                for k in ('Base','Free','Guard','SubspaceAD','AnomalyDINO','SmallBoth'):
                    prior=dict(AnomalyDINO='CosineNN',SmallBoth='Free').get(k,k)
                    np.testing.assert_allclose(m.xs(k,level=1).pro.sort_index(),original.xs(prior,level=1).pro.sort_index(),atol=.001)
                    if k not in ['SmallBoth','AnomalyDINO']:
                        np.testing.assert_allclose(m.xs(k,level=1).auc.sort_index(),original.xs(k,level=1).default.sort_index(),atol=.00001)
                for k in ['SmallBoth','Free','Guard']:
                    s=images[images.arm==k].sort_values(['ref','i']).fixed.to_numpy()
                    np.testing.assert_allclose(s,frozen[k].to_numpy(),rtol=3e-6,atol=1e-6)
            orig=images[images.arm=='SmallBoth'].sort_values(['ref','i']).fixed.to_numpy()
            for k in set(images.arm)-{'Base','Free','Guard','SubspaceAD','AnomalyDINO'}:
                assert np.array_equal(orig,images[images.arm==k].sort_values(['ref','i']).fixed.to_numpy())
            a.append(metrics.assign(stage=stage));b.append(images.assign(stage=stage));d.append(edges.assign(stage=stage))
            devices.append(dict(product=c,stage=stage,**{k:v for k,v in meta.items() if k!='files'}))
            print('PASS',c,len(metrics),len(images),flush=True)
    for n,data in [('metrics',pd.concat(a)),('images',pd.concat(b)),('edges',pd.concat(d)),('devices',pd.DataFrame(devices))]:
        data.to_csv(dest/(n+('.csv.gz' if n=='images' else '.csv')),index=False)
    (dest/'result.sha256').write_text(sha(p)+'  result.zip\n')
    cols=['auc','ap','re_auc','re_ap','pro','pixel','re_fpr90','coverage']
    idx=['product','ref','arm']
    new=pd.concat(a).set_index(idx)[cols]
    prior=pd.read_csv('../R14/analysis/metrics.csv').set_index(idx)[cols]
    overlap=prior.index.intersection(new.index)
    overlap=overlap[overlap.get_level_values('arm').isin(['Base','Free','SmallBoth','Guard','SubspaceAD','AnomalyDINO','Mean','RawGap'])]
    assert len(overlap)==17*5*8
    drift=(prior.loc[overlap]-new.loc[overlap]).abs()
    drift.to_csv(dest/'repeat.csv')
    print('Replayed',len(overlap),'prior rows. Max absolute deviations',drift.max().to_dict())
    np.testing.assert_allclose(new.loc[overlap],prior.loc[overlap],atol=.001,rtol=0)
    cpu=pd.read_csv('../R13/analysis/native_check.csv').set_index(['product','ref']).sort_index()
    pred=new.xs('AnomalyDINO',level='arm').loc[cpu.index,cpu.columns]
    np.testing.assert_allclose(cpu,pred,atol=.001,rtol=0)
if __name__=='__main__':verify()
