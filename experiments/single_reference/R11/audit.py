"""Audit input identity, single-reference pairing and the fixed readout formula."""
from pathlib import Path as P
import os,hashlib,json,zipfile,numpy as np,pandas as pd
os.chdir(P(__file__).resolve().parent)
keys=['product','ref','i']
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def scores(root,arm,which):
    df=pd.concat([pd.read_csv(p,float_precision='round_trip') for p in sorted((root/which).glob('*.images.csv'))])
    return df[df.arm==arm].set_index(keys).sort_index()
def verify(root):
    cats=(root/'COHORT.txt').read_text().split()
    hw=json.loads((root/'a40/devices.json').read_text())
    spec=json.loads((root/'layers/context.json').read_text())
    assert set(cats)==set(hw)==set(spec)
    for c in cats:
        files=[s.split()[0] for s in (root/'inputs'/c/'selected.sha256').read_text().splitlines()]
        assert files==hw[c]['inputs']['references']+hw[c]['inputs']['queries']
        assert hw[c]['hardware']['extractor']==digest(P(__file__).resolve().parents[2]/'frozen_detector/gpu_large.py')
        assert [digest(root/b/(c+'.npy')) for b in ('cpu','late')]==spec[c]['input']
        assert spec[c]['maps']==digest(root/'layers'/(c+'.context.npy'))
    a=pd.read_csv(root/'a40/images.csv.gz',float_precision='round_trip').rename(columns={'category':'product'})
    f=a[a.arm=='Free'].set_index(keys).sort_index()
    s=scores(root,'Average','layers');z=scores(root,'SmallBoth','fusion')
    assert z.index.equals(f.index) and z.index.equals(s.index) and not z.index.has_duplicates
    assert len(z)==len(cats)*320
    for u in (s,z):np.testing.assert_array_equal(f.bad,u.bad)
    np.testing.assert_array_equal(f.coverage,z.coverage)
    assert (f.default>0).all() and (s.top>0).all()
    np.testing.assert_allclose(z.top*z.top,f.default*s.top,rtol=1e-12)
    m=pd.read_csv(root/'a40/metrics.csv').query('arm=="Free"').set_index(['category','ref']).sort_index()
    h=pd.concat([pd.read_csv(p) for p in (root/'fusion').glob('*.metrics.csv')])
    w=h[h.arm=='SmallBoth'].set_index(['product','ref']).sort_index()
    assert list(m.index)==list(w.index)
    np.testing.assert_allclose(w.pro,m.pro,atol=1e-10)
    pairs=pd.read_csv(root/'analysis/fusion_pairs.csv').query("candidate=='SmallBoth' and baseline=='Free'")
    assert len(pairs)==len(cats)
    path=root/'analysis/fusion_summary.csv'
    stats=pd.read_csv(path).set_index('arm')
    np.testing.assert_allclose(pairs.net.mean(),stats.loc['SmallBoth','top']-stats.loc['Free','top'],atol=1e-8)
    record=dict(arm='SmallBoth',classes=cats,reference_image_pairs=len(z),unique_queries=len(cats)*64,
                image_pairs=int(pairs.pairs.sum()),hardware=hw[cats[0]]['hardware'],
                torch=hw[cats[0]]['inputs']['torch'],result_sha256=digest(root/'result.zip'),
                summary_sha256=digest(path),layers_sha256=digest(root/'layers/context.json'),
                plan_sha256=digest(root/'PLAN.md'),fixed_score_sha256=digest(root/'fusion/frozen.csv'))
    (root/'analysis/audit.json').write_text(json.dumps(record,indent=2))
    print('PASS',root,len(cats),len(z),record['torch'],record['hardware']['name'])
if __name__=='__main__':
    verify(P('.'))
    if P('confirm/fusion/frozen.csv').exists():verify(P('confirm'))
