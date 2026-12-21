"""Exploratory readouts. Preserve Free localization, never rescale using other test images."""
from report import P,pd,np,load,table
import hashlib,json,os,sys
if '--confirm' in sys.argv:os.chdir('confirm')
key=['product','ref','i']
def score_matrix(folder):
    _,p=load(folder)
    return p.pivot(index=key,columns='arm',values='top').sort_index()
def freeze():
    a,c=map(score_matrix,['a40','layers'])
    assert a.index.equals(c.index)
    scores=dict(Free=a.Free,Guard=a.Guard,
                PCA=a.SubspaceAD,Small=c.Mid,SmallBoth=c.Average,
                SmallRef=c.SeparateNN4,SmallLate=c.Late,EarlyRef=c.MidAnchor,
                LateRef=c.LateAnchor,GuardBoth=c.Average)
    if '--confirm' not in sys.argv:
        b=score_matrix('large')
        assert a.index.equals(b.index)
        scores.update(PoolSingle=b.Pool4v1,PoolAug=b.Pool4v31,
                      OnlyRef=b.NN4v1,Nearest=b.NNv1,
                      Direct=b.Borrowv1,Separate=b.Separate4v1,GuardPool=b.Pool4v1)
    for k in scores:
        if k in ('Free','Guard'):continue
        primary=a.Guard if k.startswith('Guard') else a.Free
        scores[k]=np.sqrt(np.maximum(primary,0)*np.maximum(scores[k],0))
    dst=P('fusion');dst.mkdir(exist_ok=True)
    p=dst/'frozen.csv'
    pd.DataFrame(scores).to_csv(p)
    (dst/'seal.json').write_text(json.dumps(dict(digest=hashlib.sha256(p.read_bytes()).hexdigest(),
        formula='geometric mean; heatmap inherited from primary; Guard variants use Guard, others use Free')))
def evaluate():
    dst=P('fusion')
    p=dst/'frozen.csv'
    assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads((dst/'seal.json').read_text())['digest']
    x=pd.read_csv(p,float_precision='round_trip').set_index(key)
    m,d=load('a40')
    meta=m.set_index(['product','ref','arm'])
    for product,g in x.groupby(level=0):
        rows=[];images=[]
        for ref,u in g.groupby(level=1):
            for arm in x:
                base='Guard' if arm.startswith('Guard') else 'Free'
                r=meta.loc[(product,ref,base)]
                z=d[(d['product']==product)&(d.ref==ref)&(d.arm==base)].sort_values('i').copy()
                assert np.array_equal(z.i,u.index.get_level_values('i'))
                s=u[arm].to_numpy()
                y=z.bad.to_numpy().astype(bool)
                diff=s[y,None]-s[None,~y]
                poor=s<=np.median(s[~y])
                z=z[key+['bad','coverage']].assign(top=s,arm=arm,poor=poor.astype(int))
                images.append(z)
                rows.append(dict(product=product,ref=ref,arm=arm,pro=r.pro,cov=r['cov'],localized=int(r.localized),
                      failed=int((poor&(z.coverage.to_numpy()>=.5)).sum()),top=100*((diff>0)+.5*(diff==0)).mean()))
        pd.DataFrame(rows).to_csv(dst/(product+'.metrics.csv'),index=False)
        pd.concat(images).to_csv(dst/(product+'.images.csv'),index=False)
    comp=[('SmallBoth',k) for k in ('Free','Guard','SmallRef','Small','SmallLate','GuardBoth','EarlyRef','LateRef')]
    if '--confirm' not in sys.argv:
        comp+=[('PoolSingle',k) for k in ('Guard','Free','OnlyRef','Direct','Separate','PoolAug','GuardPool')]
        comp+=[(k,'Free') for k in ('Small','OnlyRef','PCA','Nearest','Direct','Separate')]
    return table('fusion',comp)
if __name__=='__main__':
    freeze()
    print(evaluate().round(3))
