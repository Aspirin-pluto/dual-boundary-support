"""Mask-only diagnostic after R17. Compare same-image background under matched donor counts."""
import sys,json,hashlib,csv
from pathlib import Path as P
import numpy as np
from PIL import Image
sys.path.insert(0,str(P(__file__).resolve().parents[2]/'frozen_detector/sources/base/bundle3/externalfit/code'))
from native_tools import component_cells,background
root=P(__file__).resolve().parent.parent
out=root/'R17/analysis'
src=root/'R16/maps'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def compare(c,g):
    stage='transfer' if g['parent']=='fresh' else 'history' if 'confirm' in g['parent'] else 'development'
    origin=root/('R14' if stage=='transfer' else 'R11/confirm' if stage=='history' else 'R11')
    f=src/(c+'.stats.npy')
    info=json.loads((src/('dev.json' if stage=='development' else 'check.json')).read_bytes())[c]
    assert sha(f)==info['counts']
    x=np.load(f)
    assert x.shape==(5,2,64,1024,3) and x[...,0].max()<=4
    truth=origin/'truth'/c
    rows=[]
    for i,r in enumerate(json.loads((truth/'index.json').read_bytes())[5:]):
        if not r['bad']:continue
        p=truth/f'{i}.png'
        assert sha(p)==r['mask_sha256']
        mask=np.asarray(Image.open(p))>0
        j,w,_=component_cells(mask,32,0)
        fg=np.bincount(j,weights=w,minlength=1024)
        bg=background([mask.shape],32,j,w).astype('d')
        assert fg.sum()==mask.sum() and np.isclose(bg.sum()+fg.sum(),mask.size)
        bg[fg>0]=0
        for t in range(5):
            for l in range(2):
                k,z,_=x[t,l,i].T
                counts=np.stack([np.bincount(k,weights=v,minlength=5) for v in [fg,bg,fg*z,bg*z]])
                a,b,ca,cb=counts
                ok=(a>0)&(b>0)
                elig=ok&(np.arange(5)>=2)
                def delta(test):
                    if not test.any():return float('nan')
                    return 100*np.average(ca[test]/a[test]-cb[test]/b[test],weights=a[test])
                rows.append(dict(stage=stage,product=c,i=i,ref=t,depth=l,
                    raw=100*(ca.sum()/a.sum()-cb.sum()/b.sum()),matched=delta(ok),two_or_more=delta(elig),
                    support=100*a[ok].sum()/a.sum(),eligible=100*a[elig].sum()/a.sum()))
    return rows
if __name__=='__main__':
    groups=json.loads((root/'R14/groups.json').read_bytes())
    rows=sum([compare(c,g) for c,g in groups.items()],[])
    with (out/'mask_only_pairs.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(rows),'diagnostic rows')
