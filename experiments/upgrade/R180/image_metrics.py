"""Secondary evaluation of every frozen image score. Never produces a decision or tunes a cutoff."""
from prepare import R,sha,put
from accept import load,dump,hashed
import sys,csv,math
from statistics import mean
from collections import Counter
from fractions import Fraction as F
from itertools import groupby

def metrics(a,y):
    n=len(y);p=sum(y);m=n-p;k=(n+9)//10
    assert all(math.isfinite(x) for x in a) and n==len(a)
    tp=fp=0;hit=ap=auc=F(0)
    for _,g in groupby(sorted(zip(a,y),reverse=True),lambda q:q[0]):
        b=[r for _,r in g];u=sum(b);v=len(b)-u
        hit+=u*F(max(0,min(k-tp-fp,len(b))),len(b))
        auc+=u*(m-fp-F(v,2))
        tp+=u;fp+=v
        ap+=u*F(tp,tp+fp)
    assert tp==p and fp==m and hit<=min(p,k)
    assert auc==sum(F(2*(x>z)+(x==z),2) for x,o in zip(a,y) if o for z,b in zip(a,y) if not b)
    return dict(auc=float(100*auc/(p*m)) if p*m else None,AP=float(100*ap/p) if p else None,hits=float(hit),recall=float(100*hit/p) if p else None,precision=float(100*hit/k))
def run(panel):
    assert __debug__ and panel in ('impeller','m2')
    base=R/('scored' if panel=='impeller' else 'm2_scored')
    rev=load(base/'reveal.json')
    assert rev['labels']==hashed(base/'labels.csv') and rev['source']==hashed(base/'scores_lock.json')
    labels=list(csv.DictReader((base/'labels.csv').open()))
    by=[];summary=[]
    for key,meta in load(base/'scores_lock.json')['source'].items():
        file=base/(key+'_all.csv')
        assert meta['scores']==hashed(file)
        rows=list(csv.DictReader(file.open()))
        yy={int(r['image']):int(r['y']) for r in labels if r['product']==key}
        n=len(yy);y=[yy[i] for i in range(n)]
        for name in list(rows[0])[3:]:
            out=[]
            for t in range(5):
                sample=[r for r in rows if int(r['ref'])==t]
                assert [int(x['image']) for x in sample]==list(range(n))
                d=metrics([float(r[name]) for r in sample],y)
                out.append(d)
                by.append(dict(product=key,arm=name,ref=t,n=n,bad=sum(y),k=(n+9)//10,**d))
            avg={k:mean(r[k] for r in out) if out[0][k]!=None else None for k in d}
            summary.append(dict(product=key,arm=name,n=n,bad=sum(y),k=(n+9)//10,**avg,worst_auc=min(r['auc'] for r in out) if avg['auc']!=None else None,total_hits=sum(r['hits'] for r in out)))
    for name,rows in [('scores_by_ref',by),('scores_summary',summary)]:
        put(base/(name+'.csv'),dump(rows))
    for row in summary:
        if row['arm'] in {'GiantPCA','GiantNN','Base','Free','BB','Near'}:print(row)
if __name__=='__main__':run(sys.argv[1])
