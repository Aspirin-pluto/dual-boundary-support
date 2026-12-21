from pathlib import Path
import sys, csv, json, hashlib
from fractions import Fraction as Q
H=Path(__file__).resolve().parent
D=H.parent
sys.path.insert(0,str(D/'rescue'))
from run_rescue import PathModel, cases, audit, full, truth, parts, table, action_values

def decide_outside(m,ask):
    hist=[]
    def read(i):
        assert i not in {v[0] for v in hist} and len(hist)<24
        b=int(ask(i));hist.append([i,b]);return b
    a=audit(m,"select",read)
    k=a['cost']
    assert k==len(hist)
    def ret(f):
        return dict(start=k,initial=a['terminal'],cost=len(hist),t=f['t'],mask=f['mask'],trace=hist,terminal=f['terminal'])
    if a['terminal']=='GO' or k==24: return ret(a)
    initial=m.order.copy()
    cache=dict(hist)
    m.order=initial[:k]+initial[24:]+initial[k:24]
    try:
        # The prefix has already been paid for. A new negative can be provable even earlier.
        b=audit(m,"select",lambda i:cache[i] if i in cache else read(i))
        assert len(hist)==max(k,b['cost'])
        assert b['terminal']!='GO' or b['cost']>k
        assert [i for i,_ in hist]==m.order[:len(hist)]
        return ret(b)
    finally:
        m.order=initial

def source(new):
    if not new:
        for g,c,l,s,y in cases():
            yield g,c,l,s,y,json.loads((D/'rescue'/'trace'/f'{g}_{c}_{l}.json').read_text())
    else:
        top=D/'new'
        items=(top/'ACTIONS.sha256').read_text().splitlines()
        assert len(items)==26
        for line in items:
            h,name=line.split();assert hashlib.sha256((top/name).read_bytes()).hexdigest()==h
        for c in (top/'COHORT.txt').read_text().split():
            for j,l in enumerate('AB'):
                r=json.loads((top/'actions'/f'{c}_{l}.json').read_text())
                yield 'unused',c,l,parts(full(top,c),j),truth(top,c)[32*j:32*j+32],r['repair']

def run(new):
    rows=[];raw={}
    for g,c,l,s,y,plan in source(new):
        model=PathModel(*s)
        res=decide_outside(model,lambda i:y[i])
        assert res==decide_outside(model,dict(res['trace']).__getitem__)
        start=res['start']
        assert res['trace'][:start]==plan['trace'][:start]
        assert start==plan['original']['cost'] and res['initial']==plan['original']['terminal']
        if res['initial']=='GO':
            assert all(res[k]==plan[k] for k in ['mask','t','cost'])
        raw[f'{g}_{c}_{l}']=res
        r=action_values(*s,y,dict(res,decision=res['terminal']))
        assert r['status'] in ('KEEP','PASS')
        if res['mask']: assert Q(r['exact_W'])>=1 and Q(r['exact_R'])>=0
        rows.append(dict(panel=g,product=c,lot=l,prior=start,base_go=int(res['initial']=='GO'),
                         outside=res['cost'],outside_go=int(res['terminal']=='GO'),
                         repair=plan['cost'],repair_go=int(plan['decision']=='GO'),
                         t=res['t'],mask=res['mask'],W=r['exact_W'],R=r['exact_R']))
    assert len(rows)==(26 if new else 60)
    tag='unused' if new else 'earlier'
    table(H/(tag+'.csv'),rows)
    (H/(tag+'.json')).write_text(json.dumps(raw,indent=1)+'\n')
    for g in dict.fromkeys(v['panel'] for v in rows):
        print(g,{k:sum(v[k] for v in rows if v['panel']==g) for k in ('prior','base_go','outside','outside_go','repair','repair_go')})
if __name__=='__main__':
    assert __debug__
    run('--unused' in sys.argv)
