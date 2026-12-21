"""Derive the KDD table and mentor report from the actual lot decisions. Python standard library only."""
import sys,csv,json
from fractions import Fraction as Q
from pathlib import Path
H=Path(__file__).resolve().parent
def read(path):
    with (H/path).open() as f:return list(csv.DictReader(f))
def keyed(path,panel=None):
    rows=read(path); d={(panel or v['panel'],v['product'],v['lot']):v for v in rows}
    assert len(d)==len(rows)
    return d
def collect():
    a=keyed('audit/lots.csv')
    counts=keyed('stratified/lots.csv')
    repaired=keyed('rescue/lots.csv')
    control=keyed('matched/earlier.csv')
    assert len(a)==60 and a.keys()==counts.keys()==repaired.keys()==control.keys()
    missed=keyed('coverage/counts.csv')
    assert set(missed)=={k for k,r in a.items() if r['feasible']=='1' and r['go']=='0'}
    new=keyed('new/lots.csv','unused')
    assert len(new)==26
    control.update(keyed('matched/unused.csv'))
    panels={}
    for k,v in {**a,**new}.items():
        prior=k in a
        r=repaired[k] if prior else v
        b=counts[k] if prior else v
        x=control[k]
        feasible=int(v['feasible'])
        init=v['decision' if prior else 'initial']
        go=init=='GO'
        n=int(v['original' if prior else 'base'])
        screen=int(b['screened']); common=int(b['stratified']); exact=int(v['exact'])
        final=int(r['cost' if prior else 'repair'])
        possible=int(missed[k]['minimum'] if prior else v['minimum_after']) if feasible and not go else None
        labels=int(x['outside']); fresh=int(r['go'])
        assert 0<=exact<=common<=screen<=n<=24 and exact<=labels<=24 and exact<=final<=24
        assert int(x['prior'])==exact and int(x['repair'])==final and int(x['repair_go'])==fresh
        assert int(go)==int(x['base_go'])<=int(x['outside_go'])<=feasible
        assert go<=fresh<=feasible
        if go:assert n==labels==final==exact
        if fresh: assert Q(r['W'])>=1 and Q(r['R'])>=0
        if fresh and not go:assert possible<=final
        if int(x['outside_go']) and not go:assert possible<=labels
        p=panels.setdefault(k[0],{})
        vals=dict(lots=1,feasible=feasible,base=n,screen=screen,count=common,exact=exact,outside=labels,repair=final,
                  saved=common-exact,shortened=int(common>exact),base_go=go,stop=init=='STOP',defer=init=='DEFER',
                  outside_go=int(x['outside_go']),repair_go=fresh,opportunities=possible is not None and possible<=24,
                  recovered=fresh-int(go),extra=final-exact,unused_cost=(final-exact)*(1-fresh),over_base=final>n)
        for field,value in vals.items():p[field]=p.get(field,0)+value
        p['gain_total']=str(Q(p.get('gain_total','0'))+Q(r['W']))
        if common>exact:p.setdefault('saved_on',set()).add(k[1])
    for k,p in panels.items():
        p['saved_on']=sorted(p.get('saved_on',[]))
        assert p['lots']==p['base_go']+p['stop']+p['defer']
        p['cheaper_fixed']=p['exact']<p['count'] and p['exact']<p['base']
        p['added_value']=p['recovered']>0 and p['repair']<=p['base']
        p['W_mean']=float(Q(p['gain_total'])/p['lots'])
    assert [panels[k]['lots'] for k in ('main','extension','external','unused')]==[30,12,18,26]
    assert [sum(panels[k][s] for k in ('main','extension','external')) for s in ('base','screen','count','exact','outside','repair','base_go','repair_go','unused_cost')]==[1189,989,981,803,822,859,12,15,29]
    return panels
if __name__=='__main__':
    assert __debug__
    values=collect();out=H/'ledger.json'
    if '--write' in sys.argv:out.write_text(json.dumps(values,indent=2)+'\n')
    assert json.loads(out.read_text())==values
    for key,rec in values.items():print(key,*(rec[k] for k in ('lots','feasible','base','screen','count','exact','outside','repair','base_go','outside_go','repair_go')))
    print('PASS. 86 lots. Each cost is charged separately, including unsuccessful queries.')
