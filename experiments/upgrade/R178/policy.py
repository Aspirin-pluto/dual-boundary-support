from lift import *
s=load('sealed.json')
assert sha('orders.json')==s['rankings']
orders=load('orders.json')
out={}
for m in ['Near','Transport']:
    scores,f,h=inputs(m)
    assert s['inputs'][m]==[sha(scores),h]
    acts=load(f,h)
    result=defaultdict(list)
    for k,r in sorted(orders[m].items()):
        p,c,t=k.split(':')
        row=[0.]*len(r['BB'])
        for j in r['active']:
            a=acts[f'VisA:{p}:{c}:{j}']['Exact']
            assert a['decision']=='GO' and a['mask']&(1<<int(t))
            row[32*j:32*j+32]=[float(Q(a['t']))]*32
        assert len(result[p+'_'+c])==int(t)
        result[p+'_'+c].append(row)
    out[m]=result
dump('actions.json',out)
