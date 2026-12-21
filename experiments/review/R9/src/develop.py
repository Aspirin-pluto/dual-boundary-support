"""Historical replay. Only archived scores and labels are opened."""
from core import *
from files import *
def archive_inputs(group,c):
    s=P/'archive'/group/(c+'.npz')
    with np.load(s) as f:z=[f[k] for k in ['H','M','F']]
    y=np.load(s.with_suffix('.npy')).astype('i')
    return z,y
def lots():
    for group in ('real','C12','C34','legacy'):
        for f in sorted((P/'archive'/group).glob('*.npz')):
            c=f.stem;z,y=archive_inputs(group,c)
            if group=='legacy':
                stem=c.split('_A')[0].split('_B')[0]
                order=sorted(range(len(y)),key=lambda i:hashlib.sha256(('R9-development/'+stem+'/'+str(i)).encode()).digest())
                z=[v[:,order] for v in z];y=y[order]
            for j in range(len(y)//32):
                yield group,c,j,parts(z,j),y[32*j:32*j+32]
def fixed_file():return P/'protocol'/'carried.json'
def fixed():
    chosen={}
    for c in TWO:
        z,y=archive_inputs('real',c)
        values=parts(z,0);model=PathModel(*values)
        answer=lambda i:int(y[i])
        r=model.both(answer)
        r['narrow']=model.narrow(r['select'],answer)
        for m,d in r.items():
            perf=action_values(*values,y[:32],d)
            print(c,m,d['decision'],d['t'],d['mask'],d['cost'],perf['W'],perf['R'])
            assert perf['status'] in ('PASS','KEEP')
        chosen[c]=r
    save(fixed_file(),chosen)
def result(z,y,d,model):
    e=ceiling(model,y)
    out={}
    for k in ['all','select']:
        rec=d[k];a=action_values(*z,y,rec);p=e[k]
        ok=p is not None and Q(p)>=1
        assert rec['decision']!='STOP' or not ok
        if rec['decision']=='GO':
            assert a['status']=='PASS' and Q(a['exact_W'])<=Q(p)
        out[k]=dict(a,decision=rec['decision'],cost=rec['cost'],t=rec['t'],mask=rec['mask'],
                      best=p,possible=ok,end=e['endpoint_'+k])
    return out
def historical():
    out=[];fixed()
    for group,c,j,z,y in lots():
        if not 0<y.sum()<32:
            out.append(dict(group=group,c=c,j=j,eligible=False));continue
        model=PathModel(*z);a=model.both(lambda i:int(y[i]))
        row=dict(group=group,c=c,j=j,eligible=True,gate_equal_H=[bool(q) for q in (z[0]==z[2]).all(1)],actions=a,
                 outcome=result(z,y,a,model))
        if c in TWO and group!='legacy':
            row['transfer']={k:action_values(*z,y,d) for k,d in read(fixed_file())[c].items()}
        out.append(row)
    save(P/'tables/development.json',out)
    for g in ('old','recent'):
        good=[r for r in out if r['eligible'] and (r['group']=='legacy')==(g=='old')]
        for k in ('all','select'):
            x=[r['outcome'][k] for r in good]
            print(g,k,len(x),sum(t['possible'] for t in x),sum(t['cost'] for t in x),
                  [sum(t['decision']==v for t in x) for v in ('GO','STOP','DEFER')],sum(t['W'] for t in x))
if __name__=='__main__':historical()
