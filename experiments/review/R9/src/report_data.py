"""Assessment after the complete A, B and carry decisions are sealed."""
from core import *
from files import *
from develop import result,fixed_file
def record(folder,c,save_to):
    z=full(folder,c);y=truth(folder,c)
    with io.BytesIO() as a:
        np.save(a,y);write(save_to,a.getvalue())
    return z,y
def runone(c,name,d,z,y,prior,g):
    r=dict(product=c,lot=name,eligible=bool(0<y.sum()<len(y)),gate=bits(g),actions=d)
    if not r['eligible']:return r
    model=PathModel(*z)
    for k,a in d.items():
        assert len(a['trace'])==a['cost']<=CAP
        assert a['trace']==[[i,int(y[i])] for i in model.order[:a['cost']]]
    r['outcome']=result(z,y,d,model)
    # Feasibility of endpoints under exactly the same first 24 answers.
    # Retrospective opportunity only. This diagnostic incurs no policy release.
    prefix=np.full(len(y),-1,'i1');prefix[model.order[:24]]=y[model.order[:24]]
    r['endpoints24']={k:model.best(prefix,k,True) is not None for k in ['all','select']}
    assert all(not v or d[k]['decision']=='GO' for k,v in r['endpoints24'].items())
    if prior:
        r['transfer']={k:action_values(*z,y,a) for k,a in prior.items()}
        r['frozen']={k:{field:a[field] for field in ['t','mask','decision','cost']} for k,a in prior.items()}
        if prior['narrow']['decision']=='GO':
            a=dict(prior['narrow'],mask=31)
            r['same_t_all']=action_values(*z,y,a)
    return r
def summarize(data):
    rows=[a for a in data if a['eligible']]
    out=dict(eligible=len(rows),total=len(data))
    for mode in ['all','select']:
        x=[r['outcome'][mode] for r in rows]
        d=dict(labels=sum(z['cost'] for z in x),possible=sum(z['possible'] for z in x),points=sum(z['W'] for z in x),
               end24=sum(r['endpoints24'][mode] for r in rows),
               endtruth=sum(z['end'] is not None and Q(z['end'])>=1 for z in x),
               by_cap={cap:sum(z['cost']<=cap and z['decision']=='GO' for z in x) for cap in [8,16,24]})
        for verdict in ['GO','STOP','DEFER']:d[verdict]=sum(z['decision']==verdict for z in x)
        assert not any(z['status'] in ['HARM','SHORT'] for z in x)
        out[mode]=d
    for mode in ['all','select','narrow','same_t_all']:
        rlist=[r for r in rows if 'transfer' in r]
        x=([r['transfer'][mode] for r in rlist] if mode!='same_t_all' else [r[mode] for r in rlist if mode in r])
        s={status:sum(z['status']==status for z in x) for status in ['PASS','HARM','SHORT','KEEP']}
        s['W_total']=sum(z['W'] for z in x)
        s['min_R']=min([z['R'] for z in x]+[0])
        out['carry_'+mode]=s
    return out
def export(data,name):
    save(P/'tables'/(name+'.json'),data)
    rows=[]
    for r in data:
        if not r['eligible']:continue
        for k,x in r['outcome'].items():
            rows.append(dict(product=r['product'],lot=r['lot'],mode=k,gate=r['gate'],
                     decision=x['decision'],label_cost=x['cost'],t=x['t'],mask=x['mask'],ceiling=x['best'],
                     endpoint_at_24=r['endpoints24'][k],W=x['W'],R=x['R'],W_exact=x['exact_W'],R_exact=x['exact_R'],
                     **{'delta_'+str(i+1):a for i,a in enumerate(x['delta'])}))
    table(P/'tables'/(name+'.csv'),rows)
    transfer=[]
    for r in data:
        if 'transfer' not in r:continue
        for k,d in r['frozen'].items():
            x=r['transfer'][k]
            transfer.append(dict(product=r['product'],lot=r['lot'],mode=k,source_cost=d['cost'],target_cost=0,t=d['t'],
                   mask=d['mask'],outcome=x['status'],W=x['W'],R=x['R'],W_exact=x['exact_W'],R_exact=x['exact_R'],
                   **{'delta_'+str(i+1):a for i,a in enumerate(x['delta'])}))
    table(P/'tables'/(name+'_transfer.csv'),transfer)
    stats={'pooled':summarize(data)}
    if name=='main':
        stats.update({j:summarize([r for r in data if r['lot']==j]) for j in ['A','B']})
    else:
        stats.update({c:summarize([r for r in data if r['product']==c]) for c in TWO})
    save(P/'tables'/(name+'_summary.json'),stats)
    print(name,json.dumps(stats))
def main(extra):
    check(P,'PROTOCOL.sha256','EXTENSION.sha256' if extra else 'ACTIONS.sha256')
    data=[]
    if extra:
        for f,c,i in extension_units():
            nm=extension_name(c,i)
            z,y=record(f,c,P/'extension/labels'/(nm+'.npy'))
            a=read(P/'extension/results'/(nm+'.json'))
            z0=np.load(P/'archive/real'/(c+'.npz'))
            assert np.array_equal(z0['g'],z[3])
            for j,d in enumerate(a['records']):
                data.append(runone(c,f'T{1+2*i+j}',d,parts(z,j),y[32*j:32*j+32],read(fixed_file())[c],z[3][:,0]))
        export(data,'extension')
    else:
        check(P,'FIRST.sha256')
        for c in CATS:
            z,y=record(P,c,P/'labels'/(c+'.npy'))
            a=read(P/'results/actions'/(c+'.json'))
            assert a['A']==read(P/'results/first'/(c+'.json'))
            for j,q in enumerate(['A','B']):
                data.append(runone(c,q,a[q],parts(z,j),y[32*j:32*j+32],a['A'] if j else None,z[3][:,0]))
        export(data,'main')
if __name__=='__main__':main('--extension' in sys.argv)
