"""Recompute operating points, prefix-conditional cost, and switch times with a second search."""
from control import *
from policy import bind, bits, P, np
import test as alternate
import tempfile,subprocess

def evaluate(new):
    label='unused' if new else 'earlier'
    records=json.loads((H/(label+'.json')).read_text())
    out=[]; count=0
    with tempfile.TemporaryDirectory() as tmp:
        dll=Path(tmp)/'prefix.so'
        subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared',str(P/'prefix/prefix.cpp'),'-o',str(dll)],check=True)
        solver=bind(dll)
        second=alternate.Search(tmp,900.)
        for g,c,l,s,y,plan in source(new):
            key=f'{g}_{c}_{l}';r=records[key];m=PathModel(*s)
            k=r['start'];a=m.order;w=a[:k]+a[24:]+a[k:24]
            assert len(r['trace'])==r['cost']<=24 and k<=r['cost']
            assert r['trace'][:k]==plan['trace'][:k]
            assert r['trace']==[[i,int(y[i])] for i in w[:r['cost']]]
            batch=alternate._check.Batch(*s)
            if r['initial']=='GO':
                assert r['cost']==k and r['mask']==plan['mask'] and r['t']==plan['t'];continue
            if r['terminal']=='KEEP':
                ans,_=second.run(batch.A[:,:,w],batch.B[:,w],24,[v for _,v in r['trace']],'select')
                assert not ans
                if r['cost']>k:
                    prev,_=second.run(batch.A[:,:,w],batch.B[:,w],24,[v for _,v in r['trace'][:-1]],'select')
                    assert prev is not None
            else:
                z=np.full(32,-1,np.int8)
                for j,(i,lab) in enumerate(r['trace']):
                    z[i]=lab
                    if j+1<r['cost']:assert not m.best(z,'select')
                assert list(m.best(z,'select'))==[r['t'],r['mask']]
            count+=1
            if not batch.sweep(y)['select']['possible']: continue
            for typ,trace in [('repair',plan['trace']),('outside',r['trace'])]:
                def optimum(known):
                    result=np.zeros(12,'i8')
                    ok=solver(len(m.A),m.B,m.A,bits(y),known,result)
                    assert ok and result[0]==result[1]
                    return int(result[0])
                initial=optimum(0)
                last=initial
                for j in range(k,len(trace)+1):
                    known=sum(1<<i for i,_ in trace[:j])
                    cur=optimum(known)
                    assert last<=cur<=last+(j-k==0)*k+(j>k)
                    assert (cur==j)==(j==len(trace) and (r['terminal'] if typ=='outside' else plan['decision'])=='GO')
                    out.append(dict(panel=g,product=c,lot=l,rule=typ,initial=initial,k=k,j=j,minimum=cur,
                                    slack=24-cur,added_cost=cur-last))
                    last=cur
    assert len(records)==(26 if new else 60)
    if out: table(H/(label+'_costs.csv'),out)
    print('Confirmed',len(records),'lots and',count,'original retention points.',len(out),'feasible-miss prefix records.')
if __name__=='__main__':
    assert __debug__
    evaluate('--unused' in sys.argv)
