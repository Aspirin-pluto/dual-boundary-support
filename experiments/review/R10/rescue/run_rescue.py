from policy import *
import csv,json,subprocess,tempfile
from files import truth,parts,full,extension_units,CATS,table,save
from core import action_values
def cases():
    for group,units in [('main',[(P,c,0) for c in CATS]),('extension',list(extension_units())),('external',[(P/'external',c,0) for c in (P/'external/COHORT.txt').read_text().split()])]:
        for folder,c,i in units:
            arr=full(folder,c)
            for j in range(2):
                l='T'+str(1+2*i+j) if group=='extension' else 'AB'[j]
                yield group,c,l,parts(arr,j),truth(folder,c)[32*j:32*j+32]
def main():
    rows=[]
    with tempfile.TemporaryDirectory() as d:
        dll=Path(d)/'prefix.so'
        subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared',str(P/'prefix/prefix.cpp'),'-o',str(dll)],check=True)
        engine=bind(dll)
        for group,c,l,s,y in cases():
            def ask(i):return int(y[i])
            m=PathModel(*s)
            r=decide(m,ask,engine)
            trace=HERE/'trace'/(group+'_'+c+'_'+l+'.json')
            save(trace,r)
            score=action_values(*s,y,r)
            assert score['status'] in ['KEEP','PASS']
            b=r['original']
            rows.append(dict(panel=group,product=c,lot=l,start=b['cost'],cost=r['cost'],extra=r['cost']-b['cost'],
                 plans=len(r['plans']),reason=r['reason'],go=int(r['mask']>0),mask=r['mask'],t=r['t'],W=score['exact_W'],R=score['exact_R']))
            print(group,c,l,r['reason'],b['cost'],r['cost'],score['exact_W'],flush=True)
    table(HERE/'lots.csv',rows)
    for g in ('main','extension','external'):
        v=[r for r in rows if r['panel']==g]
        print(g,{k:sum(r[k] for r in v) for k in ('start','cost','extra','go')})
if __name__=='__main__':main()
