"""Locked Select-only re-evaluation. Build R9 native libraries beforehand. Run with python -B."""
import os,sys,tempfile,subprocess,json,hashlib
from pathlib import Path
from fractions import Fraction as Q
here=Path(__file__).resolve().parent
sprint=here.parent
sys.path.insert(0,str(sprint/'rescue'))
from policy import P,decide,bind,PathModel,np,bits
from files import full,truth,parts,table,save,read,check,write,digest
from core import action_values
import test as independent
sys.path[:0]=[str(sprint/'stratified'),str(sprint/'audit')]
import replay as strong
import verify_repair as v
def run_decision(c,j,engine):
    vals=parts(full(here,c),j)
    y=truth(here,c)[32*j:32*j+32]
    model=PathModel(*vals)
    ask=lambda i:int(y[i])
    # Neither callback supplies a class total, any metadata or any unqueried answer.
    r=decide(model,ask,engine)
    ref=model.run('select',ask)
    base,path,order,_,_=strong.make_panel(here,c,j)
    assert order==model.order
    s,t,_=strong.Screens(base,path).replay(ref['trace'])
    a=dict(product=c,lot="AB"[j],original=ref,exact=r['original'],repair=r,screen=s,count=t)
    f=here/'actions'/(c+'_'+"AB"[j]+'.json')
    save(f,a)
    return f
def score(c,j,engine,negative):
    l='AB'[j]
    rec=read(here/'actions'/(c+'_'+l+'.json'))
    vals=parts(full(here,c),j);y=truth(here,c)[32*j:32*j+32]
    assert rec['product']==c and rec['lot']==l
    ref,e,r=rec['original'],rec['exact'],rec['repair']
    model=PathModel(*vals)
    assert ref['cost']>=rec['screen']>=rec['count']>=e['cost']
    assert e['cost']<=r['cost']<=24
    # Re-run from saved, acquired answers only. Abort if the policy peeks.
    seen=dict(r['trace'])
    assert decide(model,lambda i:seen[i],engine)==r
    A,B,ts,_,idx=independent._schedule(vals)
    order=idx+sorted(set(range(32))-set(idx))
    prep=np.ascontiguousarray(A[:,:,order]),np.ascontiguousarray(B[:,order]),ts,idx
    report=independent.verify(negative,vals,y,dict(select=ref),
         dict(product=c,lot=l,mode='select',original_cost=ref['cost'],decision=ref['decision'],**e),prep)
    assert report['verified']
    report.pop('search_cpu_s',None)
    if ref['decision']=='GO':
        assert e['cost']==r['cost']==ref['cost'] and all(e[k]==r[k]==ref[k] for k in ('t','mask'))
    v.verify_queries(r,y.tolist(),model.order,(c,l))
    old=independent._check.Batch(*vals)
    old.validate(ref,True)
    verdict=old.sweep(y)
    if not verdict['eligible']:
        return None,dict(verification=report,eligible=False)
    full_info=verdict['select'];feasible=int(full_info['possible'])
    assert ref['decision']!='STOP' or not feasible
    score=action_values(*vals,y,r)
    assert score['status'] in ('KEEP','PASS')
    diagnostics=dict(verification=report,eligible=True,possible=feasible)
    start=e['cost'];best=''
    if r['decision']=='GO':
        assert feasible and Q(score['exact_W'])>=1 and Q(score['exact_R'])>=0
    if r['reason']=='recovered':
        data={(i,h):tuple(Q(float(x[i,h])) for x in [vals[2],vals[0],vals[1]]) for i in range(5) for h in range(32)}
        detail=v.verify_new(data,y.tolist(),r,(c,l))
        assert Q(detail['W'])==Q(score['exact_W']) and Q(detail['R'])==Q(score['exact_R'])
        diagnostics['added']=detail
    if feasible and ref['decision']!='GO':
        out=np.zeros(12,'i8')
        known=sum(1<<i for i,_ in r['trace'][:start])
        ok=engine(len(A),model.B,model.A,bits(y),known,out)
        assert ok==1 and out[0]==out[1]
        best=int(out[0])
        assert r['decision']!='GO' or best<=r['cost']
        witnesses=[i for i in range(32) if int(out[4])>>i&1]
        trial=np.full(32,-1,'i1');trial[witnesses]=y[witnesses]
        assert len(witnesses)==best and model.best(trial,'select')
        diagnostics['shortest']={'prefix':start,'minimum':best,'known':witnesses}
    row=dict(product=c,lot=l,positives=int(y.sum()),feasible=feasible,ceiling=str(full_info['best_safe_W_pp']),
        initial=ref['decision'],base=ref['cost'],screened=rec['screen'],stratified=rec['count'],exact=start,
        repair=r['cost'],extra=r['cost']-start,reason=r['reason'],go=int(r['decision']=='GO'),
        t=r['t'],mask=r['mask'],W=score['exact_W'],R=score['exact_R'],minimum_after=best)
    return row,diagnostics
def work(names):
    with tempfile.TemporaryDirectory() as temp:
        dll=Path(temp)/'prefix.so'
        subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared',str(P/'prefix/prefix.cpp'),'-o',str(dll)],check=True)
        engine=bind(dll)
        files=[]
        for c in names:
            for j in range(2):files.append(run_decision(c,j,engine))
            print('Sealed',c,flush=True)
        write(here/'ACTIONS.sha256',''.join(digest(f)+'  '+str(f.relative_to(here))+'\n' for f in files))
        check(here,'ACTIONS.sha256')
        search=independent.Search(temp,900.)
        rows=[];checks={}
        for c in names:
            for j in range(2):
                row,verify=score(c,j,engine,search)
                if row is not None:rows.append(row)
                checks[c+'_'+'AB'[j]]=verify
            print('Verified',c,flush=True)
        table(here/'lots.csv',rows)
        save(here/'checked.json',checks)
        totals={k:sum(row[k] for row in rows) for k in ('feasible','base','screened','stratified','exact','repair','extra','go')}
        totals.update(lots=len(rows),start_go=sum(r['initial']=='GO' for r in rows),
           opportunities=sum(r['minimum_after']!='' and r['minimum_after']<=24 for r in rows),
           recovered=sum(r['reason']=='recovered' for r in rows),
           shortened=sum(r['exact']<r['stratified'] for r in rows),
           products_shortened=len({r['product'] for r in rows if r['exact']<r['stratified']}),
           W_average=float(sum(Q(r['W']) for r in rows)/len(rows)))
        save(here/'summary.json',totals);print(totals)
if __name__=='__main__':
    assert __debug__
    check(here,'PLAN.sha256','COHORT.sha256','CODE.sha256')
    names=(here/'COHORT.txt').read_text().split()
    assert len(set(names))==len(names)==13
    work(names)
