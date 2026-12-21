"""Early KEEP for a fixed label budget. Outcomes are verified only after replay."""
import sys,time,ctypes as ct,os,json
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'src'))
from core import PathModel, np
from files import P,full,truth,read,parts,extension_units,CATS,save,check,table

lib=ct.CDLL(str(here/'find.so')); ptr=ct.c_void_p
arr=lambda dtype: np.ctypeslib.ndpointer(dtype,flags="C_CONTIGUOUS")
lib.initplan.restype=ptr
lib.initplan.argtypes=[ct.c_int,ct.c_int,arr('i2'),arr('i2'),arr('i4')]
lib.closeplan.argtypes=[ptr];lib.closeplan.restype=None
lib.possible.argtypes=[ptr,ct.c_int,arr('i4'),arr('i4'),arr('i8')];lib.possible.restype=ct.c_int
def audit(x,name,ask):
    z=np.full(32,-1,np.int8)
    engine=lib.initplan(len(x.A),int(name=='select'),x.B,x.A,np.array(x.order,'i4'))
    got=[];w=None;stat=np.zeros(2,'i8');calls=0
    def result(d,t=None,mask=0):
        return dict(cost=len(got),terminal=d,t=t,mask=mask,witness=w if d=='KEEP' else None,visits=int(stat[0]),leaves=int(stat[1]),calls=calls)
    try:
        while True:
            good=x.best(z,name)
            if good:return result('GO',*good)
            k=len(got)
            if w is None or w[:k]!=got:
                buf=np.empty(24,'i4');tmp=np.zeros(2,'i8')
                ok=lib.possible(engine,k,np.array(got,'i4'),buf,tmp)
                stat+=tmp;calls+=1
                if not ok:
                    assert not k or w[:k-1]==got[:-1]
                    return result('KEEP')
                w=buf.tolist()
                assert w[:k]==got
            assert k<24
            i=x.order[k];v=int(ask(i));assert v in (0,1)
            got.append(v);z[i]=v
    finally:lib.closeplan(engine)
def run(extra):
    tag='extension' if extra else 'main'
    check(P,'HORIZON_PLAN.sha256','PROTOCOL.sha256','EXTENSION.sha256' if extra else 'ACTIONS.sha256')
    if extra:check(P,'HORIZON_CODE.sha256','FOLLOW_extension.sha256')
    rows=[]
    for f,c,i in (extension_units() if extra else [(P,c,0) for c in CATS]):
        for j in range(2):
            name='T'+str(1+i*2+j) if extra else 'AB'[j]
            model=PathModel(*parts(full(f,c),j));lab=truth(f,c)[j*32:j*32+32]
            for mode in ('all','select'):
                start=time.process_time()
                a=audit(model,mode,lambda r:lab[r])
                cpu=time.process_time()-start
                old=read(P/'extension/results'/(f'{c}_{i}.json'))['records'][j][mode] if extra else read(P/'results/actions'/(c+'.json'))[name][mode]
                assert (old['decision']=='GO')==(a['terminal']=='GO')
                assert old['mask']==a['mask'] and old['t']==a['t'] and a['cost']<=old['cost']
                if a['terminal']=='GO':assert a['cost']==old['cost']
                # With lookahead only after 20, follow the same fixed order and
                # original impossibility test until then, then use reachability.
                short=old['cost'] if a['terminal']=='GO' else min(old['cost'],max(20,a['cost']))
                row=dict(product=c,lot=name,mode=mode,decision=old['decision'],original_cost=old['cost'],late_cost=short,**a)
                rows.append(row)
                print(c,name,mode,old['decision'],old['cost'],short,a['cost'],a['visits'],a['leaves'],round(cpu,6),flush=True)
    save(here/(tag+'.json'),rows)
    table(here/(tag+'.csv'),[{k:v for k,v in a.items() if k!='witness'} for a in rows])
if __name__=='__main__':run('--extension' in sys.argv)
