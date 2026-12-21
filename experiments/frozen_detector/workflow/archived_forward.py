"""Compute and seal the two envelopes without rendering peaks, reading ground truth, or loading final scores."""
from pathlib import Path
import numpy as np, os,sys,pandas as pd,json,hashlib,time,importlib.util,gc
from reuse import base7,allowance,dense,relative
import candidate
from eval8 import scores
from ranking_limits import curve
K=2007
here=Path(__file__).resolve().parent
runroot=Path(os.environ.get('CROSS_RUNS',here/'runs'))
results=Path(os.environ.get('CROSS_RESULTS',here/'results'))
results.mkdir(exist_ok=True,parents=True)
def digest(a):
 return hashlib.sha256(memoryview(np.ascontiguousarray(a))).hexdigest()
def sha(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def runmod(c):
 s=importlib.util.spec_from_file_location('arch_'+c,runroot/c/'readout.py')
 m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
 return m
def panel(c):
 return 'Texture' if c in ('carpet','leather','tile','wood') else ('Fresh' if c in ('peach','potato') else 'Check')
def material(c,m):
 z=np.load(m.S/'tiles'/(c+'.npy')).astype('f')
 d=m.D/'focus9'
 point=m.load(d/'ring'/(c+'.npz'))['z'].astype('f'),json.loads((d/'envelope.json').read_text())[c],m.load(d/'ring'/(c+'_ids.npz'))['ids']
 candidate.BASE=m.D/'local10'
 fields=[point]+candidate.sources10(candidate.BASE/'joint',c)
 model=m.build(c)
 for t in range(5):
    q,r=z[5:],z[t]
    inputs=[(v[t],p[t],j[t]) for v,p,j in fields]
    b,x,T,o=base7(model,t)
    cal=model[1]['cal'][t,0].astype('d')
    q1,q3=np.quantile(cal,[.25,.75])
    price,local,_=allowance(b,o,q,r)
    base=dense(x)+dense(relative(q,r)*price*local)
    yield t,base,x,T,price,inputs,q1,q3,(b,x,T,o,q,r)
    del base
def candidates(price,inputs):
 """Block eligibility and peak strength as in the three frozen branches. No kernel values."""
 out=[[] for _ in range(len(price))]
 for branch,(z,peak,idx) in enumerate(inputs):
    v=np.maximum(z-np.quantile(z,.99,axis=(1,2),keepdims=True).astype('f'),0.)
    for i,j,k in np.argwhere((v>peak)&(price>0)):
        off=int(idx[i,j,k])
        cy=int((j*4+off//4+.5)*448/256);cx=int((k*4+off%4+.5)*448/256)
        assert 3<=cy<445 and 3<=cx<445
        out[i].append((cy,cx,float(v[i,j,k]*price[i,j,k]),branch))
 return out
def window(cands,shape):
 mask=np.zeros(shape,bool)
 for y,x,s,kind in cands: mask[y-3:y+4,x-3:x+4]=True
 return mask
def estimate(base,x0,t0,cs,pack):
 mask=window(cs,base.shape)
 assert (base>=x0).all()
 indices=np.argpartition(base.ravel(),-K)[-K:]
 b=float(np.mean(base.ravel()[indices],dtype=np.float64))
 tau=float(np.min(base.ravel()[indices]))
 cnt=int(mask.sum());n0=int(mask.ravel()[indices].sum())
 if not cs:return b,tau,0,0,0.,0.,0.,0.
 mx=0.
 for y,x,strength,_ in cs:
    sl=np.s_[y-3:y+4,x-3:x+4]
    repayment=float(np.maximum(t0[sl]-x0[sl],0.).max())
    mx=max(mx,strength+repayment)
 # Two nonnegative float32 additions. The kernel is at most one.
 # Four machine epsilons times this local scale dominate the two rounding errors.
 pad=4*np.finfo('f').eps*(float(x0[mask].max())+mx)
 eps=float(mx+pad)
 v=curve(base,mask,K)
 assert abs(v.original-b)<1.e-9
 upper=max(0.,v.score(eps)-b)
 loose=eps*min(cnt,K)/K
 assert upper<=loose+1.e-9
 # Store every original value inside, and top K outside, sufficient for independent reconstruction.
 k=min(K,(~mask).sum())
 pack.append((base[mask],np.partition(base[~mask],-k)[-k:] if k else np.empty(0,'f'),np.asarray(cs,dtype='d')))
 return b,tau,cnt,n0,float(mx),eps,upper,loose
def run(c):
 out=results/c;out.mkdir(exist_ok=True)
 assert not (out/'seal.json').exists(), 'A sealed forecast already exists.'
 m=runmod(c)
 rows=[];batches=[]
 for t,base,x,T,price,fields,q1,q3,_ in material(c,m):
    cs=candidates(price,fields)
    t0=dense(T);x0=dense(x)
    b=scores(base)
    pack=[];active=[]
    for i,a in enumerate(base):
        u,theta,n,n0,mx,eps,cap,loose=estimate(a,x0[i],t0[i],cs[i],pack)
        if n:active.append(i)
        rec=dict(panel=panel(c),category=c,ref=t,view=i,B=float(b[i]),B64=u,theta=theta,q1=q1,q3=q3,
             enabled=bool(q3<=2*q1),med_x=float(np.quantile(x[i],.5)),sites=n,already=n0,
             raw_env=mx,eps=eps,cap=cap,loose=loose,npoint=0,ndirect=0,nring=0)
        for y,w,s,d in cs[i]:rec[('npoint','ndirect','nring')[d]]+=1
        rows.append(rec)
    trace={'view':np.array(active,dtype='i4')}
    if active:
        for j,key in enumerate(('inside','outside','centers')):
            v=[p[j] for p in pack];trace[key]=np.concatenate(v);trace[key+'_p']=np.cumsum([0]+list(map(len,v)),dtype='i4')
    f=out/(str(t)+'.npz')
    np.savez_compressed(f,**trace)
    batches.append(dict(ref=t,base_digest=digest(base),trace=f.name,trace_digest=sha(f)))
    del t0,x0
    print('forecast staged',c,t,len(b),flush=True)
 preview=out/'forecast.csv.gz'
 pd.DataFrame(rows).to_csv(preview,index=False,float_format='%.17g')
 seal=dict(product=c,records=len(rows),sha=sha(preview),batches=batches,source=sha(Path(__file__)),
           design=sha(here/'design.lock'),completed=time.time_ns())
 (out/'seal.json').write_text(json.dumps(seal,indent=2)+'\n')
 print('sealed',c,len(rows),sha(preview),flush=True)
if __name__=='__main__':run(sys.argv[1])
