"""Run the already frozen predictor on a new product. No parsing of anomaly labels until evaluation."""
from pathlib import Path
import os,sys,json,hashlib
import numpy as np,pandas as pd
from reuse import base7,allowance,dense,restore,render
import candidate
from frozen12 import score_one
from native_tools import background,native_pro
from sklearn.metrics import roc_auc_score
import cv2
cv2.setNumThreads(1)
E=Path(__file__).resolve().parent
INVENTORY=json.loads((E/'dataset'/'manifest.json').read_text())
CAT=INVENTORY['category']; N=len(INVENTORY['test'])
C=E/'computed';D=E/'detail'/'out';S=E/'small'/'out'
RESULT=Path(os.environ.get('BAGEL_OUT',E/'results'))
RESULT.mkdir(exist_ok=True,parents=True)
def load(path):return dict(np.load(path,allow_pickle=False))
def build(c):
    z=load(C/'self.npz')
    z['c']=np.stack([load(E/'lpca'/'out'/f'{i}.npz')['extra'] for i in range(5)])
    grids=load(C/'contexts.npz')
    p=load(S/'color'/(c+'_cross.npz'))['v']
    nn=load(S/'evidence'/(c+'_nn.npz'))['nn']
    iv=load(S/'evidence'/(c+'.npz'))['iv']
    cover=load(S/'evidence'/(c+'_cover.npz'))['value']
    assert len(p)==len(cover)==len(nn)==5
    assert len(iv)==5+nn.shape[1]==5+N
    return z,grids,p,nn,iv,cover
def predict(c=CAT):
    m=build(c)
    Z=np.load(S/'tiles'/(c+'.npy')).astype('f')
    assert len(Z)==5+N
    z0=load(D/'focus9'/'ring'/(c+'.npz'))['z'].astype('f')
    ids=load(D/'focus9'/'ring'/(c+'_ids.npz'))['ids']
    peaks=json.loads((D/'focus9'/'envelope.json').read_text())[c]
    candidate.BASE=D/'local10'
    fields=candidate.sources10(candidate.BASE/'joint',c)
    for t in range(5):
        b,x,T,o=base7(m,t)
        price,_,_=allowance(b,o,Z[5:],Z[t])
        first,F=restore(b,x,T,o,Z[5:],Z[t],z0[t],peaks[t],ids[t])
        t0=dense(T);x0=dense(x)
        for z,pk,uid in fields:
            render(first,F,t0,x0,price,z[t],pk[t],uid[t])
        del first,t0,x0
        cal=m[1]['cal'][t,0]
        q1,q3=np.quantile(cal.astype('d'),[.25,.75])
        score=np.array([score_one(h,r,cal) for h,r in zip(F,x)])
        yield t,F,score,q1,q3
def run():
    from eval8 import scores
    f=load(C/'geometry.npz')
    geo=(background(f['shape'],448,f['positions'],f['mass']),f['positions'],f['mass'],f['boundaries'])
    y=f['truth'].astype(bool)
    assert len(y)==N and 0<y.sum()<N
    rows=[];scored=[];maps=[]
    nn=load(S/'evidence'/(CAT+'_nn.npz'))['nn']
    for t,F,frozen,q1,q3 in predict():
        def evaluate(m,h,s):
            assert h.shape==(N,448,448) and s.shape==(N,) and np.isfinite(s).all()
            pro=native_pro(h.ravel(),*geo)
            rows.append(dict(ref=t,method=m,auc=100*roc_auc_score(y,s),native01=pro,q1=q1,q3=q3,uses_median=bool(q3<=2*q1)))
            scored.append(pd.DataFrame(dict(ref=t,view=np.arange(len(y)),bad=y,method=m,score=s)))
            maps.append(dict(ref=t,method=m,sha256=hashlib.sha256(memoryview(np.ascontiguousarray(h))).hexdigest()))
        raw=scores(F)
        evaluate('Frozen',F,frozen)
        evaluate('R10',F,raw)
        assert maps[-1]['sha256']==maps[-2]['sha256']
        if q3>2*q1: assert np.array_equal(raw,frozen)
        for name,g in [('LocalPCA',load(E/'lpca'/'out'/f'{t}.npz')['local_author']),('PatchNN',nn[t])]:
            h=dense(g);evaluate(name,h,scores(h));del h
        print('done',t,flush=True)
    r=pd.DataFrame(rows)
    assert len(r)==20
    r.to_csv(RESULT/'by_reference.csv',index=False)
    pd.concat(scored).to_csv(RESULT/'scores.csv',index=False)
    pd.DataFrame(maps).to_csv(RESULT/'map_hashes.csv',index=False)
    s=r.groupby('method').agg(worst=('auc','min'),avg=('auc','mean'),native01=('native01','mean'))
    s.to_csv(RESULT/'summary.csv')
    print(s.round(4))
if __name__=='__main__':run()
