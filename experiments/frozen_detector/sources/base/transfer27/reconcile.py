"""After sealing and native frozen scoring, replay both maps and join the test labels."""
from forward import *
from reuse import restore,render
from PIL import Image
import cv2
cv2.setNumThreads(1)
read=lambda p:pd.read_csv(p,float_precision='round_trip')
def hit(x,mask):return bool(np.any(mask.ravel()[np.argpartition(x.ravel(),-K)[-K:]]))
def run(c):
 out=results/c
 seal=json.loads((out/'seal.json').read_text())
 assert seal['sha']==sha(out/'forecast.csv.gz') and seal['source']==sha(here/'forward.py')
 fc=read(out/'forecast.csv.gz')
 m=runmod(c)
 if panel(c)!='Check': assert seal['completed']<=(m.RESULT/'scores.csv').stat().st_mtime_ns
 arch=read(m.RESULT/'scores.csv')
 hashes=read(m.RESULT/'map_hashes.csv')
 geo=m.load(m.C/'geometry.npz')
 y=geo['truth'].astype(bool)
 masks=np.zeros((len(y),448,448),bool);sm=np.zeros(len(y),bool)
 for i,row in enumerate(m.INVENTORY['test']):
    assert y[i]==bool(row['bad'])
    if y[i]:
        gt=np.array(Image.open(m.E/'dataset'/row['mask']))>0
        assert gt.shape==tuple(geo['shape'][i]) and gt.any()
        masks[i]=cv2.resize(gt.astype('f'),(448,448),interpolation=cv2.INTER_AREA)>0
        _,_,st,_=cv2.connectedComponentsWithStats(gt.astype('uint8'),connectivity=8)
        sm[i]=st[1:,-1].max()<=.001*gt.size
 res=[]
 for t,base,x,T,price,inputs,q1,q3,params in material(c,m):
    sub=fc[fc.ref==t].sort_values('view').copy().reset_index(drop=True)
    batch=seal['batches'][t]
    assert digest(base)==batch['base_digest'] and sha(out/batch['trace'])==batch['trace_digest']
    cs=candidates(price,inputs)
    first,H=restore(*params,*inputs[0]);t0=dense(T);x0=dense(x)
    for z,p,ids in inputs[1:]:render(first,H,t0,x0,price,z,p,ids)
    del first,t0,x0
    digestH=digest(H)
    saved=hashes.query("ref==@t and method in ['R10','Frozen']")
    assert len(saved)==2 and all(saved.sha256==digestH)
    raw=scores(H).astype('d')
    corrected=raw-sub.enabled.to_numpy()*sub.med_x.to_numpy()
    for key,score in [('R10',raw),('Frozen',corrected)]:
        np.testing.assert_array_equal(score,arch.query('ref==@t and method==@key').sort_values('view').score.to_numpy())
    sub['bad']=y;sub['small']=sm;sub['H']=raw;sub['F']=corrected
    post=[]
    for i,(a,b) in enumerate(zip(base,H)):
        diff=b.astype('d')-a
        mask=window(cs[i],a.shape)
        assert (diff>=0).all() and not np.any((diff>0)&~mask) and np.sum(mask)==sub.sites.iloc[i]
        amp=float(np.max(diff))
        full=float(b.ravel()[np.argpartition(b.ravel(),-K)[-K:]].mean(dtype=np.float64))
        gain=full-sub.B64.iloc[i]
        assert amp<=sub.eps.iloc[i]+1.e-10 and -1.e-10<=gain<=sub.cap.iloc[i]+1.e-9
        post.append(dict(H64=full,actual_gain=gain,actual_amp=amp,changed=int((diff>0).sum()),
                         hit_b=hit(a,masks[i]),hit_h=hit(b,masks[i])))
    res.append(pd.concat([sub,pd.DataFrame(post)],axis=1))
    print('reconciled',c,t,len(H),digestH,flush=True)
    del H
 assert sum(map(len,res))==len(fc)==seal['records']
 pd.concat(res,ignore_index=True).to_csv(results/(c+'.csv.gz'),index=False,float_format='%.17g')
if __name__=='__main__':run(sys.argv[1])
