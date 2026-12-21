"""Read off the frozen R12 score without labels or masks. Verify the R10/R12 map identity."""
from forward import *
from reuse import restore,render
def run(c):
 out=results/c
 assert not (out/'score_seal.json').exists()
 seal=json.loads((out/'seal.json').read_text())
 assert seal['sha']==sha(out/'forecast.csv.gz') and seal['source']==sha(here/'forward.py')
 fc=pd.read_csv(out/'forecast.csv.gz',float_precision='round_trip')
 m=runmod(c)
 assert all(set(q)=={'file'} for q in m.INVENTORY['test'])
 maps=[];res=[]
 for t,H,F,q1,q3 in m.predict():
    sub=fc[fc.ref==t].sort_values('view').copy().reset_index(drop=True)
    assert len(sub)==len(F)==len(m.INVENTORY['test'])
    assert (sub.q1==q1).all() and (sub.q3==q3).all()
    assert (sub.enabled==bool(q3<=2*q1)).all()
    raw=scores(H).astype('d')
    corrected=raw-sub.enabled.to_numpy()*sub.med_x.to_numpy()
    np.testing.assert_array_equal(F,corrected)
    sub['H']=raw;sub['F']=corrected
    sub['H64']=[float(h.ravel()[np.argpartition(h.ravel(),-K)[-K:]].mean(dtype='d')) for h in H]
    assert (sub.H64>=sub.B64).all() and (sub.H64<=sub.B64+sub.cap+1.e-9).all()
    res.append(sub)
    maps.append(digest(H))
    print('verified readout',t,len(F),maps[-1],flush=True)
 allrows=pd.concat(res,ignore_index=True)
 assert np.isfinite(allrows.select_dtypes(include='number')).all().all()
 dest=results/f'{c}.csv.gz'
 allrows.to_csv(dest,index=False,float_format='%.17g')
 cert=dict(product=c,n=len(allrows),sha=sha(dest),map_sha256=maps,source=sha(Path(__file__)),manifest=sha(m.E/'dataset/manifest.json'),inputs=sha(m.E/'dataset/selected.sha256'),completed=time.time_ns())
 (out/'score_seal.json').write_text(json.dumps(cert,indent=2)+'\n')
 print('ready',dest,cert['sha'],flush=True)
if __name__=='__main__':run(sys.argv[1])
