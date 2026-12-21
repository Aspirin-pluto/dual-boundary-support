"""Second rendering of all five frozen maps from image evidence. Export only score sufficient statistics."""
from forward import *
from reuse import restore,render
def replay(c,dst):
    out=results/c
    seal=json.loads((out/'seal.json').read_text())
    check=json.loads((out/'score_seal.json').read_text())
    assert check['sha']==sha(results/(c+'.csv.gz'))
    assert seal['source']==sha(here/'forward.py')
    scores=pd.read_csv(results/(c+'.csv.gz'),float_precision='round_trip')
    m=runmod(c)
    top=[];cost=[];cal=[];allidx=[]
    model=m.build(c)
    for t,base,x,T,price,inputs,q1,q3,params in material(c,m):
        sub=scores[scores.ref==t].sort_values('view').reset_index(drop=True)
        b=seal['batches'][t]
        assert b['base_digest']==digest(base) and b['trace_digest']==sha(out/b['trace'])
        first,H=restore(*params,*inputs[0])
        t0=dense(T);x0=dense(x)
        for z,p,ids in inputs[1:]:render(first,H,t0,x0,price,z,p,ids)
        del first,t0,x0
        assert check['map_sha256'][t]==digest(H)
        assert (H>=base).all()
        z=H.reshape(len(H),-1)
        indices=np.stack([np.argpartition(row,-K)[-K:] for row in z])
        hi=np.take_along_axis(z,indices,axis=1)
        assert np.all(np.sort(hi,axis=1)==np.sort(z,axis=1)[:,-K:])
        assert np.array_equal(np.array([float(h.mean()) for h in hi]),sub.H.values)
        assert np.array_equal(np.array([float(np.quantile(v,.5)) for v in x]),sub.med_x.values)
        top.append(hi.copy());cost.append(x.copy());cal.append(model[1]['cal'][t,0].copy())
        allidx.append(indices.astype('i4'))
        print('verified map and score reduction',t,len(H),flush=True)
    dst.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dst,top=np.stack(top),indices=np.stack(allidx),cut=np.stack(cost),cal=np.stack(cal))
    print('verified second render SHA256',sha(dst),flush=True)
if __name__=='__main__':replay(sys.argv[1],Path(sys.argv[2]))
