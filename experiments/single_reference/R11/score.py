"""No labels, masks or query-set statistics. Render with the frozen R12 renderer."""
from pathlib import Path as P
import os,sys,hashlib,json
import numpy as np
from forward import runmod,material
from reuse import restore,render,dense
from frozen12 import score_one
from main5 import compete
from trust import take
root=P(os.environ['A'])
sys.path.insert(0,str(root/'src'))
from subspacead.post_process.scoring import post_process_map,aggregate_image_score
c=sys.argv[1]
m=runmod(c)
out=root/'records'/c
out.mkdir(exist_ok=True)
assert not (out/'sealed.json').exists()
assert all(set(x)=={'file'} for x in m.INVENTORY['test'])
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def witness(dist,donor,radius):
    # For each edge, find one location in the normal image explaining both ends.
    # Leave the central 5x5 out when calibrating the normal recurrence radius.
    codes=donor.reshape(64,-1)
    assert codes.min()>=0 and codes.max()<1024
    pair=np.stack([np.minimum.reduce(np.maximum(x,x[idx]),axis=1) for x,idx in zip(dist,codes)]).astype('f')
    donor_only=np.stack([x.min(1)[idx] for x,idx in zip(dist,codes)]).astype('f')
    return [np.minimum(1.,radius/np.maximum(z,1e-7)).reshape(64,32,32)**2 for z in (pair,donor_only)]
def top(a,k):
    y=a.ravel();return float(y[np.argpartition(y,-k)[-k:]].mean())
def digest(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
guard={}
for t,H,s,q1,q3 in m.predict():
    guard[t]=(digest(H),s.copy())
del H
receipt={}
for t,_,x,T,price,parts,q1,q3,pack in material(c,m):
    b,xx,tt,o,q,r=pack
    cost,j,g,v,u,*rest=b
    sub=np.load(m.E/'large/cache'/f'aux{t}.npz')
    free=np.minimum(T,np.minimum(v,u))
    donor=np.where(u<v,g,j)
    pair,single=witness(sub['dist'],donor,float(sub['radius']))
    assert np.all(free<=x+1.e-4) and np.all(x<=T+1.e-4)
    # Restore a protected gap when the reference cannot support borrowing.
    gated=T-(T-free)*pair
    mass=(T-gated).sum((1,2),keepdims=True,dtype='d')
    total=(T-free).sum((1,2),keepdims=True,dtype='d')
    scale=np.divide(mass,total,out=np.zeros_like(mass),where=total>0)
    equal=(T-(T-free)*scale).astype('f')
    assert np.max(np.abs((equal-gated).sum((1,2),dtype='d')))<.001
    # Guard keeps its own original rule. Relax only on witnessed edges.
    arms={'Guard':x,'Base':T,'Free':free,'Open':compete(*b)[2],
          'Witness':gated,'EqualMass':equal,'DonorOnly':T-(T-free)*single,
          'Release':x-(x-free)*pair,'SubspaceAD':sub['pca'],'CosineNN':sub['nn']}
    cal=m.build(c)[1]['cal'][t,0]
    for arm,z in arms.items():
        z=z.astype('f')
        if arm in ('SubspaceAD','CosineNN'):
            H=np.stack([post_process_map(a,448) for a in z])
        else:
            first,H=restore(b,z,T,o,q,r,*parts[0])
            for field in parts[1:]:
                render(first,H,dense(T),dense(z),price,*field)
            del first
        assert H.shape==(64,448,448) and np.isfinite(H).all()
        raw=np.array([top(a,2007) for a in H])
        med=np.quantile(z,.5,axis=(1,2))
        active=float(q3<=2*q1)
        deflt=raw-med*active
        if arm=='Guard':
            assert digest(H)==guard[t][0]
            np.testing.assert_array_equal(deflt,guard[t][1])
        if arm in ('SubspaceAD','CosineNN'):
            deflt=np.array([aggregate_image_score(a,'mtop1p') for a in H])
        small=np.array([top(a,201) for a in H])
        # Local background contrast: top tail minus robust local annulus, averaged
        # at the exact same positions as the top-1% score. No choice from labels.
        import cv2
        def contrast(a):
            idx=np.argpartition(a.ravel(),-2007)[-2007:]
            outer=cv2.boxFilter(a,-1,(85,85),normalize=False)
            inner=cv2.boxFilter(a,-1,(29,29),normalize=False)
            ann=(outer-inner)/(85**2-29**2)
            return float(np.mean((a-ann).ravel()[idx]))
        local=np.array([contrast(a) for a in H])
        scores=dict(default=deflt,raw=raw,always=raw-med,small=small-med*active,
                    annulus=local,dual=.5*(deflt+local))
        name=f'{t}_{arm}'
        np.save(out/(name+'.npy'),H)
        np.savez(out/(name+'.npz'),**scores)
        receipt[name]=dict(heat=digest(H),score=sha(out/(name+'.npz')),gate=int(active))
        del H
    print(c,t,'PASS exact Guard parity and controls',flush=True)
assert len(receipt)==50
(out/'sealed.tmp').write_text(json.dumps(receipt,sort_keys=True))
(out/'sealed.tmp').replace(out/'sealed.json')
