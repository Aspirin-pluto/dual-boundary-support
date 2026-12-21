"""Use only cached tokens and Free image scores, then compare to the frozen records."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
from pathlib import Path as P
from smallboth import SingleReference,Query,cv2,np
import csv,json,hashlib
os.chdir(P(__file__).resolve().parent)
cv2.setNumThreads(1)
for folder in (P('.'),P('confirm')):
    d={}
    p=folder/'fusion/frozen.csv'
    assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads((folder/'fusion/seal.json').read_text())['digest']
    with p.open() as f:
        for row in csv.DictReader(f):
            d[row['product'],int(row['ref']),int(row['i'])]=float(row['Free']),float(row['SmallBoth'])
    out=[]
    for c in (folder/'COHORT.txt').read_text().split():
        mid,late=[np.load(folder/f/(c+'.npy'),mmap_mode='r') for f in ('cpu','late')]
        refs=[SingleReference(mid[t],late[t]) for t in range(5)]
        got=np.empty((5,64))
        expected=np.empty((5,64))
        for i in range(64):
            q=Query(mid[5+i],late[5+i])
            for t,r in enumerate(refs):
                free,expected[t,i]=d[c,t,i]
                got[t,i]=r.score(q,free)
        np.testing.assert_allclose(got,expected,rtol=2e-6,atol=1e-6)
        assert np.array_equal(np.sign(got[:,:,None]-got[:,None,:]),np.sign(expected[:,:,None]-expected[:,None,:]))
        out.append(dict(product=c,n=got.size,max_abs_diff=float(np.abs(got-expected).max()),all_ranks_equal=True))
        print('PASS',c,out[-1]['max_abs_diff'],flush=True)
    (folder/'analysis/replay.json').write_text(json.dumps(out,indent=2))
