"""Independent literal masks and truth table checks of production decisions, no study data."""
from core import *
from itertools import product
from random import Random
def test():
    rng=Random(119);counts={}
    for it in range(240):
        n=rng.randint(3,8)
        Z=[np.array([[rng.randint(-2,3) for i in range(n)] for j in range(5)],float) for _ in range(3)]
        h,m,b=Z
        if it%2:b=h.copy()
        w=PathModel(h,m,b)
        yy=np.array(list(product([0,1],repeat=n))[1:-1],dtype='i')
        truth=yy[rng.randrange(len(yy))];z=np.where([rng.choice([True,False,True]) for i in range(n)],truth,-1).astype('i1')
        Y=yy[(yy[:,z!=-1]==z[z!=-1]).all(axis=1)].T
        p=Y.sum(0)
        target=(w.B@Y).min(0)*50+p*(n-p)
        before=w.B@Y
        results={};D=bits((50*before<target).any(1))
        assert bits(mandatory(w.B,z))==D
        for key in ['all','select']:
            poss=go=False
            for j,o in enumerate(w.A):
                if key=='all':assert np.array_equal(o,exact_at(h,m,w.ts[j]))
                hs=o@Y
                for mask in ([31] if key=='all' else range(32)):
                    v=np.where(rows(mask)[:,None],hs,before)
                    ok=(v*50>=target).all(0)&(v>=before).all(0)
                    poss|=bool(ok.any())
                    if ok.all():go=True
            verdict,t,mask=w.decision(z,key)
            assert verdict==('GO' if go else 'ASK' if poss else 'STOP')
            if go:
                assert mask==(D if key=='select' else 31)
                V=np.where(rows(mask)[:,None],exact_at(h,m,t)@Y,before)
                assert (V*50>=target).all() and (V>=before).all()
            nm=key+'_'+verdict;counts[nm]=counts.get(nm,0)+1
    print('Exact mask and outcome test passed',counts)
if __name__=='__main__':test()
