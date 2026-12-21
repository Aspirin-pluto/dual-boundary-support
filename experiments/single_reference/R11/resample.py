"""Paired stratified bootstrap over images. Reference repeats share the same draws."""
from pathlib import Path as P
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import numpy as np,pandas as pd
os.chdir(P(__file__).resolve().parent)
def run(folder,n=10000):
    rng=np.random.default_rng(27122026)
    rows=[]
    cats=(folder/'COHORT.txt').read_text().split()
    scores=['SmallBoth','Free','Guard','SmallRef','EarlyRef','LateRef']
    all_draws=[]
    actual=[]
    def save(c,d,point):
        for i,b in enumerate(scores[1:],1):
            diff=d[:,0]-d[:,i]
            for k,m in enumerate(['image','worst']):
                a=diff[:,k]
                lo,hi=np.quantile(a,[.025,.975])
                rows.append(dict(product=c,baseline=b,measure=m,delta=point[0,k]-point[i,k],
                      low=lo,high=hi,n=n))
    for c in cats:
        p=pd.read_csv(folder/'fusion'/(c+'.images.csv'),float_precision='round_trip')
        p=p.pivot(index=['ref','i','bad'],columns='arm',values='top').sort_index()
        x=p[scores].to_numpy().reshape(5,64,-1).transpose(2,0,1)
        y=p.index.get_level_values('bad').to_numpy().reshape(5,64).astype(bool)
        assert (y==y[0]).all()
        y=y[0]
        margin=x[:,:,y,None]-x[:,:,None,~y]
        w=(margin>0)+.5*(margin==0)
        def draw(k):
            return rng.multinomial(k,np.full(k,1/k),size=n).astype('d')/k
        bad=draw(int(y.sum()));good=draw(int((~y).sum()))
        z=np.einsum('nb,arbk,nk->nar',bad,w,good,optimize=True)*100
        current=w.mean((2,3))*100
        d=np.stack((z.mean(2),z.min(2)),axis=-1)
        ref=np.stack((current.mean(1),current.min(1)),axis=-1)
        all_draws.append(d);actual.append(ref)
        save(c,d,ref)
    save('Macro',np.mean(all_draws,axis=0),np.mean(actual,axis=0))
    result=pd.DataFrame(rows)
    result.to_csv(folder/'analysis/query_bootstrap.csv',index=False)
    print(folder,result[result['product'].eq('Macro')].round(3).to_string(index=False))
if __name__=='__main__':
    for folder in (P('.'),P('confirm')):run(folder)
