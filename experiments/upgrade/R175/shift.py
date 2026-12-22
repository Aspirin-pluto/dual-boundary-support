"""Posthoc covariate check, using only unlabeled query and reference features."""
import match as m
from match import P,cfg,np,sha
import csv,sys
from concurrent.futures import ProcessPoolExecutor
def work(job):
    p,c=job
    m.verify(p,c)
    root=P('../R'+p)/'cache'
    x,y=[np.load(root/(c+'-'+key+'.npy'),mmap_mode='r') for key in ['cpu','late']]
    prev=P('../R'+('105b' if p=='62' else '106b'))/'light'/(c+'.npy')
    assert sha(prev)==cfg[p][c]['light']
    raw=np.load(prev,mmap_mode='r')
    rows=[]
    for t in range(5):
        path=P('grids')/f'{p}_{c}'/f'{t}_1.npy'
        assert sha(path)==m.read(path.with_suffix('.json'))['hash']
        z=np.load(path)
        for i in range(len(x)-5):
            j=np.stack([(q[i+5]@q[t].T).argmax(1) for q in [x,y]])
            pos=np.mean(j==m.I)
            close=np.mean(m.near[j,m.I])
            v=dict(panel=p,product=c,ref=t,i=i,identity=pos,near=close)
            for name,d in zip(['BB','Material','Shuffle','Uniform'],[raw[t],*z]):
                v[name+'_mean']=float(d[0,i].mean(dtype='d'))
                v[name+'_tail']=float(np.partition(d[0,i],-11)[-11:].mean(dtype='d'))
            rows.append(v)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows=[r for a in pool.map(work,[(p,c) for p in cfg for c in cfg[p]]) for r in a]
    assert len(rows)==5760
    with open('shift.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader();w.writerows(rows)
    print('Exposure proxy, pooled image-reference pairs, no labels',len(rows))
    print('identity, within two:',np.mean([r['identity'] for r in rows]),np.mean([r['near'] for r in rows]))
    for h in ('mean','tail'):
        print(h,{k:np.mean([r[k+'_'+h]/r['BB_'+h]-1 for r in rows])*100 for k in ['Material','Shuffle','Uniform']})
