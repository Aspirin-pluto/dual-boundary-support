"""Post-seal diagnosis only. Evaluate raw retrieval distance at native mask locations."""
from match import *
from PIL import Image
import csv
assert sha('predictions.csv')==read('seal.json')['frozen']['predictions.csv']
def table(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def masks(p,c):
    root=P('../R'+('105b' if p=='62' else '106b'))/'truth'/c
    assert sha(root/'index.json')==cfg[p][c]['meta']
    data=read(root/'index.json')[5:]
    y=[];weights=[]
    for i,r in enumerate(data):
        y.append(r['bad'])
        if r['bad']:
            f=root/f'{i}.png';assert sha(f)==r['mask_sha256']
            with Image.open(f) as im:a=np.asarray(im)>0
            h,w=a.shape;assert r['shape']==[w,h]
            u,v=np.nonzero(a)
            cell=((2*u+1)*32//(2*h))*32+(2*v+1)*32//(2*w)
            g=np.bincount(cell,minlength=1024)
            assert g.sum()>0
            weights.append(g/g.sum())
    return np.array(y,bool),np.stack(weights)
def tail(a):return np.partition(a,-11,axis=1)[:,-11:].mean(1,dtype='f8')
def analyze(a,y,w):
    q=a[y].astype('f8')
    fg=(q*w).sum(1)
    nn=tail(a[~y])
    # Pair the masked mean feature distance in a defect image with the average
    # of the highest 11 normal patch distances. Same product, same reference.
    diff=fg[:,None]-nn[None,:]
    return dict(mask_distance=fg.mean(),normal_top11=nn.mean(),
               margin=diff.mean(),win=100*np.mean((diff>0)+.5*(diff==0)),
               defect_top11=tail(a[y]).mean())
matches=read('score/matching.json')
rows=[];summary=[]
for p in cfg:
    for c in cfg[p]:
        y,w=masks(p,c)
        for t in range(5):
            files=[P('grids')/(p+'_'+c)/f'{t}_{s}.npy' for s in (0,1)]
            for f in files:assert sha(f)==matches[f.as_posix()]['hash']
            arrays=np.concatenate([np.load(f) for f in files],axis=0)
            for m,z in zip(ARMS,arrays):
                for a,level in zip(z,('direct','pool','block')):
                    rows.append(dict(panel=p,product=c,ref=t,method=m,level=level,**analyze(a,y,w)))
    for level in ['direct','pool','block']:
        for m in ARMS:
            vals=[r for r in rows if r['panel']==p and r['method']==m and r['level']==level]
            assert len(vals)==45
            row=dict(panel=p,method=m,level=level,**{f:np.mean([r[f] for r in vals]) for f in list(vals[0])[5:]})
            summary.append(row)
            if level!='pool':print(p,m,level,*[round(row[k],5) for k in ('mask_distance','normal_top11','margin','win')])
assert len(rows)==1080
P('analysis').mkdir(exist_ok=True)
table('analysis/distance_refs.csv',rows)
table('analysis/distance_summary.csv',summary)
