"""One fixed cached normal reference, query batch size 1. CPU timing after warm-up."""
from diverse import *
import csv,platform
def run(x,t,i,mode):
    q=x[5+i]
    d=np.maximum(0,1-q@q.T)
    d[near]=np.inf
    ref=four(np.maximum(0,1-q@x[t].T))
    pool=four(d)
    def mix(a):return four(np.column_stack([ref,a])).mean(1)
    w=mix(pool)
    if mode=='Pool4':return [w]
    return [w,ref.mean(1),mix(diverse(d,near))]
def measure():
    rows=[]
    for c in sources:
        r=sources[c]
        layers=[np.load(r/f/(c+'.npy'),mmap_mode='r') for f in ('cpu','late')]
        k=json.loads((r/'layers/context.json').read_text())[c]['scale'][0]
        old=np.load(dest/(c+'.npy'),mmap_mode='r')
        for i in range(8):
            for x in layers:float(x[5+i].sum())
            for mode in (['Pool4','Diverse'] if i%2==0 else ['Diverse','Pool4']):
                start=time.perf_counter()
                m,l=[run(x,0,i,mode) for x in layers]
                y=[(a+k*b)*.5 for a,b in zip(m,l)]
                elapsed=1000*(time.perf_counter()-start)
                for a,j in zip(y,[1,0,2]):np.testing.assert_allclose(a,old[0,j,i],atol=4.e-6)
                if i>=2:rows.append(dict(product=c,i=i,mode=mode,ms=elapsed))
    with (root/'analysis/cpu_latency.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(platform.processor(),np.__version__)
    for mode in ('Pool4','Diverse'):
        v=[r['ms'] for r in rows if r['mode']==mode]
        print(mode,len(v),'median_ms',round(np.median(v),3),'p90_ms',round(np.quantile(v,.9),3))
if __name__=='__main__':measure()
