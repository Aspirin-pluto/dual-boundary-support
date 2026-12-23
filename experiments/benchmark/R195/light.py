"""Read only the anonymous split. One CPU detector path, identical R191 channels."""
from pathlib import Path as P
import os,sys,json,hashlib,time
root=P(__file__).resolve().parents[2];job=P(sys.argv[1]).resolve()
os.environ.update(MKL_THREADING_LAYER='SEQUENTIAL',CUDA_VISIBLE_DEVICES='')
sys.path.append(str(root/'single_reference/R11'))
import spatial as fr,small_cpu as orig
from spatial import np,four,same
os.chdir(job)
source=P('inputs/impeller')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(source/'selected.sha256')==json.loads(P('groups.json').read_bytes())['impeller']
files=[]
for ln in (source/'selected.sha256').read_text().splitlines():
    h,f=ln.split()
    assert sha(source/f)==h
    files.append(source/f)
n=len(files)-5
start=time.monotonic()
print(job.name,'CPU-S',n,flush=True)
def enc(files,bl):
    return np.concatenate([orig.model(files[j:j+3],bl) for j in range(0,len(files),3)])
layers=[(4,8),(8,12)]
a,b=refs=[enc(files[:5],bl) for bl in layers]
coef=np.array([np.median(four(same(q)).mean(1))/max(1.e-7,np.median(four(same(r)).mean(1))) for q,r in zip(a,b)])
z=np.empty((5,3,n,1024),'f')
for lo in range(0,n,12):
    for level,bl in enumerate(layers):
        x=np.concatenate([refs[level],enc(files[5+lo:5+lo+12],bl)])
        for i in range(len(x)-5):
            gain=coef if level else np.ones(5)
            block=gain[:,None]*fr.replay(x,i)
            local=four(same(x[i+5]))
            for t in range(5):
                direct=four(np.maximum(0,1-x[i+5]@x[t].T))
                v=np.stack([direct.mean(1),four(np.column_stack([direct,local])).mean(1),block[t]])
                if level:
                    v[:2]*=gain[t];z[t,:,lo+i]+=.5*v
                else:z[t,:,lo+i]=.5*v
            if i==0 and lo==0 and level==0:check=fr.layer(x,i,True)
            if i==0 and lo==0 and level:
                expected=.5*(check+coef[:,None,None]*fr.layer(x,i,True))
                np.testing.assert_allclose(expected[:,[0,1,3]],z[:,:,0],rtol=0,atol=1.e-6)
    print(job.name,'CPU-S',min(n,lo+12),'/',n,round(time.monotonic()-start,1),'s',flush=True)
assert np.isfinite(z).all()
np.save('light.tmp.npy',z);P('light.tmp.npy').replace('light.npy')
P('light.done').write_text(sha(P('light.npy')))
