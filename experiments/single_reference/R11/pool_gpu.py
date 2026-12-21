"""Carry back only top-4 distances from the cached DINOv2-L tokens, no labels."""
from pathlib import Path as P
import sys,os,subprocess,zipfile,hashlib,shutil
from concurrent.futures import ThreadPoolExecutor
from gpu_select import idle
out=P('neighbors')
out.mkdir(exist_ok=True)

def collect(c):
    import numpy as np,torch
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(1)
    cache=P('run/work/transfer27/runs')/c/'large/cache'
    def unit(name):
        x=np.load(cache/(name+'.npy')).reshape(-1,1024,1024)
        return torch.nn.functional.normalize(torch.from_numpy(x).cuda(),dim=-1)
    def first(d):
        return d.topk(4,dim=-1,largest=False,sorted=True).values.clamp_min(0).cpu().numpy()
    q=unit('test')
    k=torch.arange(1024,device='cuda')
    near=torch.maximum((k[:,None]//32-k//32).abs(),(k[:,None]%32-k%32).abs())<=2
    other=first((1-q@q.transpose(1,2)).masked_fill(near,float('inf')))
    data=dict(other=other)
    for t in range(5):
        bank=unit(str(t)).flatten(0,1)
        one=first(1-q@bank[:1024].T)
        full=torch.cat([torch.topk(1-x@bank.T,4,dim=-1,largest=False,sorted=True).values for x in q])
        full=full.view(64,1024,4).clamp_min(0).cpu().numpy()
        np.testing.assert_allclose(full[:,:,0],np.load(cache/f'aux{t}.npz')['nn'].reshape(64,1024),atol=2e-6)
        assert (full<=one+3e-6).all()
        data['one'+str(t)]=one
        data['full'+str(t)]=full
    assert all(a.shape==(64,1024,4) and np.isfinite(a).all() for a in data.values())
    np.savez_compressed(out/(c+'.tmp.npz'),**data)
    (out/(c+'.tmp.npz')).replace(out/(c+'.npz'))
    print('NEIGHBORS verified',c,flush=True)

def job(c):
    if (out/(c+'.npz')).exists():return
    with idle(1800) as uid:
        subprocess.run([sys.executable,'-Bu',__file__,c],env=dict(os.environ,CUDA_VISIBLE_DEVICES=uid),check=True)

if __name__=='__main__':
    if len(sys.argv)>1:collect(sys.argv[1])
    else:
        cats=P('COHORT.txt').read_text().split()
        with ThreadPoolExecutor(3) as pool:list(pool.map(job,cats))
        shutil.copyfile('result.zip','combined.tmp')
        with zipfile.ZipFile('combined.tmp','a') as z:
            for c in cats:z.write(out/(c+'.npz'))
            for f in ['pool_gpu.py','score_fixed.sh','dispatch_fixed.py','run_fixed.sh']:z.write(f)
        P('combined.tmp').replace('combined.zip')
        print('NEIGHBORS complete',flush=True)
