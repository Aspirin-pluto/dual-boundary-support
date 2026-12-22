"""Frozen R48 lookup plus a separate spatial rank-transport experiment."""
import numpy as np,torch,os,json,hashlib,sys,cv2
from pathlib import Path
from torch.nn.functional import normalize
def controls(q,r,side=48):
    dev=q.device;n=side**2;pos=torch.arange(n,device=dev)
    rr=pos//side;cc=pos%side
    near=((rr-rr[:,None]).abs()<=3)&((cc-cc[:,None]).abs()<=3)
    f=(rr//(side//2))*2+cc//(side//2)
    g=f.argsort(stable=True).reshape(4,-1)
    top=(q@r.T).topk(4,dim=-1).values
    direct=(1-top).clamp_min(0)
    b=direct.mean(-1)
    d=(1-q@q.transpose(-2,-1)).clamp_min(0).masked_fill(near,torch.inf)
    def mix(local):
        values=torch.cat([direct,local.topk(4,largest=False).values],-1)
        return values.topk(4,largest=False).values.mean(-1)
    v=b[:,g].sort(-1).values;half=v.shape[-1]//2
    med=.5*(v[...,half-1]+v[...,half])
    ids=(torch.arange(4,device=dev)[:,None]+torch.arange(1,4,device=dev))%4
    floor=b-med[:,ids].median(-1).values[:,f]
    w=mix(d);z=mix(torch.maximum(d,floor[:,None]))
    assert (z<=b+1e-6).all() and (w<=z+1e-6).all()
    return torch.stack((direct[...,0],b,w,z),1)

from transport import move
def render(z):
    out=np.empty((64,448,448),dtype='f')
    for a,b in zip(z,out):
        up=cv2.resize(a,(448,448),interpolation=cv2.INTER_LINEAR)
        cv2.GaussianBlur(up,(3,3),4.,dst=b)
    return out
def variants(q,ref,base,free,layers,seed,t,bias,sw):
    root=Path(os.environ['R61']);c=sys.argv[1]
    info=json.loads((root/'sources.json').read_bytes())[c]
    cache=Path.home()/'kdd_r48_dbbb51949e4e'/'out'/c/'cache'
    def load(name,sha):
        p=cache/(name+'.npy')
        with p.open('rb') as fp:assert hashlib.file_digest(fp,'sha256').hexdigest()==sha
        return np.load(p,mmap_mode='r',allow_pickle=False)
    def unit(arr):
        return normalize(torch.tensor(np.asarray(arr),dtype=torch.float32,device=free.device),dim=-1)
    r=unit(load(str(t),info['refs'][t])).view(-1,1536)
    test=load('test',info['queries'])
    z=np.concatenate([controls(unit(test[j:j+2]).reshape(-1,2304,1536),r)[:,3].cpu().numpy() for j in range(0,64,2)])
    g=render(z.reshape(64,48,48))
    def digest(arr):return hashlib.sha256(np.ascontiguousarray(arr)).hexdigest()
    assert digest(g)==info['maps'][t],c
    w,b=layers[0],layers[3]
    h=free+(base-free).clamp_min(0)*((layers[5]-w)/(b-w).clamp_min(1.e-7)).clamp(0,1)
    assert digest(h.cpu().numpy())==info['primary'][t]
    def scores(z):
        return np.array([float(v[np.argpartition(v,-2007)[-2007:]].mean()) for v in z.reshape(64,-1)])
    def rank(x):return np.sqrt(np.maximum(0,scores(x.cpu().numpy())-bias)*sw)
    gs=scores(g);bs=rank(h)
    yield 'GiantBlock',g,gs
    yield 'Separate',g,bs
    yield 'SimpleBoth',g,np.sqrt(gs*bs)
    maps,used=move(h,torch.from_numpy(g).to(free.device),seed)
    print('R61 reverse fallback',c,t,int(used.sum()),flush=True)
    target=rank(maps['RankTransport'])
    for k,a in maps.items():
        sc=bs if k=='RankOnly' else target if k in ['RankTransport','UniformLoss','ShuffleLoss'] else rank(a)
        yield k,a,sc
