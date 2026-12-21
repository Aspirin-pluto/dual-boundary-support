"""Extract frozen whole-image and four-phase DINOv2-S/14-reg inputs in manifest order."""
from pathlib import Path
import hashlib, json, os, sys, time, platform
import numpy as np
import cv2, openvino
import tokens, phase, spec, core, pair, cover, appearance
from inputs import save

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    model='model/s.safetensors'
    assert sha(model)=='78e7f952c5af83cf6da38f08ff52b062bbe00c1adf39c4c7e0361969f27abae7'
    net = tokens.network(n=32,layers=8,threads=2,precision='f32')
    if '--smoke' in sys.argv:
        test=np.zeros((1,3,448,448),'f')
        a=net([test])[0][0,5:]
        assert a.shape==(1024,384) and np.isfinite(a).all()
        print('OpenVINO smoke test',a.shape,float(a.std()))
        return
    directory=Path('../dataset'); man=directory/'manifest.json'
    if '--wait' in sys.argv:
        while not man.is_file():time.sleep(3)
    spec12=json.loads(man.read_text());cat=spec12['category']
    refs=spec12['support'];n=len(refs);assert n==5
    paths=[directory/x for x in refs+[r['file'] for r in spec12['test']]]
    assert all(x.is_file() for x in paths) and len(paths)==len(set(paths))
    N=len(paths)
    print('processing',cat,N,'RGB inputs')
    meta=dict(manifest_sha256=sha(man),weights=sha(model),python=platform.python_version(),numpy=np.__version__,
        cv2=cv2.__version__,openvino=openvino.__version__,support=n,queries=N-n)
    work=Path('work');out=Path('out')
    save(out/'color'/(cat+'_cross.npz'),v=np.stack([appearance.chroma(p) for p in paths[:n]]))
    z=np.lib.format.open_memmap(work/'tokens.npy',mode='w+',dtype='f2',shape=(N,1024,384))
    t=np.lib.format.open_memmap(work/'tiles.npy',mode='w+',dtype='f2',shape=(N,6,64,64))
    start=time.time()
    for i,p in enumerate(paths):
        z[i]=net([tokens.preprocess(p)])[0][0,5:]
        t[i]=phase.get(p,net)
        assert np.isfinite(z[i]).all() and np.isfinite(t[i]).all()
        if i%10==0 or i==N-1:print('tokens and tiles',i+1,N,round(time.time()-start,2))
    z.flush();t.flush();del t,net
    (work/'tiles.npy').replace(out/'tiles'/(cat+'.npy'))
    iv=core.copies(z)
    save(out/'evidence'/(cat+'.npz'),iv=iv)
    nn=[];cov=[]
    for k in range(n):
        r=spec.unit(z[k].astype('f'))
        cost=np.concatenate([pair.paired(spec.unit(z[i:i+4].astype('f')),r) for i in range(n,N,4)])
        nn.append(cost[:,0].copy());cov.append(cover.coverage(iv[n:],cost[:,1]))
        print('reference',k,'done')
    save(out/'evidence'/(cat+'_nn.npz'),nn=np.stack(nn))
    save(out/'evidence'/(cat+'_cover.npz'),value=np.stack(cov))
    checks={}
    for path in sorted(out.glob('*/*')):
        if path.suffix not in ('.npy','.npz'): continue
        if path.suffix=='.npz':
            with np.load(path) as f: arr=f[f.files[0]]
        else: arr=np.load(path)
        assert np.isfinite(arr).all()
        checks[str(path)]=dict(shape=list(arr.shape),dtype=str(arr.dtype),sha256=hashlib.sha256(arr.tobytes()).hexdigest())
    meta['outputs']=checks
    (out/'small_log.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps(meta,indent=2))
if __name__=='__main__':main()
