"""Rebuild the two previous ring caches from unlabelled inputs. Run from masked8."""
from pathlib import Path
import numpy as np,sys,json,os,time
from PIL import Image
ROOT=Path(__file__).resolve().parent
L=ROOT/'large';D=ROOT/'dataset'
sys.path.extend([str(L/'deps'),str(L/'etc')])
OUT=ROOT/'computed';OUT.mkdir(exist_ok=True)
manifest=json.loads((D/'manifest.json').read_text())
refs=[D/t for t in manifest['support']]
queries=[D/t['file'] for t in manifest['test']]
def project():
    # extract.py loads ../raw/model.safetensors on import
    cwd=Path.cwd();os.chdir(L/'cache')
    import importlib.util
    spec=importlib.util.spec_from_file_location('orig5',ROOT.parent/'trusted5/code/extract.py')
    x=importlib.util.module_from_spec(spec);spec.loader.exec_module(x)
    os.chdir(cwd)
    a=[x.proj(p) for p in refs];b=[x.mean(v) for v in a]
    cal=np.stack([x.features(t,m,t,m,True)[0] for t,m in zip(a,b)])
    info=np.empty((len(refs),len(queries),1,900),'f')
    for j,p in enumerate(queries):
        q=x.proj(p);qm=x.mean(q)
        for t,(r,rm) in enumerate(zip(a,b)):
            info[t,j,0]=x.features(q,qm,r,rm)[0][0]
        if j%25==0:print('reference comparison',j,flush=True)
    assert np.isfinite(info).all() and np.isfinite(cal).all()
    np.savez_compressed(OUT/'contexts.npz',cal=cal,info=info,valid=x.interior)
def selfmatch():
    from ring import evidence
    xt=np.load(L/'cache/test.npy',mmap_mode='r')
    px=np.load(L/'cache/proj.npy',mmap_mode='r')
    assert len(xt)==len(px)==len(queries)
    rows=[]
    for i in range(len(xt)):
        a=xt[i].reshape(1024,1024)
        b=evidence(a,px[i].reshape(1024,1024))
        rows.append({k:(b[k][:,:1] if k.startswith('1') else b[k]) for k in ['baseline','nearest','1cost','1index']})
    np.savez_compressed(OUT/'self.npz',**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
def ground():
    from native_tools import component_cells
    import cv2
    shapes=[];cells=[];masses=[];counts=[];truth=[]
    for j,q in enumerate(manifest['test']):
        with Image.open(queries[j]) as im: w,h=im.size
        shapes.append((h,w));truth.append(int(q['bad']))
        if q['bad']:
            gt=np.asarray(Image.open(D/q['mask']))>0
            assert gt.shape==(h,w) and gt.any()
            pos,mass,n=component_cells(gt,448,j*448*448)
            cells.append(pos);masses.append(mass);counts.append(n)
    np.savez_compressed(OUT/'geometry.npz',shape=shapes,truth=truth,positions=np.concatenate(cells),
            mass=np.concatenate(masses),boundaries=np.r_[0,np.cumsum(np.concatenate(counts))])
if __name__=='__main__':
    for op in sys.argv[1:]:dict(project=project,ground=ground,selfmatch=selfmatch)[op]()
