"""Cheap falsification on R11 DINOv2-L patch distances, not full renderer."""
import os
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='')
from pathlib import Path as P
import json,hashlib,sys,time,csv,numpy as np
os.chdir(P(__file__).resolve().parent)
from rules import outputs
r=P('../R11')
def sha(p):
    with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
if __name__=='__main__':
    folder=P('pilot');folder.mkdir(exist_ok=True)
    info={}
    for c in (r/'COHORT.txt').read_text().split():
        def grids(m):
            src=r/m/(c+'.context.npy')
            d=json.loads((r/m/'context.json').read_text())[c]
            assert sha(src)==d['maps']
            return dict(zip(d['arms'],np.load(src).swapaxes(0,1)))
        a=grids('large');b=grids('layers')
        # Pilot has no large donor identity. Test edge interventions on actual edges remotely.
        ts=[]
        for i in range(5):
            base=a['NNv1'][i];f=a['Borrowv1'][i]
            out=outputs(base,f,b['Average'][i],b['Mid'][i],b['Late'][i],b['SeparateNN4'][i],np.broadcast_to(np.arange(1024),base.shape))
            arms={'NN':base,'Borrow':f,'Pool4':a['Pool4v1'][i],**{k:v for k,v in out.items() if k not in ('BothEnds','FakeDonor','EdgeMass')}}
            ts.append(list(arms.values()))
        dst=folder/(c+'.npy')
        np.save(dst,np.array(ts,'f'))
        info[c]=dict(sha=sha(dst),arms=list(arms))
    (folder/'sealed.json').write_text(json.dumps(info,indent=1))
    print('Pilot predictions sealed',flush=True)
    sys.path.insert(0,str(r.resolve()))
    import native_cpu as ev
    os.chdir(P(__file__).resolve().parent)
    from PIL import Image
    from sklearn.metrics import average_precision_score
    for c,spec in info.items():
        gt=r/'truth'/c
        data=json.loads((gt/'index.json').read_text())[5:]
        y=np.array([x['bad'] for x in data],bool)
        shapes=[];pos=[];weights=[];counts=[]
        for i,row in enumerate(data):
            shapes.append(row['shape'][::-1])
            if y[i]:
                assert sha(gt/f'{i}.png')==row['mask_sha256']
                j,w,n=ev.component_cells(np.asarray(Image.open(gt/f'{i}.png'))>0,448,i*448**2)
                pos.append(j);weights.append(w);counts.append(n)
        ii=np.concatenate(pos);mm=np.concatenate(weights)
        geo=(ev.background(shapes,448,ii,mm),ii,mm,np.r_[0,np.cumsum(np.concatenate(counts))])
        rows=[]
        assert sha(folder/(c+'.npy'))==spec['sha']
        for t,maps in enumerate(np.load(folder/(c+'.npy'))):
            for name,z in zip(spec['arms'],maps):
                h=ev.score448(z.reshape(-1,32,32))
                top=np.partition(h.reshape(64,-1),-2007,axis=1)[:,-2007:].mean(1)
                rows.append(dict(product=c,ref=t,arm=name,auc=ev.auc(y,top),ap=100*average_precision_score(y,top),
                            pro=ev.native_pro(h,*geo),normal=top[~y].mean(),fg=np.average(h[ii],weights=mm)))
        ev.write(folder/(c+'.csv'),rows)
        print(time.strftime('%T') if os.name!='nt' else time.strftime('%H:%M:%S'),c,'OK',flush=True)
