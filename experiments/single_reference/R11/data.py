from pathlib import Path as P
import os,io,csv,json,base64,zlib,hashlib,subprocess,time,sys,tarfile
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
from PIL import Image
from acquire import get
def sha(x):return hashlib.sha256(x).hexdigest()
def order(x):return sha(('R11-core/1/'+x).encode())
def choose(c,pools):
    ref,good,bad=[sorted(pool,key=order) for pool in pools]
    ng=min(32,len(good))
    assert len(ref)>=5 and ng>=10 and len(bad)>=64-ng,(c,len(ref),len(good),len(bad))
    sel=ref[:5]+sorted(good[:ng]+bad[:64-ng],key=lambda x:order('query/'+x))
    assert len(set(sel))==69
    return sel
def save(c,sel,labels,read,mask):
    d=P('inputs')/c/'images';d.mkdir(parents=True,exist_ok=True)
    g=P('truth')/c;g.mkdir(parents=True,exist_ok=True)
    rows=[];hashes=[];checks=[]
    for i,f in enumerate(sel):
        raw=read(f)
        im=Image.open(io.BytesIO(raw)).convert('RGB')
        h=sha(im.tobytes());hashes.append(h)
        nm=('support_%03d.JPG'%i if i<5 else 'test_%03d.JPG'%(i-5))
        (d/nm).write_bytes(raw)
        checks.append(f'{sha(raw)}  images/{nm}\n')
        row=dict(index=i,source=f,sha256=sha(raw),rgb=h,shape=im.size,bad=int(f in labels))
        if f in labels:
            a=mask(f)
            if a.ndim==3:a=a.max(-1)
            assert a.shape==im.size[::-1] and a.any(),(c,f,im.size,a.shape)
            Image.fromarray((a>0).astype('uint8')*255).save(g/f'{i-5}.png')
            row['mask_sha256']=sha((g/f'{i-5}.png').read_bytes())
        rows.append(row)
    assert len(set(hashes))==len(hashes),(c,'duplicate RGB')
    (g/'index.json').write_text(json.dumps(rows,indent=1))
    (d.parent/'selected.sha256').write_bytes(''.join(checks).encode())
    (d.parent/'verified').write_bytes((sha(''.join(checks).encode())+'  selected.sha256\n').encode())
    print('PASS',c,len(rows),sum(x['bad'] for x in rows),flush=True)
ad2='https://huggingface.co/datasets/pjramg/MVTecAD2_FO/resolve/9a6d209dc83082a4ab0761c4792de957f56b053f/'
ad='https://huggingface.co/datasets/foersben/mvtec-ad/resolve/c75b39616f84db43677bcc8228caaafaf5096d7f/'
def download(base,files):
    def one(f):
        dest=P('raw')/f;dest.parent.mkdir(exist_ok=True,parents=True)
        if dest.exists():return
        tmp=str(dest)+'.part'
        sp=subprocess.run(['curl','-fsSL','--proto','=https','--connect-timeout','15','--max-time','120','--retry','3','-o',tmp,base+f])
        if sp.returncode: raise ValueError(f)
        Image.open(tmp).verify()
        P(tmp).replace(dest)
    with ThreadPoolExecutor(5) as ex:
        work={ex.submit(one,f):f for f in files}; errors=[]
        while work:
            for fut in list(work):
                if fut.done():
                    f=work.pop(fut)
                    if fut.exception():errors.append(f);print('FAILED',f)
            mb=sum(x.stat().st_size for x in P('raw').rglob('*') if x.is_file())/1e6
            print(f'{len(files)-len(work)}/{len(files)} files | total cache {mb:.1f} MB | errors {len(errors)}',flush=True)
            if work:time.sleep(2)
        if errors:raise ValueError(errors)
def mv():
    samples=json.loads(P('ad2meta.json').read_bytes())['samples']
    def read(f):return (P('raw')/f).read_bytes()
    for c in ['rice','can','fruit_jelly','sheet_metal','transistor']:
        if (P('inputs')/c/'verified').exists():continue
        if c!='transistor':
            db={x['filepath']:x for x in samples if x['category_label']['label']==c}
            a,b,d=[[f for f,x in db.items() if x['folder_type']==k and x['defect_label']['label']==v] for k,v in [('train','good'),('test_public','good'),('test_public','bad')]]
            def mask(f):
                raw=db[f]['segmentation']['mask']['$binary']['base64']
                return np.load(io.BytesIO(zlib.decompress(base64.b64decode(raw))),allow_pickle=False)
            sel=choose(c,[a,b,d]);print(c,'69 images');download(ad2,sel)
        else:
            get('https://huggingface.co/api/datasets/foersben/mvtec-ad/revision/c75b39616f84db43677bcc8228caaafaf5096d7f','transistor.json')
            files=[x['rfilename'] for x in json.loads(P('transistor.json').read_bytes())['siblings'] if x['rfilename'].startswith('transistor/')]
            a=[f for f in files if '/train/good/' in f];b=[f for f in files if '/test/good/' in f];d=[f for f in files if '/test/' in f and f not in b]
            def gt(f):return f.replace('/test/','/ground_truth/').replace('.png','_mask.png')
            def mask(f):return np.array(Image.open(io.BytesIO(read(gt(f)))))
            sel=choose(c,[a,b,d]);download(ad,sel+[gt(f) for f in sel if f in d])
        save(c,sel,set(d),read,mask)
if __name__=='__main__':mv()
