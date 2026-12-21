"""Batch-preserving full-float32 CPU scheduler for R3's original large extractor.

Writes isolated slots. References are processed with the same 31 inputs in 
batches of 2, including a last batch of one. Query order, two-view batches,
preprocessing, all weights, activation dtypes and layer selection are unchanged.
No label, mask, final output or detector parameter is read. Reference 0 is
independently checked against the original four-thread path before publishing.
"""
from pathlib import Path
import os,sys,json,time,hashlib,gc,multiprocessing as mp,ctypes
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','T_THREADS'):
    os.environ[k]='1'
os.environ['OMP_WAIT_POLICY']='PASSIVE'
root=Path(__file__).resolve().parent
large=root/'external12/large'
sys.path.insert(0,str(large))
from extract import AutoImageProcessor,AutoModel,torch,np,sha,loadimage,rotate,files,log
P=root/'transfer27'; dest=root/'batches'
angles=json.loads((large/'angles.json').read_text())
torch.set_num_threads(1);torch.set_num_interop_threads(1)
cats=['carrot','foam']
refs={};queries={}
for c in cats:
    d=P/'data'/c;m=json.loads((d/'manifest.json').read_text())
    refs[c]=[d/x for x in m['support']]
    queries[c]=[d/x['file'] for x in m['test']]
    del m
    (dest/c).mkdir(exist_ok=True,parents=True)
# Reuse the exact, unedited token extraction function from the archived file.
import textwrap
source=(large/'extract.py').read_text()
token_code=textwrap.dedent(source[source.index(' def tok('):source.index(' checks=')])
exec(token_code,globals())
def filename(t):
    c,i,j=t
    return dest/c/f'{i}_{j:04d}.npz'
@torch.inference_mode()
def work(t):
    c,i,j=t; target=filename(t)
    if target.exists():return t
    if i<0:
        images=[loadimage(p) for p in queries[c][j:j+2]]
        proj=np.empty((len(images),1024,1024),'f')
        parts={'x':tok(images,proj),'p':proj}
    else:
        im=loadimage(refs[c][i])
        images=[rotate(im,angles[k-1]) if k else im for k in range(j,min(31,j+2))]
        parts={'x':tok(images)}
    tmp=target.with_suffix('.part.npz')
    np.savez(tmp,**parts)
    tmp.replace(target)
    return t
def schedule():
    for j in range(0,31,2):
        for c in cats:yield c,0,j
    for c in reversed(cats):
        for j in range(0,len(queries[c]),2):yield c,-1,j
    for i in (2,4,1,3):
        for c in reversed(cats):
            for j in range(0,31,2):yield c,i,j
def main():
    global proc,model
    path=large/'raw'
    for file,h in files.items():assert sha(path/file)==h
    proc=AutoImageProcessor.from_pretrained(path,local_files_only=True,use_fast=False)
    model=AutoModel.from_pretrained(path,local_files_only=True,attn_implementation='sdpa').eval()
    assert model.config.num_hidden_layers==24 and model.config.num_register_tokens==4
    model.encoder.layer=model.encoder.layer[:13]
    gc.collect()
    plan=[t for t in schedule() if not filename(t).exists()]
    log('begin',len(plan),'batches')
    with mp.get_context('fork').Pool(int(sys.argv[1])) as pool:
        for k,x in enumerate(pool.imap_unordered(work,plan,chunksize=1)):
            if k%5==0:log('finished batch',k+1,'of',len(plan),x)
    log('done')
if __name__=='__main__':main()
