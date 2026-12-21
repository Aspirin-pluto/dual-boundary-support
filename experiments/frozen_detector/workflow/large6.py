"""Generic product, exact original preprocessing and feature batches with disjoint mapped destinations."""
from pathlib import Path
exec((Path(__file__).resolve().parent/'cache_base.py').read_text(),globals())
cat=cats[0]
cache=P/'runs'/cat/'large/cache'
scratch=Path(os.environ.get('R6_TMP','/dev/shm'))/('r12fresh_'+cat)
scratch.mkdir(exist_ok=True)
n=len(queries[cat])
keys=[0,-1,1,2,3,4]
def stub(i):return str(i) if i>=0 else 'test'
def tmp(i):
    return (cache if i=='proj' and os.getenv('R9_PROJECT_TMPFS','0')!='1' else scratch)/('proj.build' if i=='proj' else stub(i)+'.build')
def ready(i):return cache/(('proj' if i=='proj' else stub(i))+'.npy')
def create(i):
    if i=='proj':shape=(n,1024,1024)
    else:shape=(n if i<0 else 31,32,32,1024)
    np.lib.format.open_memmap(tmp(i),mode='w+',shape=shape,dtype='f')
def commit(i):
    f=tmp(i)
    final=f.with_suffix('.npy')
    f.replace(final)
    if final!=ready(i):
        if ready(i).is_symlink() and not ready(i).exists():ready(i).unlink()
        ready(i).symlink_to(final)
    log('Ready',ready(i))
@torch.inference_mode()
def work(t):
    i,j=t
    if i<0:
        images=[loadimage(p) for p in queries[cat][j:j+2]]
        out=np.load(tmp('proj'),mmap_mode='r+')
        xx=tok(images,out[j:j+2])
    else:
        im=loadimage(refs[cat][i])
        images=[rotate(im,angles[k-1]) if k else im for k in range(j,min(31,j+2))]
        xx=tok(images)
    a=np.load(tmp(i),mmap_mode='r+')
    a[j:j+2]=xx
    return t
@torch.inference_mode()
def main():
    global model,proc
    path=large/'raw'
    for f,h in files.items():assert sha(path/f)==h
    sig=dict(protocol='Lreg13_7-13_slow448_v1',weights=files['model.safetensors'],angles=sha(large/'angles.json'),
             torch=torch.__version__,torchvision=torchvision.__version__,transformers=transformers.__version__,
             references=[sha(p) for p in refs[cat]],queries=[sha(p) for p in queries[cat]])
    assert not set(sig['references']).intersection(sig['queries'])
    info=cache/'software.json'
    if info.exists():assert json.loads(info.read_text())['inputs']==sig
    proc=AutoImageProcessor.from_pretrained(path,local_files_only=True,use_fast=False)
    model=AutoModel.from_pretrained(path,local_files_only=True,attn_implementation='sdpa').eval()
    assert model.config.num_hidden_layers==24 and model.config.num_register_tokens==4
    checks=[loadimage(refs[cat][0]),loadimage(queries[cat][0])]
    original=[tok([im]) for im in checks]
    model.encoder.layer=model.encoder.layer[:13]
    max_diff=[float(np.max(np.abs(orig-tok([im])))) for im,orig in zip(checks,original)]
    assert max(max_diff)<1e-5,max_diff
    del checks,original
    info.write_text(json.dumps(dict(inputs=sig,prefix_difference=max_diff,threads=1),indent=2)+'\n')
    log('Prefix comparison',max_diff)
    gc.collect()
    left={};plan=[]
    for i in keys:
        if ready(i).is_file():continue
        create(i)
        if i==-1:create('proj')
        ts=[(i,j) for j in range(0,n if i==-1 else 31,2)]
        left[i]=len(ts);plan.extend(ts)
    log('begin',len(plan),'batches')
    with mp.get_context('fork').Pool(int(sys.argv[2])) as pool:
        for k,t in enumerate(pool.imap_unordered(work,plan,chunksize=1)):
            i,j=t;left[i]-=1
            if left[i]==0:
                if i==-1:commit('proj')
                commit(i)
            if k%5==0: log('finished batch',k+1,'of',len(plan),t)
    log('done')
if __name__=='__main__':main()
