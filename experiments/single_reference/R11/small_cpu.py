"""Diagnostic backbone from the DINOv2-S branch. Local CPU only."""
import torch,torch.nn.functional as F,numpy as np
from pathlib import Path as P
from PIL import Image
import os,json,hashlib,time
os.chdir(P(__file__).resolve().parent)
torch.set_num_threads(6);torch.set_num_interop_threads(1)
def load():
    p=P('../../weights/s.safetensors' if P.cwd().name=='confirm' else '../weights/s.safetensors')
    assert hashlib.sha256(p.read_bytes()).hexdigest()=='78e7f952c5af83cf6da38f08ff52b062bbe00c1adf39c4c7e0361969f27abae7'
    with p.open('rb') as f:
        size=int.from_bytes(f.read(8),'little')
        cfg=json.loads(f.read(size))
        w={}
        for k,r in cfg.items():
            if k=='__metadata__':continue
            a,b=r['data_offsets'];f.seek(8+size+a)
            assert r['dtype']=='F32'
            w[k]=torch.from_numpy(np.frombuffer(f.read(b-a),dtype='<f4').copy().reshape(r['shape']))
    return w
w=load()
def image(p):
    with Image.open(p) as im:
        a=np.asarray(im.convert('RGB').resize((448,448),Image.Resampling.BICUBIC),dtype='f')
    return ((a/np.float32(255)-np.array([.485,.456,.406],'f'))/np.array([.229,.224,.225],'f')).transpose(2,0,1)
@torch.inference_mode()
def model(files,blocks=(4,8)):
    x=torch.from_numpy(np.stack(list(map(image,files)))).contiguous()
    key='embeddings.patch_embeddings.projection.'
    z=F.conv2d(x,w[key+'weight'],w[key+'bias'],stride=14).flatten(2).transpose(1,2)
    pos=w['embeddings.position_embeddings']
    p=F.interpolate(pos[:,1:].transpose(1,2).reshape(1,384,37,37),size=(32,32),mode='bicubic',align_corners=False)
    tokens=torch.cat([w['embeddings.cls_token']+pos[:,:1],w['embeddings.register_tokens']],1)
    x=torch.cat([tokens.expand(len(x),-1,-1),z+p.flatten(2).transpose(1,2)],1)
    out=[]
    for j in range(blocks[1]):
        def params(s):
            k=f'encoder.layer.{j}.'+s+'.'
            return w[k+'weight'],w[k+'bias']
        a=F.layer_norm(x,(384,),*params('norm1'),eps=1e-6)
        qkv=[F.linear(a,*params('attention.attention.'+k)).reshape(len(x),1029,6,64).transpose(1,2) for k in ['query','key','value']]
        a=F.scaled_dot_product_attention(*qkv).transpose(1,2).reshape(len(x),1029,384)
        x=x+F.linear(a,*params('attention.output.dense'))*w[f'encoder.layer.{j}.layer_scale1.lambda1']
        v=F.layer_norm(x,(384,),*params('norm2'),eps=1e-6)
        x=x+F.linear(F.gelu(F.linear(v,*params('mlp.fc1'))),*params('mlp.fc2'))*w[f'encoder.layer.{j}.layer_scale2.lambda1']
        if j>=blocks[0]:out.append(x[:,5:])
    return F.normalize(torch.stack(out).mean(0),dim=-1).numpy()
if __name__=='__main__':
    late=os.environ.get('R11_BLOCKS','')=='late'
    folder=P('late' if late else 'cpu')
    folder.mkdir(exist_ok=True)
    blocks=(8,12) if late else (4,8)
    for c in P('COHORT.txt').read_text().split():
        p=folder/(c+'.npy')
        if p.exists():continue
        d=P('inputs')/c
        files=[]
        for ln in (d/'selected.sha256').read_text().splitlines():
            h,n=ln.split()
            assert hashlib.sha256((d/n).read_bytes()).hexdigest()==h
            files.append(d/n)
        assert len(files)==69
        z=[]
        for i in range(0,69,3):
            z.append(model(files[i:i+3],blocks))
            if i%15==0:print(time.strftime('%H:%M:%S'),c,i+3,flush=True)
        y=np.concatenate(z)
        assert y.shape==(69,1024,384) and np.isfinite(y).all()
        np.testing.assert_allclose(np.linalg.norm(y,axis=2),1,atol=1e-5)
        np.testing.assert_allclose(model(files[:1],blocks),y[:1],atol=2e-4)
        np.save(p.with_suffix('.tmp.npy'),y)
        p.with_suffix('.tmp.npy').replace(p)
        print('PASS',c,flush=True)
