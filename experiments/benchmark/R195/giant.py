"""R191 GiantBlock only. Reference views and query tiles keep the frozen fp16 round-trip."""
from pathlib import Path
import os, hashlib, json
import cv2
import numpy as np
import torch
from torch.nn.functional import normalize
from PIL import Image
RES=672
SIDE=48
D=1536
LAYERS=tuple(range(29,22,-1))  # Full 41-entry HF hidden-state tuple, indices -12 through -18.
MODEL_SHA='c03832d44691e99b62ae28c4dfa2f134853a3614b3756c94f525109cce5a5051'
SEEDS=(42,43,44,45,46)
def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def image(p):
    with Image.open(p) as im:return im.convert('RGB')

def draws(c,seed):
    """Two independent draws from one RNG stream, one per pass of the PCA generator."""
    g=torch.Generator(device='cpu').manual_seed(seed)
    count=30
    return [[float(torch.empty(1).uniform_(0.,345.,generator=g)) for _ in range(count)] for _ in range(2)]

def augment(im,angles):
    from torchvision.transforms.functional import rotate
    # PIL input, nearest neighbor, fixed output canvas and black fill, before processor resize.
    return [im]+[rotate(im,v) for v in angles]

def combine(h):
    assert len(h)>max(LAYERS)
    return torch.stack([h[i][:,5:5+SIDE*SIDE] for i in LAYERS]).mean(0)

class Encoder:
    def __init__(self,path,attention,batch):
        from transformers import AutoModel, AutoImageProcessor
        self.batch=batch
        self.proc=AutoImageProcessor.from_pretrained(path,local_files_only=True,use_fast=False)
        m=AutoModel.from_pretrained(path,local_files_only=True,attn_implementation=attention)
        assert (m.config.patch_size,m.config.hidden_size,m.config.num_register_tokens)==(14,D,4)
        assert len(m.encoder.layer)==40
        # Retain exactly the blocks contributing to the requested hidden states.
        m.encoder.layer=m.encoder.layer[:max(LAYERS)]
        self.model=m.eval().float().cuda()

    def __call__(self,ims):
        total=len(ims)
        encoded=torch.empty((total,SIDE*SIDE,D),dtype=torch.float32,device='cuda')
        size={'height':RES,'width':RES}
        for start in range(0,total,self.batch):
            xs=ims[start:start+self.batch]
            inputs=self.proc(images=xs,return_tensors='pt',do_resize=True,size=size,
                             do_center_crop=False,crop_size=size).to('cuda')
            assert inputs.pixel_values.shape==(len(xs),3,RES,RES)
            output=self.model(**inputs,output_hidden_states=True,output_attentions=False)
            z=combine(output.hidden_states)
            assert z.shape==(len(xs),SIDE*SIDE,D) and z.dtype==torch.float32
            encoded[start:start+len(xs)]=z
            del output,z,inputs
        assert torch.isfinite(encoded).all()
        return encoded

CONFIG = '1140c60f69c16db9074cf46c1a85fff505f9b47591030cf19c01f929e8018aec'
PROCESSOR = '14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828'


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


@torch.inference_mode()
def main():
    assert __debug__ and torch.cuda.device_count() == 1
    assert os.environ['CUDA_VISIBLE_DEVICES'].startswith('GPU-')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    cv2.setNumThreads(1)
    root=Path('inputs/impeller')
    weights=Path(os.environ['R195_GIANT_WEIGHTS'])
    for fn,h in [('config.json',CONFIG),('preprocessor_config.json',PROCESSOR),
                 ('model.safetensors',MODEL_SHA)]:
        assert digest(weights/fn)==h,fn
    files=[]
    for row in (root/'selected.sha256').read_text().splitlines():
        h,name=row.split()
        assert digest(root/name)==h
        files.append(root/name)
    n=len(files)-5
    assert n==int(os.environ['N95'])
    encoder=Encoder(weights,'sdpa',2)

    # R191 uses the first pass, after archiving to fp16 and reading as fp32.
    # The second pass only feeds the separate PCA baseline, never GiantBlock.
    def features(views):
        half=encoder(views).half()
        assert torch.isfinite(half).all()
        return normalize(half.float().reshape(-1,SIDE,SIDE,D),dim=-1)

    bank=[]
    for t,seed in enumerate(SEEDS):
        ref=image(files[t])
        bank.append(features(augment(ref,draws('impeller',seed)[0])).reshape(-1,D))
        print('GIANT reference',t+1,'/5',flush=True)
    maps=np.empty((5,n,SIDE,SIDE),dtype=np.float32)
    for i in range(0,n,2):
        q=features([image(p) for p in files[5+i:5+i+2]]).reshape(-1,SIDE*SIDE,D)
        for t,ref in enumerate(bank):
            y=controls(q,ref)[:,3]
            maps[t,i:i+len(q)]=y.reshape(-1,SIDE,SIDE).cpu().numpy()
        if i%16==0 or i+2>=n:
            print('GIANT queries',min(i+2,n),'/',n,flush=True)
    assert np.isfinite(maps).all() and maps.min()>=0
    dest=Path(os.environ['R195_GIANT'])
    with dest.with_suffix('.part').open('xb') as stream:
        np.save(stream,maps,allow_pickle=False)
    dest.with_suffix('.part').replace(dest)
    print('GIANT peak MiB',torch.cuda.max_memory_allocated()/2**20,flush=True)


if __name__=='__main__':
    main()
