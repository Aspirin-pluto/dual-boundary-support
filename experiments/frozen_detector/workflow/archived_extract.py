"""Replicate the pinned historical pipeline for a single external product, without labels at inference."""
from pathlib import Path
import json, sys, time, os, gc
from get import files, sha, root
sys.path[:0]=[str(root/'deps'),str(root/'etc')]
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('HF_HOME',str(root/'local_hf'))
import numpy as np
from PIL import Image
import torch, torchvision, transformers
from torchvision.transforms.functional import rotate
from transformers import AutoModel, AutoImageProcessor

def log(*a):
 print(time.strftime('%H:%M:%S'),*a,flush=True)

def loadimage(p):
 with Image.open(p) as im:return im.convert('RGB')

def publish(target,x):
 temp=target.with_suffix('.part.npy')
 np.save(temp,x,allow_pickle=False)
 temp.replace(target)

@torch.inference_mode()
def main():
 threads=int(os.environ.get('T_THREADS','4'))
 torch.set_num_threads(threads)
 path=root/'raw'
 for fn,h in files.items():assert sha(path/fn)==h
 dataset=root.parent/'dataset'
 manifest=dataset/'manifest.json'
 meta=json.loads(manifest.read_text())
 # Discard all annotation fields before creating features.
 refs=[dataset/p for p in meta['support']]
 test=[dataset/q['file'] for q in meta['test']]
 del meta
 assert len(refs)==len(set(refs))==5 and not (set(test)&set(refs)) and len(test)==len(set(test))>0
 assert all(p.is_file() for p in refs+test)
 angles=json.loads((root/'angles.json').read_text())
 assert len(angles)==30
 dst=root/'cache';dst.mkdir(exist_ok=True)
 info=dst/'software.json'
 sig=dict(protocol='Lreg13_7-13_slow448_v1',weights=files['model.safetensors'],angles=sha(root/'angles.json'),
          torch=torch.__version__,torchvision=torchvision.__version__,transformers=transformers.__version__,
          references=[sha(p) for p in refs],queries=[sha(p) for p in test])
 if info.exists():
  stored=json.loads(info.read_text())
  assert stored['inputs']==sig,'Prior cache corresponds to different files or software.'
 else:
  assert not list(dst.glob('*.npy')),'Unexpected unidentifiable files in cache.'
 assert not (set(sig['references'])&set(sig['queries']))
 log('Load DINOv2-L/14 reg',len(test),'queries')
 proc=AutoImageProcessor.from_pretrained(path,local_files_only=True,use_fast=False)
 model=AutoModel.from_pretrained(path,local_files_only=True,attn_implementation='sdpa').eval()
 assert model.config.num_hidden_layers==24 and model.config.num_register_tokens==4
 def tok(xs,proj=None):
  z=proc(images=xs,return_tensors='pt',do_resize=True,size={'height':448,'width':448},do_center_crop=False,crop_size={'height':448,'width':448})
  if proj is not None:
   conv=model.embeddings.patch_embeddings.projection
   assert conv.kernel_size==conv.stride==(14,14) and conv.padding==(0,0)
   ring=conv(z['pixel_values']).flatten(2).transpose(1,2).contiguous().numpy()
   assert ring.shape==(len(xs),1024,1024) and ring.dtype==np.float32 and np.isfinite(ring).all()
   proj[:]=ring
  out=model(**z,output_hidden_states=True,output_attentions=False)
  x=torch.stack([out.hidden_states[l][:,5:1029,:] for l in range(13,6,-1)]).mean(0).numpy().reshape(len(xs),32,32,1024)
  assert x.dtype==np.float32 and np.isfinite(x).all()
  return x
 checks=[loadimage(refs[0]),loadimage(test[0])]
 original=[tok([im]) for im in checks]
 model.encoder.layer=model.encoder.layer[:13]
 max_diff=[float(np.max(np.abs(orig-tok([im])))) for im,orig in zip(checks,original)]
 assert max(max_diff)<1e-5,max_diff
 del checks,original
 info.write_text(json.dumps(dict(inputs=sig,prefix_difference=max_diff,threads=threads),indent=2)+'\n')
 log('Prefix comparison',max_diff)
 def extract_ref(i,p):
  target=dst/(str(i)+'.npy')
  if target.exists():return
  im=loadimage(p)
  out=np.empty((31,32,32,1024),dtype='f')
  for j in range(0,31,2):
   views=[rotate(im,angles[k-1]) if k else im for k in range(j,min(31,j+2))]
   out[j:j+2]=tok(views)
  publish(target,out);del out,views,im;gc.collect()
  log('Ready',target)
 extract_ref(0,refs[0])
 target=dst/'test.npy'
 if not (target.exists() and (dst/'proj.npy').exists()):
  temp=dst/'test.part.npy'
  proj=np.lib.format.open_memmap(dst/'proj.part.npy',mode='w+',shape=(len(test),1024,1024),dtype='f')
  out=np.lib.format.open_memmap(temp,mode='w+',shape=(len(test),32,32,1024),dtype='f')
  for j in range(0,len(test),2):
   out[j:j+2]=tok([loadimage(p) for p in test[j:j+2]],proj[j:j+2])
   if j%20==0:log('Queries',j,len(test))
  out.flush();del out
  proj.flush();del proj
  (dst/'proj.part.npy').replace(dst/'proj.npy')
  temp.replace(target)
 log('Ready',target)
 for i in range(1,len(refs)): extract_ref(i,refs[i])
 log('Complete')
if __name__=='__main__': main()
