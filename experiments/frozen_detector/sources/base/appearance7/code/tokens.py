from inputs import *
import cv2,openvino as ov, openvino.opset15 as op
from safetensors.numpy import load_file
from PIL import Image
import hashlib
cv2.setNumThreads(1)
def preprocess(path,n=32):
 with Image.open(path) as im:
  x=np.asarray(im.convert('RGB').resize((n*14,n*14),Image.Resampling.BICUBIC),dtype='f')
 x=(x/np.float32(255)-np.array([.485,.456,.406],'f'))/np.array([.229,.224,.225],'f')
 return np.ascontiguousarray(x.transpose(2,0,1)[None,:,:,:])
def network(n=32,layers=8,threads=4,precision='f32',all_layers=False):
 weights=load_file('model/s.safetensors')
 def W(k):return op.constant(weights[k])
 image=op.parameter([1,3,n*14,n*14],np.float32)
 key='embeddings.patch_embeddings.projection.'
 embed=op.convolution(image,W(key+'weight'),[14,14],[0,0],[0,0],[1,1])
 emb=op.transpose(op.reshape(embed,[1,384,n*n],False),[0,2,1])+W(key+'bias')
 pos=weights['embeddings.position_embeddings']
 pos2=np.stack([cv2.resize(z,(n,n),interpolation=cv2.INTER_CUBIC) for z in pos[0,1:].T.reshape(384,37,37)],axis=-1).reshape(1,n*n,384)
 cls=weights['embeddings.cls_token']+pos[:,:1]
 x=op.concat([op.constant(cls),W('embeddings.register_tokens'),emb+op.constant(pos2)],1)
 outputs=[];m=n*n+5
 for j in range(layers):
  pre='encoder.layer.'+str(j)+'.'
  def norm(z,name):
   p=pre+name+'.'
   return op.mvn(z,op.constant(np.array([2],dtype=np.int64)),True,1.e-6,'inside_sqrt')*W(p+'weight')+W(p+'bias')
  def linear(z,name):
   p=pre+name+'.'
   return op.matmul(z,W(p+'weight'),False,True)+W(p+'bias')
  first=norm(x,'norm1')
  def inp(name):
   return op.transpose(op.reshape(linear(first,'attention.attention.'+name),[1,m,6,64],False),[0,2,1,3])
  att=op.scaled_dot_product_attention(*[inp(k) for k in ('query','key','value')])
  att=op.reshape(op.transpose(att,[0,2,1,3]),[1,m,384],False)
  x=x+linear(att,'attention.output.dense')*W(pre+'layer_scale1.lambda1')
  second=norm(x,'norm2')
  x=x+linear(op.gelu(linear(second,'mlp.fc1'),'erf'),'mlp.fc2')*W(pre+'layer_scale2.lambda1')
  outputs.append(x)
 if all_layers:out=outputs
 else:
  y=outputs[-1]
  for r in outputs[-4:-1]:y=y+r
  out=[y*op.constant(np.float32(.25))]
 model=ov.Model(out,[image])
 core=ov.Core()
 return core.compile_model(model,'CPU',{'INFERENCE_NUM_THREADS':str(threads),'NUM_STREAMS':'1','INFERENCE_PRECISION_HINT':precision,'ENABLE_CPU_PINNING':False})
def sources(c):
 path='external' if c in ['ksdd1','ksdd2','mt'] else 'source'
 data=json.load(open(path+'/selection.json'))[c]
 return [Path(path,r[1],r[2]) for r in data]
def benchmark():
 x=preprocess(sources('can')[10])
 for n in [3,7]:
  net=network(threads=n,precision='f32')
  for i in range(5):
   start=time.time();f=net([x])[0]
   print(n,i,round(time.time()-start,4),f.std(),flush=True)
def extract(targets,threads=6):
 k=network(threads=threads,precision='f32')
 for cat in targets:
  while not Path('external/selection.json').is_file() and cat in ['ksdd1','ksdd2','mt']:time.sleep(3)
  p=sources(cat)
  dest=Path('tokens',cat+'.npy')
  dest.parent.mkdir(exist_ok=True)
  if dest.exists():continue
  a=np.lib.format.open_memmap(dest.with_suffix('.part'),mode='w+',shape=(len(p),1024,384),dtype='f2')
  log('start',cat,len(p))
  for i,x in enumerate(p):
   while not x.is_file():time.sleep(2)
   inp=preprocess(x)
   a[i]=k([inp])[0][0,5:]
   if i%50==0:log(cat,i)
  a.flush();del a
  dest.with_suffix('.part').replace(dest)
  log('done',cat)
if __name__=='__main__':
 if len(sys.argv)==1:benchmark()
 else:extract(sys.argv[1:],int(os.getenv('T_THREADS',6)))
