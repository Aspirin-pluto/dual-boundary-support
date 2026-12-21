import hashlib,subprocess,concurrent.futures
from pathlib import Path
root=Path(__file__).resolve().parent
base='https://huggingface.co/facebook/dinov2-with-registers-large/resolve/e4c89a4e05589de9b3e188688a303d0f3c04d0f3/'
def sha(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
files={'config.json':'03eee42f646659a9480f8911a81fdd81efeedd7ff39083c8e36398068daf72f5',
       'preprocessor_config.json':'14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828',
       'model.safetensors':'edccedab2c4e164e80833096de89a32a6e8d7365870499a066a61dbc8894b42b'}
def get(fn):
 p=root/'raw'/fn;p.parent.mkdir(exist_ok=True)
 if not p.is_file():
  tmp=p.with_suffix('.part'+p.suffix)
  subprocess.run(['curl','-fsSL','--retry','2','--connect-timeout','60','--max-time','1400',base+fn,'-o',str(tmp)],check=True)
  assert sha(tmp)==files[fn],(tmp,tmp.stat().st_size,sha(tmp))
  tmp.replace(p)
 assert sha(p)==files[fn],p
 print('Verified',p,flush=True)
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(3) as pool:list(pool.map(get,files))
