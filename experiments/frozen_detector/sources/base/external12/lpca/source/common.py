from pathlib import Path
from PIL import Image
import numpy as np,json,hashlib,time,os
root=Path('../freshdata')
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(v,p):
 p=Path(p);temp=p.with_suffix('.part')
 temp.write_text(json.dumps(v,indent=1,ensure_ascii=False)+'\n');temp.replace(p)
def plan():
 d=json.load(open('protocol/manifest.json'));assert len(d)==8 and sum(len(v['test']) for v in d.values())==1084
 assert all(len(set(t['support']))==5 for t in d.values())
 return d
def evt(*args):print(time.strftime('%H:%M:%S'),*args,flush=True)
def wait(p):
 while not p.exists():time.sleep(2)
def image(name):
 p=root/name
 wait(p)
 with Image.open(p) as im:return im.convert('RGB')
def folder(c,i):return Path('runs',c,str(i))
def cache(c):return Path('cache',c)
def write_np(a,p):
 temp=p.with_suffix('.writing.npy')
 np.save(temp,a);temp.replace(p)
