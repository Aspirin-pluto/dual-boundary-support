"""Strip all annotations and image names before feature extraction; retain query ordinals."""
from pathlib import Path
import hashlib,json,sys,os,subprocess
r=Path(__file__).resolve().parent
src=Path(sys.argv[1]).resolve()
cat=src.name
d=r/'transfer27/data'/cat
d.mkdir(exist_ok=True,parents=True)
assert (src/'verified').is_file()
subprocess.run(['sha256sum','--quiet','-c','verified','selected.sha256'],cwd=src,check=True)
a=dict(support=[f'images/support_{i:03d}.JPG' for i in range(5)],
       test=[dict(file=f'images/test_{i:03d}.JPG') for i in range(64)])
expected=(src/'selected.sha256').read_text().splitlines()
assert [line.split()[1] for line in expected]==a['support']+[x['file'] for x in a['test']]
assert len(a['support'])==5
q=[x['file'] for x in a['test']]
files=[]
def add(f,k):
    p=(src/f).resolve()
    name=f'{k:05d}'+p.suffix.lower()
    dst=d/name
    if not dst.exists(): dst.symlink_to(p)
    assert dst.resolve()==p and p.is_file()
    dig=hashlib.sha256(p.read_bytes()).hexdigest()
    files.append(f"{dig}  {name}\n")
    return name
out=dict(category=cat,support=[add(f,i) for i,f in enumerate(a['support'])],test=[dict(file=add(f,i+5)) for i,f in enumerate(q)])
assert [f.split()[0] for f in files]==[line.split()[0] for line in expected]
assert len(set(f.split()[0] for f in files))==len(files)
for fn,v in [('manifest.json',json.dumps(out,indent=2)+'\n'),('selected.sha256',''.join(files))]:
    p=d/fn
    if p.exists(): assert p.read_text()==v
    else:p.write_text(v)
subprocess.run([sys.executable,'-B',r/'transfer27/stage.py',cat],check=True)
print('unlabelled manifest',cat,hashlib.sha256((d/'manifest.json').read_bytes()).hexdigest(),flush=True)
