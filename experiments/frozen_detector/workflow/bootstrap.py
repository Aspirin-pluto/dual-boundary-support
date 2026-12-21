"""Bootstrap an isolated score-only copy of R4/live. All model parameters unchanged."""
from pathlib import Path
import sys,shutil
r=Path(__file__).resolve().parent
a=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else r.parents[1]/'R4/live'
for stem in ['appearance7','bundle3','trusted5','normal6','libs']:
    p=r/stem
    if not p.exists():p.symlink_to((a/stem).resolve())
for stem in ['external12','masked8','gate27','rev27']:
    shutil.copytree(a/stem,r/stem,symlinks=True,dirs_exist_ok=True)
p=r/'transfer27'
for d in ['runs','data','results']:(p/d).mkdir(exist_ok=True,parents=True)
for f in (a/'transfer27').iterdir():
    if f.is_file():shutil.copy2(f,p/f.name)
q=p/'stage.py'
s=q.read_text().replace("assert cat in ['carrot','foam']","assert cat.replace('_','').replace('-','').isalnum()")
q.write_text(s)
q=p/'run.sh'
s=q.read_text().replace('project ground','project')
q.write_text(s)
src=(a/'cache_parallel.py').read_text()
s=src[src.index('from pathlib import'):src.index('def filename(')].replace("cats=['carrot','foam']","cats=[sys.argv[1]]").replace("from extract import AutoImageProcessor,AutoModel,torch,np,sha,loadimage,rotate,files,log","from extract import AutoImageProcessor,AutoModel,torch,np,sha,loadimage,rotate,files,log,torchvision,transformers")
(r/'cache_base.py').write_text(s)
