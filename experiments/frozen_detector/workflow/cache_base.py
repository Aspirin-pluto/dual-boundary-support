from pathlib import Path
import os,sys,json,time,hashlib,gc,multiprocessing as mp,ctypes
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','T_THREADS'):
    os.environ[k]='1'
os.environ['OMP_WAIT_POLICY']='PASSIVE'
root=Path(__file__).resolve().parent
large=root/'external12/large'
sys.path.insert(0,str(large))
from extract import AutoImageProcessor,AutoModel,torch,np,sha,loadimage,rotate,files,log,torchvision,transformers
P=root/'transfer27'; dest=root/'batches'
angles=json.loads((large/'angles.json').read_text())
torch.set_num_threads(1);torch.set_num_interop_threads(1)
cats=[sys.argv[1]]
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
