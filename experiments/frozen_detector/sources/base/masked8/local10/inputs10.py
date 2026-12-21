from pathlib import Path
import sys, os, json,numpy as np
BASE=Path(__file__).resolve().parent
PRIOR=BASE.parent/'focus9'
sys.path.insert(0,str(PRIOR))
from predict import image,SOURCE
from eval8 import jobs
STORE=Path(os.environ.get('PAIRS10','/tmp/ijcentre10'))
def data(c):
    return np.load(STORE/(c+'.npy'),mmap_mode='r')
def inputs(c):
    STORE.mkdir(exist_ok=True,parents=True)
    _,ds,r,q=jobs()[c]
    assert ds=='ad2'
    src=json.loads((SOURCE/'selection.json').read_text())[c]
    assert len(src)==len(q)+len(r)
    tmp=STORE/(c+'.tmp')
    X=np.lib.format.open_memmap(tmp,mode='w+',shape=(len(src),256,256,3),dtype='f')
    for j,s in enumerate(src):X[j]=image(s)
    X.flush();del X
    tmp.replace(STORE/(c+'.npy'))
    print('inputs ready',c,len(src),flush=True)
if __name__=='__main__':
    for c in sys.argv[1:]:inputs(c)
