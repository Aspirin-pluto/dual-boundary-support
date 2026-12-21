import time,os,sys,json,hashlib
from pathlib import Path
import numpy as np
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def emit(*a):print(time.strftime('%H:%M:%S'),*a,flush=True)
def wait(p):
 while not p.is_file():time.sleep(1)
def jobs(folder):
 db=json.load(open(Path('..',folder,'protocol/manifest.json')))
 order=['vial','sheet_metal','can','fruit_jelly','rice','fabric','wallplugs','walnuts'] if folder=='reliable' else list(db)
 root=Path('..',{'reliable':'freshdata','holdout':'loco','externalfit':'external3'}[folder])
 for c in order:
  yield c,[root/t['file'] for t in db[c]['test']]
def temp(c,i):return Path('cache',c,f'q{i:04}.npz')
def dest(c):return Path('maps',c+'.npz')
def save(path,compressed=True,**kw):
 path.parent.mkdir(exist_ok=True,parents=True)
 t=path.with_suffix('.tmp.npz')
 (np.savez_compressed if compressed else np.savez)(t,**kw)
 t.replace(path)
