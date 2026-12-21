from pathlib import Path
import os,subprocess,io,csv,hashlib,json,time
import numpy as np
P=Path(__file__).resolve().parents[1]
CATS='audiojack button_battery end_cap fire_hood mounts pcb porcelain_doll switch terminalblock toothbrush transistor1 u_block usb vcpill wooden_beads'.split()
TWO=('transistor1','vcpill')
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def write(f,data):
    if isinstance(data,str):data=data.encode()
    f.parent.mkdir(parents=True,exist_ok=True)
    if f.exists():assert f.read_bytes()==data,f
    else:
        tmp=f.with_name(f.name+'.tmp')
        tmp.write_bytes(data);os.replace(tmp,f)
def save(f,r):write(f,json.dumps(r,indent=1,ensure_ascii=False,allow_nan=False)+'\n')
def read(f):return json.loads(f.read_text())
def table(f,rows):
    a=io.StringIO()
    w=csv.DictWriter(a,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows);write(f,a.getvalue())
def check(folder,*names):subprocess.run(['sha256sum','--quiet','-c',*map(str,names)],cwd=folder,check=True)
def seal(name,files):
    write(P/(name+'.sha256'),''.join(f'{digest(i)}  {i.relative_to(P)}\n' for i in files))
    tm=P/(name+'.time')
    if not tm.exists():write(tm,time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())+'\n')
def full(folder,c):
    file=folder/'full/scores'/(c+'.npz')
    check(file.parent,c+'.sha256')
    with np.load(file,allow_pickle=False) as f:
        z=[f[k] for k in ['H','M','F','g']]
    h,m,b,g=z
    assert h.shape==m.shape==b.shape==g.shape==(5,64)
    assert np.isfinite(h+m+b).all() and (b==h-m*g).all() and (g==g[:,0:1]).all()
    return h,m,b,g
def truth(folder,c):
    d=read(folder/'acquire/data'/c/'manifest.json')
    y=np.array([int(row['bad']) for row in d['test']],dtype='i')
    assert y.shape==(64,) and np.isin(y,[0,1]).all()
    return y
def parts(z,j):return [a[:,32*j:32*j+32].copy() for a in z[:3]]
def extension_units():
    return [(P/'extension'/f'pair{i}',c,i) for i in range(5) for c in (TWO if i==0 else TWO[:1])]
def extension_name(c,i):return f'{c}_{i}'
