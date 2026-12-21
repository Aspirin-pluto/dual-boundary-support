"""Materialize three VisA product classes outside the development directory."""
from data import *
from small_cpu import model
import subprocess
folder=P('hold')
folder.mkdir(exist_ok=True)
cats=['candle','cashew','pcb1']
(folder/'cats.txt').write_text('\n'.join(cats)+'\n')
with tarfile.open('visa.tar') as t:
    rows=list(csv.DictReader(io.TextIOWrapper(t.extractfile('split_csv/1cls.csv'))))
    def read(f):return t.extractfile(f).read()
    os.chdir(folder)
    for c in cats:
        db={x['image']:x for x in rows if x['object']==c}
        pools=[[f for f,x in db.items() if x['split']==k and x['label']==v] for k,v in [('train','normal'),('test','normal'),('test','anomaly')]]
        def mask(f):return np.asarray(Image.open(io.BytesIO(read(db[f]['mask']))))
        save(c,choose(c,pools),set(pools[2]),read,mask)
    os.chdir('..')
hashes=[r['rgb'] for root in (P('truth'),folder/'truth') for f in root.glob('*/index.json') for r in json.loads(f.read_text())]
assert len(hashes)==len(set(hashes))==13*69
for c in cats:
    d=folder/'inputs'/c
    files=[]
    for ln in (d/'selected.sha256').read_text().splitlines():
        h,n=ln.split()
        assert sha((d/n).read_bytes())==h
        files.append(d/n)
    y=np.concatenate([model(files[i:i+3]) for i in range(0,69,3)])
    assert y.shape==(69,1024,384)
    np.testing.assert_allclose(np.linalg.norm(y,axis=2),1,atol=1e-5)
    np.save(folder/(c+'.npy'),y)
    print('FEATURES',c,flush=True)
# Keep the NumPy distance kernel in a process separate from PyTorch on Windows.
subprocess.run([sys.executable,'-Bu','pool_cpu.py','hold'],check=True)
