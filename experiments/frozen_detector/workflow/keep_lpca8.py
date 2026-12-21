"""Preserve the fields and partitions associated with all sealed LPCA reports."""
from pathlib import Path
import sys,time,hashlib,shutil,json
r=Path(__file__).resolve().parent
o=r.parent/'lpca'
def sha(x):
    with x.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def update():
    for d in sorted((r/'transfer27/runs').iterdir()):
        src=d/'lpca/out';dst=o/d.name
        if not src.is_dir() or (dst/'SHA256SUMS').is_file():continue
        dst.mkdir(exist_ok=True,parents=True)
        for i in range(5):
            if not (src/f'{i}.npz').is_file() or (dst/f'{i}.npz').is_file():continue
            rec=json.loads((src/f'{i}.json').read_text())
            for suffix,k in [('partition.npy','partition_sha256'),('npz','out_sha256')]:
                p=src/f'{i}.{suffix}';q=dst/p.name;tmp=q.with_suffix('.tmp')
                shutil.copyfile(p,tmp)
                assert sha(tmp)==rec[k]
                tmp.replace(q)
        if len(list(dst.glob('*.npz')))==5:
            assert len(list(dst.glob('*.partition.npy')))==5
            (dst/'SHA256SUMS').write_text(''.join(sha(f)+'  '+f.name+'\n' for f in sorted(dst.iterdir()) if f.is_file()))
            print(time.strftime('%T'),d.name,'saved verified field and partition NPZ/NPY files',flush=True)
if __name__=='__main__':
    while len(list(o.glob('*/SHA256SUMS')))<15:
        update()
        time.sleep(4)
