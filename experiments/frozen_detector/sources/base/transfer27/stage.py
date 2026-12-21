"""Build a per-product working tree for the frozen external12 code without modifying the archive."""
from pathlib import Path
import shutil,sys,json,os
p=Path(__file__).resolve().parent
r=p.parent
src=r/'external12'
cat=sys.argv[1]
assert cat in ['carrot','foam']
w=p/'runs'/cat
data=p/'data'/cat if cat!='bagel' else src/'dataset'
spec=json.loads((data/'manifest.json').read_text())
assert spec['category']==cat and len(spec['support'])==5
def link(original,local):
 local.parent.mkdir(parents=True,exist_ok=True)
 if local.is_symlink(): assert local.resolve()==original.resolve()
 else: local.symlink_to(original)
w.mkdir(parents=True,exist_ok=True)
link(data,w/'dataset')
for key in ['large/deps','large/etc','large/raw','small/deps','small/model','lpca/source']:
 link(src/key,w/key)
for key in ['large/angles.json','large/get.py','large/extract.py','large/verify_cache.py','small/extract_small.py','lpca/source.lock','lpca/run.py','lpca/verify.py','detail/detail12.py','context.py']:
 (w/key).parent.mkdir(parents=True,exist_ok=True)
 shutil.copyfile(src/key,w/key)
for key in ['large/cache','large/tmp','small/work','small/out/color','small/out/evidence','small/out/tiles','computed','detail/out','lpca/out','logs']:
 (w/key).mkdir(parents=True,exist_ok=True)
# Only adapt the path to the original projection, input lengths and file names.
f=w/'context.py'
f.write_text(f.read_text().replace("ROOT.parent/'trusted5","ROOT.parents[2]/'trusted5"))
s=(src/'readout.py').read_text()
s=s.replace("C=E/", "INVENTORY=json.loads((E/'dataset'/'manifest.json').read_text())\nCAT=INVENTORY['category']; N=len(INVENTORY['test'])\nC=E/").replace('==115','==5+N').replace("c='bagel'","c=CAT").replace('==110 and y.sum()==88','==N and 0<y.sum()<N').replace("'bagel_nn.npz'","(CAT+'_nn.npz')").replace('(110,','(N,')
(w/'readout.py').write_text(s)
print(cat,len(spec['test']),w)
