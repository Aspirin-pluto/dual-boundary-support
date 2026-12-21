"""Construct the RGB scorer source tree without historical score or label files."""
from pathlib import Path
import hashlib,sys,os,shutil,subprocess,json
here=Path(__file__).resolve().parent
assert __debug__
vendor=Path(sys.argv[1]).resolve()
target=Path(sys.argv[2]).resolve()
assert target!=vendor and not target.exists()
def sha(f):
    with f.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def validate(root,lock):
    for line in lock.read_text().splitlines():
        h,rel=line.split('  ',1)
        assert sha(root/rel)==h,rel
def update(root,path,affected=(),drop=()):
    lines=[];removed=[]
    for old in (root/path).read_text().splitlines():
        dig,fn=old.split('  ',1)
        if fn in drop:removed.append(fn);continue
        if fn not in affected:assert sha(root/fn)==dig,fn
        lines.append(sha(root/fn)+'  '+fn+'\n')
    assert set(removed)==set(drop)
    (root/path).write_text(''.join(lines))
    validate(root,root/path)
    return removed
validate(here,here/'base.sha256')
validate(vendor,here/'model.sha256')
shutil.copytree(here/'base',target)
for rel in ['external12/large/deps','external12/large/etc','external12/large/raw',
            'external12/small/deps','external12/small/model','libs']:
    p=vendor/rel
    assert p.is_dir(),str(p)
    (target/rel).symlink_to(p.resolve())
# Keep the archived lock chain in base, and derive a new source-only chain.
# Only the two historical result files are omitted. No computation uses either.
missing=update(target/'masked8','freeze12/final.lock',drop=['freeze12/tables/final.json','freeze12/tables/scores.csv.gz'])
update(target,'transfer27/plan.lock',affected=['masked8/freeze12/final.lock'])
update(target,'transfer27/design.lock',affected=['transfer27/plan.lock'])
update(target,'transfer27/analysis.lock',affected=['transfer27/design.lock'])
changed=['masked8/freeze12/final.lock','transfer27/plan.lock','transfer27/design.lock','transfer27/analysis.lock']
for f in (here/'base').rglob('*'):
    if f.is_file() and str(f.relative_to(here/'base')) not in changed:
        assert sha(f)==sha(target/f.relative_to(here/'base'))
report=dict(excluded_noninputs=missing,lock_chain={k:{'original':sha(here/'base'/k),'portable':sha(target/k)} for k in changed})
subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared','../trusted5/code/barrier.cpp','-o','../trusted5/code/saddle.so'],cwd=target/'masked8',check=True)
report['saddle_sha256']=sha(target/'trusted5/code/saddle.so')
(target/'assembly.json').write_text(json.dumps(report,indent=2)+'\n')
print('Assembled and verified the portable RGB inference code. Historical outputs omitted:',len(missing))
