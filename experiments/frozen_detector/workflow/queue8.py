"""Pipelined, bounded-memory runner. No inference code reads class or mask data."""
from pathlib import Path
import os,time,sys,fcntl,subprocess,hashlib,shutil,signal
R=Path(__file__).resolve().parent
ROOT=R.parents[1]
D=ROOT/'acquire/data'
T=R/'transfer27'
O=R.parent
names='audiojack button_battery end_cap fire_hood mounts pcb porcelain_doll switch terminalblock toothbrush transistor1 u_block usb vcpill wooden_beads'.split()
assert __debug__ and len(names)==len(set(names))==15
os.chdir(R)
f=open('.queue8.lock','a')
fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
os.environ.update(PYTHONDONTWRITEBYTECODE='1',PYTHONPATH='',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
tmp=Path(os.environ.get('R6_TMP','/dev/shm/r9_full')).resolve()
assert tmp.name.startswith('r9_')
tmp.mkdir(exist_ok=True)
os.environ['R6_TMP']=str(tmp)
(O/'scores').mkdir(exist_ok=True)
(O/'evidence').mkdir(exist_ok=True)
(R/'logs').mkdir(exist_ok=True)
def run(*args,cwd=R):
    subprocess.run(list(map(str,args)),cwd=cwd,check=True)
def now(*msg): print(time.strftime('%F %T'),*msg,flush=True)
def check():
    run('sha256sum','--quiet','-c','DATA.sha256',cwd=ROOT)
    run('sha256sum','--quiet','-c','workflow.sha256')
    run('sha256sum','--quiet','-c','orchestration.sha256')
    run('cmp',O/'frozen/frozen12.py',R/'masked8/freeze12/frozen12.py')
    run('cmp',O/'frozen/archived_readout.py',R/'archived_readout.py')
def stamp(c):return O/'scores'/(c+'.sha256')
def post(c):
    run(sys.executable,'-B','publish8.py',c)
    run(sys.executable,'-B','publish8.py',c,'--clean')
def launch(c):
    check()
    run('sha256sum','--quiet','-c','selected.sha256','verified',cwd=D/c)
    logfile=R/'logs'/(c+'.log')
    now('LAUNCH',c)
    cmds=['bash','-ec','bash run8.sh "$1" && bash package8.sh "$2" "$3"','run8',D/c,c,O/'evidence'/c]
    os.environ['R9_PROJECT_TMPFS']='1' if shutil.disk_usage(R).free<750*2**20 else '0'
    now('Projection cache',c,'tmpfs' if os.environ['R9_PROJECT_TMPFS']=='1' else 'workspace')
    with logfile.open('a') as fp:
        return subprocess.Popen(cmds,stdout=fp,stderr=subprocess.STDOUT,start_new_session=True)
def enough():
    avail=int(next(t.split()[1] for t in Path('/proc/meminfo').read_text().splitlines() if t.startswith('MemAvailable:')))*1024
    return avail>3550*2**20 and shutil.disk_usage(tmp).free>1190*2**20 and shutil.disk_usage(R).free>130*2**20
def pipeline():
    check()
    pending=[];active={}
    for c in names:
        if stamp(c).is_file():
            run('sha256sum','--quiet','-c',stamp(c).name,cwd=O/'scores')
            run('sha256sum','--quiet','-c','SHA256SUMS',cwd=O/'evidence'/c)
        else:pending.append(c)
    now('PENDING',pending,'IN FLIGHT',list(active))
    last=0.
    while pending or active:
        for c,p in list(active.items()):
            if p is None:
                if not (O/'scores'/(c+'.npz')).is_file():continue
            else:
                code=p.poll()
                if code is None:continue
                if code:
                    try:os.killpg(p.pid,signal.SIGTERM)
                    except ProcessLookupError:pass
                    raise RuntimeError('failed '+c+' exit '+str(code))
            post(c)
            del active[c]
            now('VERIFIED',c)
        if (pending and len(active)<2 and all((T/'runs'/c/'logs/large.ok').exists() and len(list((T/'runs'/c/'logs').glob('lpca*.ok')))>=2 for c in active)
                and (D/pending[0]/'verified').is_file() and enough()):
            c=pending.pop(0)
            active[c]=launch(c)
        if time.monotonic()-last>90:
            now('ACTIVE',list(active),'PENDING',len(pending),'free workspace MB',shutil.disk_usage(R).free//2**20)
            last=time.monotonic()
        if active or pending:time.sleep(4)
    for c in names:
        run('sha256sum','--quiet','-c',stamp(c).name,cwd=O/'scores')
    now('COMPLETE',len(names))
if __name__=='__main__':pipeline()
