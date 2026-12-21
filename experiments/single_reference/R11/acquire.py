from pathlib import Path
import subprocess as sp,os,hashlib,zipfile,tarfile
os.chdir(Path(__file__).resolve().parent)
def get(url,name):
    p=Path(name)
    if not p.exists():
        sp.run(['curl','-fL','--proto','=https','--connect-timeout','25','--speed-limit','512','--speed-time','90','--retry','3','-C','-','-o',name+'.part',url],check=True)
        Path(name+'.part').rename(p)
    with p.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    print(name,digest)
    with open('sources.log','a') as out:print(digest,name,url,file=out)
