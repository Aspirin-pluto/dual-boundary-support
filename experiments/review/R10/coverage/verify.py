"""Independent counting algorithm. Shares only case/trace reading with count.py."""
from pathlib import Path
from fractions import Fraction
from math import comb
from tempfile import TemporaryDirectory
import argparse
import ctypes as ct
import hashlib
import json
import os
import subprocess
import sys
import numpy as np
from count import cases, load, check

HERE = Path(__file__).resolve().parent


def build(tmp):
    lib = Path(tmp)/'enumerate.so'
    subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(HERE/'enumerate.cpp'),'-o',str(lib)],
                   env={**os.environ,'TMPDIR':str(tmp)},check=True)
    fn = ct.CDLL(str(lib)).enumerate_sets
    arr = np.ctypeslib.ndpointer('i4',flags='C_CONTIGUOUS')
    fn.argtypes = [arr,arr,ct.c_int,arr,arr,ct.c_int,np.ctypeslib.ndpointer('u1',flags='C_CONTIGUOUS')]
    fn.restype = ct.c_int
    return fn


def action_list(curve,h,m,f,y):
    # The R9 sweep updates ranks at events, independently of direct sorting in count.py.
    base, candidates, _ = curve(h,m,f)
    b = base@y
    p = int(y.sum())
    need = (p*(32-p)+49)//50
    matrices = set()
    for alt in candidates:
        for mask in range(1,32):
            a = base.copy()
            for s in range(5):
                if mask>>s&1:
                    a[s] = alt[s]
            result = a@y
            if np.all(result >= b) and result.min() >= b.min()+need:
                matrices.add(a.tobytes())
    acts = np.frombuffer(b''.join(sorted(matrices)),dtype='i2').reshape(-1,5,32)
    return np.ascontiguousarray(base,dtype='i4'),acts.astype('i4')


def check_witness(w,k,ids,y,h,m,f,expected):
    known = ids[:k]+w['add']
    free = w['omitted']
    check(len(known)==len(set(known))==w['total']==expected and
          sorted(free+known)==list(range(32)), 'bad witness set')
    t = Fraction(w['t'])
    check(0<=t<=1 and w['mask'] in range(1,32), 'invalid witness action')
    def midranks(row):
        return [2*sum(v<x for v in row)+row.count(x)-1 for x in row]
    base = np.array([midranks(r) for r in f.tolist()])
    action = base.copy()
    for s in range(5):
        if w['mask']>>s&1:
            row = [Fraction(float(a))-t*Fraction(float(b)) for a,b in zip(h[s],m[s])]
            action[s] = midranks(row)
    z = np.tile(y,(1<<len(free),1))
    z[:,free] = (np.arange(len(z))[:,None]>>np.arange(len(free)))&1
    z = z[(z.min(1)==0)&(z.max(1)==1)]
    b, a = z@base.T,z@action.T
    p = z.sum(1)
    check(len(z)==w['completions_checked'] and (a>=b).all() and
          (50*(a.min(1)-b.min(1))>=p*(32-p)).all(), 'failed exact witness')


def verify(root,curve,fn,row):
    panel,c,lot = row['panel'],row['product'],row['lot']
    k,ids,y,h,m,f,gate = load(root,panel,c,lot)
    check(k==row['k'] and gate==row['gate_mask'] and ids[:k]==row['kept'] and
          y[ids[:k]].tolist()==row['answers'] and ids[k:]==row['original_suffix'], 'metadata')
    base,acts = action_list(curve,h,m,f,y)
    check(len(acts)==row['truth_rank_matrices'], 'rank matrix count')
    free = sorted(set(range(32))-set(ids[:k]))
    win = np.zeros(1<<len(free),dtype='u1')
    success = fn(base,acts,len(acts),y,np.array(free,dtype='i4'),len(free),win)
    check(success==1, 'C++ search failure')
    hist = [0]*(len(free)+1)
    counts = [0]*(min(8,24-k)+1)
    codes = []
    for u in np.flatnonzero(win).tolist():
        hist[u.bit_count()] += 1
        if u.bit_count()==8:
            omitted = [view for i,view in enumerate(free) if u>>i&1]
            counts[len(set(omitted)&set(ids[k:]))] += 1
            codes.append(sum(1<<i for i in omitted))
    digest = hashlib.sha256(''.join(f'{x:08x}\n' for x in sorted(codes)).encode()).hexdigest()
    check(digest==row['successful_omissions_sha256'] and counts==row['counts_by_swaps_at24'] and
          counts[0]==0 and hist==row['counts_by_unknown_size'] and hist[8]==row['successful'] and
          row['total']==comb(32-k,8) and row['min_swaps']==next((i for i,n in enumerate(counts) if n),None),
          'set count / winning-set fingerprint')
    check(row['compulsory_by_single_flip']==[view for i,view in enumerate(free) if not win[1<<i]],
          'compulsory questions')
    cost = 32-max(i for i,n in enumerate(hist) if n)
    check(cost==row['minimum'] and row['additional']==cost-k and row['remaining_budget']==24-k,
          'conditional minimum')
    check_witness(row['shortest'],k,ids,y,h,m,f,cost)
    if codes:
        check_witness(row['example_at24'],k,ids,y,h,m,f,24)
        check(len(set(row['example_at24']['add'])-set(ids[k:]))==row['min_swaps'], 'edit count')
    else:
        check(row['example_at24'] is None, 'spurious witness')
    print(panel,c,lot,'verified',len(codes),'of',comb(32-k,8),'minimum',cost,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--r9',type=Path,default=Path(os.environ.get('R9_DIR',HERE.parents[1]/'R9')))
    root = parser.parse_args().r9
    sys.path.insert(0,str(root/'minimum'))
    from run import curve
    rows = json.loads((HERE/'witnesses.json').read_text())
    check([(r['panel'],r['product'],r['lot']) for r in rows]==cases(root), 'case list')
    with TemporaryDirectory(dir=HERE) as tmp:
        fn = build(tmp)
        for row in rows:
            verify(root,curve,fn,row)
    print('PASS: independent action-by-action search, all size counts, winning set digests and witnesses.')


if __name__=='__main__':
    main()
