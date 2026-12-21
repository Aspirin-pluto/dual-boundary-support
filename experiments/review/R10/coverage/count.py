"""Retrospective only. Enumerate all remaining disclosure sets under fixed R9 truth."""
from pathlib import Path
from fractions import Fraction
from itertools import combinations
from math import comb
import argparse
import csv
import hashlib
import io
import json
import os
import numpy as np

HERE = Path(__file__).resolve().parent
VIEWS, RUNS = range(32), range(5)
MASKS = ((np.arange(1,32)[:,None] >> np.arange(5)) & 1).astype(bool)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(file):
    return json.loads(file.read_text())


def single(rows, product, lot):
    row, = (r for r in rows if (r['product'],r['lot'],r['mode']) == (product,lot,'select'))
    return row


def cases(root):
    """All and only full-information feasible, unapproved Select lots in all 3 panels."""
    eligible = []
    for panel in ('main', 'extension', 'external'):
        if panel == 'external':
            with (root/'external/lots.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            eligible += [(panel,r['product'],r['lot']) for r in rows
                         if r['mode']=='select' and int(r['eligible']) and int(r['feasible'])
                         and r['decision']!='GO']
        else:
            rows = read(root/'tables'/f'{panel}.json')
            eligible += [(panel,r['product'],r['lot']) for r in rows
                         if r['eligible'] and r['outcome']['select']['possible']
                         and r['outcome']['select']['decision']!='GO']
    check(len(eligible)==len(set(eligible))==5, 'unexpected missed-lot count')
    return eligible


def load(root, panel, c, lot):
    if panel == 'external':
        folder = root/'external'
        j = 'AB'.index(lot)
        record = read(folder/'actions'/f'{c}.json')[j]
        action, early = record['original']['select'], record['early']['select']
        verified = read(folder/'verified.json')
    else:
        if panel == 'main':
            folder = root
            j = 'AB'.index(lot)
            action = read(root/'results/actions'/f'{c}.json')[lot]['select']
        else:
            shard, j = divmod(int(lot[1:])-1,2)
            folder = root/'extension'/f'pair{shard}'
            action = read(root/'extension/results'/f'{c}_{shard}.json')['records'][j]['select']
        early = single(read(root/'horizon'/f'{panel}.json'),c,lot)
        verified = read(root/'horizon'/f'{panel}_verified.json')['records']
    confirm = single(verified,c,lot)
    k = early['cost']
    check(early['terminal']=='KEEP' and 0<=k<24 and confirm['verified'] and
          confirm['cost']==k and 'predecessor' in confirm, 'R9 horizon mismatch')
    check(action['decision']=='DEFER' and len(action['trace'])==action['cost']==24,
          'expected original full-budget non-approval')
    ids = [i for i,v in action['trace']]
    check(len(set(ids))==24 and set(ids)<=set(VIEWS), 'invalid query indices')
    offset = slice(32*j, 32*j+32)
    y = np.array([int(row['bad']) for row in read(folder/'acquire/data'/c/'manifest.json')['test'][offset]], dtype='i4')
    check(set(y)=={0,1} and len(y)==32 and y[ids].tolist()==[v for i,v in action['trace']],
          'invalid labels or trace')
    with np.load(folder/'full/scores'/f'{c}.npz',allow_pickle=False) as archive:
        h,m,f,g = [archive[a][:,offset].copy() for a in ('H','M','F','g')]
    check(all(t.shape==(5,32) and np.isfinite(t).all() for t in (h,m,f,g)) and
          np.isin(g,[0,1]).all() and (g==g[:,:1]).all() and (f==h-g*m).all(), 'bad scores')
    return k, ids, y, h, m, f, sum(int(v)<<s for s,v in enumerate(g[:,0]))


def ranks(rows):
    """Doubled zero-based midranks. Python integers retain exact equality at events."""
    return np.array([[sum((x>z)+(x>=z) for z in row)-1 for x in row] for row in rows], dtype='i4')


def truth_actions(h,m,f,y):
    """Enumerate endpoints, exact crossings and intervals, then all nonempty masks."""
    scale = max(float(x).as_integer_ratio()[1] for a in (h,m) for x in a.flat)
    h,m = [[[int(x*scale) for x in row] for row in a.tolist()] for a in (h,m)]
    base = ranks(f.tolist())  # F is the stored baseline, even when g is nonzero.
    events = {Fraction(0), Fraction(1)}
    for s in RUNS:
        for i,j in combinations(VIEWS,2):
            den = m[s][i]-m[s][j]
            if den:
                t = Fraction(h[s][i]-h[s][j], den)
                if 0<t<1:
                    events.add(t)
    events = sorted(events)
    points = events+[(u+v)/2 for u,v in zip(events,events[1:])]
    before = base@y
    p = int(y.sum())
    seen = {}
    for t in points:
        candidate = ranks([[t.denominator*x-t.numerator*z for x,z in zip(xr,zr)]
                           for xr,zr in zip(h,m)])
        values = np.where(MASKS,candidate@y,before)
        ok = (values>=before).all(1) & (50*(values.min(1)-before.min())>=p*(32-p))
        for u in np.flatnonzero(ok):
            matrix = np.where(MASKS[u,:,None],candidate,base)
            key = matrix.tobytes()
            if key not in seen:
                seen[key] = (matrix, int(u)+1, str(t))
    check(seen, 'not full-truth feasible')
    matrices, masks, params = zip(*seen.values())
    return base, np.stack(matrices), masks, params


def assignments(y, pool):
    """Index d stands for flipping precisely the pool positions set in d."""
    z = np.empty((1<<len(pool),32), dtype='i4')
    z[0] = y
    for b,i in enumerate(pool):
        n = 1<<b
        z[n:2*n] = z[:n]
        z[n:2*n,i] ^= 1
    return z


def robust_bits(base, actions, y, free):
    # A question i is compulsory if truth with only i flipped refutes every
    # truth-feasible action. Such i cannot occur in any successful unknown set.
    z = y[None,:] ^ np.eye(32, dtype='i4')[free]
    p = z.sum(1)[:,None]
    b,a = z@base.T, (actions@z.T).transpose(2,0,1)
    possible = ((a>=b[:,None,:]).all(2) & (50*(a.min(2)-b.min(1)[:,None])>=p*(32-p))) | (p==0) | (p==32)
    pool = [i for i, ok in zip(free,possible.any(1)) if ok]
    # Factor identical rank rows, with paired reference index kept explicit.
    indexed = [np.unique(actions[:,s,:],axis=0,return_inverse=True) for s in RUNS]
    truth_flips = assignments(y,pool)
    bits = np.empty((len(truth_flips),(len(actions)+7)//8),dtype='u1')
    for start in range(0,len(bits),4096):
        z = truth_flips[start:start+4096]
        b = z@base.T
        p = z.sum(1)
        floor = b.min(1) + (p*(32-p)+49)//50
        ok = np.ones((len(z),len(actions)),dtype=bool)
        for s,(rows,idx) in enumerate(indexed):
            meets = (z@rows.T) >= np.maximum(b[:,s],floor)[:,None]
            ok &= meets[:,idx.reshape(-1)]
        ok[(p==0)|(p==32)] = True
        bits[start:start+len(z)] = np.packbits(ok,axis=1,bitorder='little')
    # Subset AND transform. After every bit, each action has survived all
    # subsets of the processed coordinates. Masks are unioned only afterwards.
    for j in range(len(pool)):
        v = bits.reshape(-1,2,1<<j,bits.shape[1])
        v[:,1] &= v[:,0]
    return pool,bits


def direct(y,base,matrix,unknown):
    z = assignments(y,unknown)
    p = z.sum(1)
    b,a = z@base.T, z@matrix.T
    valid = (p>0)&(p<32)
    check(((a>=b).all(1) & (50*(a.min(1)-b.min(1))>=p*(32-p)))[valid].all(),
          'certificate counterexample')
    return int(valid.sum())


def solve(root,panel,c,lot):
    k,ids,y,h,m,f,gate = load(root,panel,c,lot)
    base,actions,masks,params = truth_actions(h,m,f,y)
    free = sorted(set(VIEWS)-set(ids[:k]))
    pool,bits = robust_bits(base,actions,y,free)
    wins = np.flatnonzero(bits.any(1)).tolist()
    unknown = lambda u: [i for j,i in enumerate(pool) if u>>j&1]
    actual = sorted(set(VIEWS)-set(ids))
    check(not any(unknown(u)==actual for u in wins if u.bit_count()==8), 'original path won')
    histogram = [0]*(len(free)+1)
    swaps = [0]*(min(24-k,8)+1)
    at24 = []
    for u in wins:
        histogram[u.bit_count()] += 1
        if u.bit_count()==8:
            edit = len(set(unknown(u))-set(actual))
            at24.append((edit,u))
            swaps[edit]+=1
    maxfree = max(u.bit_count() for u in wins)
    cost = 32-maxfree
    def witness(u):
        omitted = unknown(u)
        a = int(np.flatnonzero(np.unpackbits(bits[u],bitorder='little'))[0])
        return dict(total=32-len(omitted),add=sorted(set(free)-set(omitted)),
                    omitted=omitted,mask=masks[a],t=params[a],
                    completions_checked=direct(y,base,actions[a],omitted))
    shortest = witness(next(u for u in wins if u.bit_count()==maxfree))
    if panel=='main':
        stored, = [r for r in map(json.loads,(root/'prefix/witnesses.jsonl').read_text().splitlines())
                   if (r['product'],r['lot'],r['k'])==(c,lot,k)]
        check(stored['minimum']==cost and stored['kept']==ids[:k], 'R9 minimum mismatch')
    check((cost<=24)==bool(at24) and histogram[8]==len(at24)==sum(swaps), 'count mismatch')
    # Set digest covers every successful 24-item disclosure set exactly once.
    codes = sorted(sum(1<<i for i in unknown(u)) for _,u in at24)
    digest = hashlib.sha256(''.join(f'{code:08x}\n' for code in codes).encode()).hexdigest()
    summary = dict(panel=panel,product=c,lot=lot,k=k,remaining_budget=24-k,
                   successful=len(at24),total=comb(32-k,8),minimum=cost,additional=cost-k,
                   min_swaps=min(at24)[0] if at24 else None,
                   truth_rank_matrices=len(actions),gate_mask=gate)
    detail = dict(**summary,kept=ids[:k],answers=y[ids[:k]].tolist(),original_suffix=ids[k:],
                  compulsory_by_single_flip=sorted(set(free)-set(pool)),
                  counts_by_unknown_size=histogram,counts_by_swaps_at24=swaps,
                  successful_omissions_sha256=digest,shortest=shortest,
                  example_at24=witness(min(at24)[1]) if at24 else None)
    return summary,detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--r9',type=Path,default=Path(os.environ.get('R9_DIR',HERE.parents[1]/'R9')))
    parser.add_argument('--write',action='store_true',help='create missing outputs')
    args = parser.parse_args()
    records, details = [],[]
    for case in cases(args.r9):
        record, detail = solve(args.r9,*case)
        print(record,flush=True)
        records.append(record)
        details.append(detail)
    table = io.StringIO()
    writer = csv.DictWriter(table,fieldnames=records[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(records)
    for name, contents in [('counts.csv',table.getvalue()), ('witnesses.json',json.dumps(details,indent=1)+'\n')]:
        dest = HERE/name
        if args.write and not dest.exists():
            dest.write_text(contents)
        check(dest.read_bytes()==contents.encode(),f'{name} failed reproduction')
    print('PASS: 5 R9 missed lots, fixed-prefix set counts and shortest witnesses.')


if __name__=='__main__':
    main()
