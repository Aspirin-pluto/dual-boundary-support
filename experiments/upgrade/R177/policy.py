"""Expand sealed 32-image decisions to heat-map weights. No label lookup or refitting."""
import csv
import hashlib
import json
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
METHODS = ('Transport', 'Pyramid', 'Coarse', 'Detail')
BATCHES = 'ab5744871f5b3582a82da31ee9c2451d16f079324ee197a4823e5a8c91456a67'
INPUTS = '65b3114f53c8f90740bf756a33f6bb46fa8634b998a759d25e0d0e3cc3286824'


def load(path, digest=None):
    data = path.read_bytes()
    if digest:
        assert hashlib.sha256(data).hexdigest() == digest, path
    return json.loads(data)


def layout():
    """Recover the original panel-specific order, including panels with zero full lots."""
    frozen = load(ROOT/'R165/batches.json', BATCHES)
    inputs = load(ROOT/'R171/inputs.json', INPUTS)
    sizes, intervals = {}, {}
    for row in frozen['coverage']:
        p, c, n = row['panel'], row['product'], row['queries']
        folder = f'{p}_{c}'
        assert folder not in sizes
        sizes[folder] = n
        assert divmod(n, 32) == (row['complete_lots'], row['unassigned'])
        manifest = (ROOT/f'R{p}'/'inputs'/c/'selected.sha256').read_bytes()
        assert hashlib.sha256(manifest).hexdigest() == inputs[p][c]['sel']
        ids = [s.split()[0] for s in manifest.decode().splitlines()]
        assert len(ids) == n + 5 == len(set(ids))
        for j in range(n // 32):
            name = f'{p}:{c}:{j}'
            expected = frozen['lots'][name]
            i = expected['first_i']
            assert (p, c, j, i) == (expected['panel'], expected['product'], expected['lot'], j*32)
            assert expected['references'] == ids[:5] and expected['queries'] == ids[5+i:5+i+32]
            intervals['VisA:'+name] = (folder, i)
    assert len(intervals) == len(frozen['lots']) == 33 and sum(sizes.values()) == 1152
    assert sum(n % 32 for n in sizes.values()) == 96
    return sizes, intervals


def controls(path, sizes):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == load(path.parent/'seal.json')['frozen'][path.name]
    pairs = {}
    with path.open(newline='') as src:
        for r in csv.DictReader(src):
            folder, ref, i = r['panel']+'_'+r['product'], int(r['ref']), int(r['i'])
            assert 0 <= ref < 5 and 0 <= i < sizes[folder] and (folder, ref, i) not in pairs
            pairs[folder, ref, i] = float(r['BB']), float(r['Transport'])
    assert len(pairs) == 5760
    return pairs


def expand(method, sizes, intervals):
    version = 174 if method == 'Transport' else 177
    folder = ROOT/f'R{version}'/'decision'/('run_'+method)
    check = load(folder/f'checked{version}.json')
    assert (check['method'], check['batches'], check['n'], check['cap'], check['test']) == (method, 33, 32, 24, False)
    assert check['scores'] == hashlib.sha256((folder.parent.parent/'predictions.csv').read_bytes()).hexdigest()
    proof = load(folder/'frontier_verified.json', check['frontier'])
    verify = load(folder/'verified.json', proof['base'])
    seal = load(folder/'seal.json', verify['seal'])
    lock = load(folder/'lock.json', seal['lock'])
    assert lock['inputs']['R165/batches.json'] == BATCHES and lock['tails'] == 96
    assert lock['method'] == method and lock['scores'] == check['scores']
    actions = load(folder/'actions.json', seal['actions'])
    assert actions.keys() == intervals.keys()
    # The audit records also contain transcripts. Only the signed decision, its
    # original counterpart and costs are used. The default for every image is BB.
    weights = {k: [[0.0]*n for _ in range(5)] for k,n in sizes.items()}
    rows = []
    for key, (group, start) in intervals.items():
        a = actions[key]
        exact, original = a['Exact'], a['Original']
        go = exact['decision'] == 'GO'
        assert go == (original['decision'] == 'GO')
        mask = exact['mask']
        assert (mask, exact['t']) == (original['mask'], original['t'])
        t = Fraction(exact['t']) if go else Fraction(0)
        assert (0 < mask < 32 and 0 < t <= 1) if go else (mask == 0 and exact['t'] is None)
        assert 0 <= exact['cost'] <= a['Count'] <= original['cost'] <= 24
        for ref in range(5):
            if mask & (1 << ref):
                weights[group][ref][start:start+32] = [float(t)]*32
        rows.append(dict(method=method, key=key, panel_product=group, first_i=start,
                         GO=int(go), mask=mask, t=str(t), Original=original['cost'],
                         Count=a['Count'], Exact=exact['cost'], saved_vs_full=32-exact['cost']))
    return weights, rows, folder/'lots.csv', verify['lots']


def outcomes(rows, path, digest):
    """Join published image-level outcomes after fixing all weights. Local reporting only."""
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    with path.open(newline='') as stream:
        summary = {r['key']: r for r in csv.DictReader(stream)}
    assert len(summary) == len(rows) == 33
    for row in rows:
        s = summary[row['key']]
        assert s['method'] == row['method'] and Fraction(s['t']) == Fraction(row['t'])
        assert all(int(s[k]) == row[k] for k in ('GO', 'mask', 'Original', 'Count', 'Exact'))
        for k in ('BB_auc', 'applied_auc', 'applied_delta', 'applied_W'):
            row[k] = s[k]


def main():
    if not __debug__:
        raise RuntimeError('Use Python without -O')
    sizes, intervals = layout()
    assert controls(ROOT/'R174/predictions.csv', sizes) == controls(HERE/'predictions.csv', sizes)
    runs = {m: expand(m, sizes, intervals) for m in METHODS}
    payload = json.dumps({m: runs[m][0] for m in METHODS}, allow_nan=False, separators=(',', ':')).encode()
    rows = []
    for m, (_, details, path, digest) in runs.items():
        outcomes(details, path, digest)
        rows.extend(details)
        print(m, 'GO', sum(r['GO'] for r in details), 'labels', sum(r['Exact'] for r in details))
    with (HERE/'policy_lots.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    target = HERE/'actions.json'
    target.with_suffix('.part').write_bytes(payload)
    target.with_suffix('.part').replace(target)
    print(target.name, hashlib.sha256(payload).hexdigest())


if __name__ == '__main__':
    main()
