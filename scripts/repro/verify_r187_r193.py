"""Reconcile the published B replay, query savings, guarantees and budget curves."""
import csv
import json
import math
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'research/results/R187-R193'
sys.path.insert(0, str(ROOT / 'experiments/decision/R187-R193'))
import defer
from frontier import curve


def rows(name):
    with (DATA / (name + '.csv')).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def total(items, name):
    return sum(int(r[name]) for r in items)


def check_policy():
    def decide(bits):
        if len(bits) < 2:
            return defer.CONT
        return ('GO', 1, 3) if bits[1] else defer.KEEP

    for method in ('Tree', 'Greedy'):
        for bit in (0, 1):
            r = defer.classify([0, 1], decide, {1: bit}.__getitem__, method)
            assert r['depth'] == 2 and r['trace'] == [[1, bit]]
            assert r['decision'] == decide((0, bit))[0]

    batches = [r for r in rows('R187/lots') if r['method'] == 'Tree']
    assert len({r['key'] for r in batches}) == len(batches) == 89
    assert all(int(r['old']) - int(r['paid']) == int(r['saved']) >= 0 for r in batches)
    assert [total(batches, k) for k in ('old', 'paid', 'go')] == [1586, 1504, 18]
    greedy = rows('R189/greedy_comparison')
    assert len(greedy) == 103
    assert all(r['same_set'] == '1' for r in greedy if r['panel'] == 'external')
    assert total([r for r in greedy if r['panel'] == 'legacy'], 'greedy') == 1245
    ff = [r for r in rows('R192/lots') if r['method'] == 'Tree']
    assert len(ff) == 14 and [total(ff, k) for k in ('depth', 'asked')] == [154, 138]


def check_transfer():
    for s in rows('R188/summary'):
        refs = [r for r in rows('R188/refs')
                if r['phase'] == s['phase'] and r['method'] == s['method']]
        assert len(refs) == len({(r['product'], r['ref']) for r in refs}) == 20
        minima = [min(float(r['auc']) for r in refs if r['product'] == p)
                  for p in {r['product'] for r in refs}]
        assert math.isclose(mean(minima), float(s['macro_worst']))
        assert math.isclose(mean(float(r['auc']) for r in refs), float(s['macro_auc']))
        for k in ('slots', 'hits', 'added', 'lost'):
            assert math.isclose(sum(float(r[k]) for r in refs), float(s[k]))
        lots = [r for r in rows('R188/lots')
                if r['phase'] == s['phase'] and r['method'] == s['method']]
        for state in ('short', 'down', 'pass', 'hold'):
            assert sum(r['status'] == state for r in lots) == int(s[state])
        assert total(lots, 'down') == int(s['config_losses'])

    fixed = [r for r in rows('R190/fixed') if r['group'] != 'wood' and r['method'] == 'DP185']
    refit = [r for r in rows('R190/refit') if r['group'] != 'wood']
    assert len(fixed) == len(refit) == 28
    assert [total(fixed, k) for k in ('original_G', 'fixed_G')] == [1625, 1442]
    assert total(refit, 'DP_G') == 1533 and total(refit, 'Pick_G') == 506
    for m in ('DP', 'Pick'):
        assert all(int(r[m + '_G']) >= 0 for r in refit)
        assert sum(int(r[m + '_H']) >= 0 for r in refit) == 25
    seal = json.loads((DATA / 'R191/input_seal.json').read_bytes())
    assert seal['overlap_previous_rgb'] == 0 and seal['unique_queries'] == 448
    assert total(seal['products'].values(), 'count') == 448


def check_budget():
    output = []
    for arm, folder, size in [('BB_Near', 'R189/B/', 600), ('FF_BB', 'R192/B/', 660)]:
        details = rows(folder + 'details')
        assert len(details) == size
        for s in rows(folder + 'summary'):
            group = [r for r in details if (r['method'], r['rate']) == (s['method'], s['rate'])]
            assert len(group) == len({(r['product'], r['ref']) for r in group}) == 20
            for k in ('costA', 'saveA', 'hitA', 'deltaA', 'slotsB', 'hitB', 'falseB', 'netB', 'netBoth'):
                value = sum(float(r[k]) for r in group) / 5
                assert math.isclose(value, float(s[k]), abs_tol=1e-8), (s['method'], k)
        output.extend(curve(arm, details, rows('R193/prefix_gains')))
    assert [{k: str(v) for k, v in row.items()} for row in output] == rows('R193/B')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O')
    check_policy()
    check_transfer()
    check_budget()
    print('R187-R193: 89 audits, 28 queues, 1260 budget rows, 26 cost points verified. C inputs only.')
