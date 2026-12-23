"""R193. Reconstruct all cost breakpoints from anonymized prefix gains."""
from fractions import Fraction


def curve(arm, details, gains):
    saved = {}
    lost = {}
    for row in details:
        if row['method'] == 'Tree' and row['rate'] == '1':
            p = row['product']
            assert saved.setdefault(p, int(row['saveA'])) == int(row['saveA'])
            assert lost.setdefault(p, -int(row['deltaA'])) == -int(row['deltaA'])
    assert len(saved) == 4
    values = {(r['product'], int(r['ref']), int(r['extra'])): Fraction(r['gain'])
              for r in gains if r['arm'] == arm}
    ratios = {Fraction(s, j) for s in saved.values() for j in range(1, s + 1)}
    for ratio in sorted(ratios | {Fraction(1), Fraction(2)}):
        slots = {p: s // ratio for p, s in saved.items()}
        loss = sum(lost.values())
        net = [sum(values[p, ref, k] for p, k in slots.items()) - loss
               for ref in range(5)]
        upper = sum(slots.values()) - loss
        assert max(net) <= upper
        yield dict(arm=arm, phase='B', cost_ratio=str(ratio),
                   extra_slots=sum(slots.values()), A_lost=loss, upper=upper,
                   mean=float(sum(net) / 5), worst=float(min(net)), best=float(max(net)))
