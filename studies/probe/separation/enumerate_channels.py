"""Exact masses, numerical nats for active and compressed records. No training."""
from collections import Counter
from itertools import product, combinations
from math import fsum, log
import json

EDGES = list(combinations(range(8), 2))
SPECIAL = [(0, 1), (2, 3), (4, 5), (6, 7)]
TOTAL = 2**9 * 200
FIELDS = ('marginal', 'joint', 'joint_r')
SIGNS = (-1, 1)


def law(mode='null', slot=0):
    """Rows name the retained information. Every entry is a mass over TOTAL."""
    if mode not in ('null', 'flip', 'replace') or slot not in range(3):
        raise ValueError('unknown single perturbation')
    out = {n: Counter() for n in ('baseline', 'baseline_r', 'full')}
    rows = [{name: Counter() for name in FIELDS} for _ in EDGES]
    for state in product(SIGNS, repeat=9):
        x, r = state[:-1], state[-1]
        h = [x[i] * x[j] for i, j in SPECIAL]
        live = h[:3]
        d = 1 if sum(live) > 0 else -1
        if mode != 'null':
            live[slot] = -live[slot] if mode == 'flip' else h[3]
        mean = 72 * (1 if sum(live) > 0 else -1) + 18 * live[0] + 6 * r
        for y in SIGNS:
            c = int(d == y)
            b = 2*c - 1
            mass = 100 + y*mean
            assert mass > 0
            out['baseline'][d, c] += mass
            out['baseline_r'][d, c, r] += mass
            out['full'][state, d, c] += mass
            for (i, j), a in zip(EDGES, rows):
                edge = x[i]*x[j]
                a['marginal'][edge*d*b] += mass
                a['joint'][d, c, edge] += mass
                a['joint_r'][d, c, edge, r] += mass
    assert all(sum(c.values()) == TOTAL for rec in [out] + rows for c in rec.values())
    return out, rows


def kl(p, q):
    assert p.keys() == q.keys()
    return fsum(v * log(v / q[k]) for k, v in p.items()) / TOTAL


def evaluate():
    null, edges = law()
    out = {'accuracy': [c['marginal'][1]/TOTAL for c in edges],
           'products': EDGES, 'events_per_law': 1024}
    for mode in ('flip', 'replace'):
        out[mode] = []
        for j in range(3):
            h, hg = law(mode, j)
            r = {k: kl(h[k], null[k]) for k in h}
            for k in FIELDS:
                r[k] = [kl(c[k], b[k]) for c, b in zip(hg, edges)]
            for suffix in ('', '_r'):
                r['gain' + suffix] = [v - r['baseline' + suffix] for v in r['joint' + suffix]]
            out[mode].append(r)
    return out


def certify(rows, field, costs):
    """Analytic primal/dual certificates. Unequal costs allowed for marginal."""
    mat = [[r[field][EDGES.index(e)]/c for e, c in zip(SPECIAL[:3], costs)] for r in rows]
    if field == 'marginal':
        inv = [1 / row[j] for j, row in enumerate(mat)]
        u = y = [x / sum(inv) for x in inv]
    else:
        assert costs == [1, 1, 1]
        u = y = [0, .5, .5]
    lower = min(sum(x*z for x, z in zip(u, row)) for row in mat)
    upper = max(sum(x*z for x, z in zip(y, col)) for col in zip(*mat))
    assert abs(upper-lower) < 1.e-11
    weights = [x/c for x, c in zip(u, costs)]
    return dict(cost=costs, observation_share=[x/sum(weights) for x in weights],
                cost_share=u, adversary=y, lower=lower, upper=upper)


def result():
    out = evaluate()
    out['robust'] = {
        mode: {k: certify(out[mode], k, [1,1,1]) for k in ('marginal', 'joint', 'gain')}
        for mode in ('flip', 'replace')}
    out['robust']['cost_stress'] = certify(out['flip'], 'marginal', [1,1,2])
    return out


if __name__ == '__main__':
    print(json.dumps(result(), indent=1, allow_nan=False))
