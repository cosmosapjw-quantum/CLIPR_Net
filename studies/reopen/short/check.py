"""Independent exact and numerical checks. No labelled edge is used by the alarm."""
import json
from itertools import product, combinations
from fractions import Fraction as F
from pathlib import Path
import numpy as np
import alarms as a


def calibration():
    # Integer arithmetic over signs. The held pair has positive orientation
    # after relabelling. Both arrangements of the two remaining roles occur.
    x = np.array(list(product((-1, 1), repeat=9)), np.int64)
    held = a.votes(x)
    count = 0
    for j in range(3):
        target = held[:, j]
        m = (54, 36, 36)[j]
        extra = np.setdiff1d(np.arange(8), [2*j, 2*j+1])
        other = [k for k in range(3) if k != j]
        control = sum(held[:, k]*(54 if k == 0 else 36) for k in other)+6*x[:, -1]
        assert target @ control == 0
        for b in combinations(extra, 2):
            for c in combinations(sorted(set(extra)-set(b)), 2):
                for s, t in product((-1, 1), repeat=2):
                    u, w = s*x[:, b[0]]*x[:, b[1]], t*x[:, c[0]]*x[:, c[1]]
                    mu = 72*np.where(u+w+target > 0, 1, -1) + 18*(target if j == 0 else u)+6*x[:, -1]
                    assert target @ mu == len(x)*m
                    count += 1
        for y in (-1, 1):
            h = a.factors(held, x[:, -1], np.full(len(x), y))[:, j]
            ref = (10000-m*target*(100*y-control/(2 if j == 0 else 1)))/(10000-m*m)
            assert abs(h-ref).max() < 2e-15
    return count


def explicit():
    gen = np.random.default_rng(87)
    w = np.zeros(4)
    products = np.ones((a.K, 4))
    err = 0
    for i in range(a.T):
        lr = gen.uniform(.6, 1.4, size=4)
        wealth = a.step(i, w, lr)
        products[:i+1] *= lr
        err = max(err, np.max(abs(wealth-products.mean(0))))
    assert err < 1e-12
    return float(err)


def passage(p=F(68, 100), n=16):
    # Fixed start, marginal channel. Exact forward masses versus free-path
    # enumeration using the production multiplier and sign outputs.
    q = F(1, 2)
    h = {0: F(1)}
    prob = F(0)
    for t in range(1, n+1):
        nex = {}
        for k, mass in h.items():
            for step, weight in ((0, 1-p), (1, p)):
                j = k+step
                if (q/p)**j * ((1-q)/(1-p))**(t-j) >= 60:
                    prob += weight*mass
                else:
                    nex[j] = nex.get(j, F(0))+weight*mass
        h = nex
    assert prob + sum(h.values()) == 1
    bits = ((np.arange(2**n)[:, None] >> np.arange(n)) & 1)
    v = np.ones((len(bits), 3))
    wealth = np.ones(len(bits))
    hit = np.zeros(len(bits), dtype=bool)
    for y in (2*bits-1).T:
        wealth *= a.factors(v, np.ones(len(bits)), y, 0)[:, 1]
        hit |= wealth >= 60
    assert hit.any()
    k = bits[hit].sum(1)
    obs = np.sum(float(p)**k * float(1-p)**(n-k))
    assert abs(float(prob)-obs)<1e-15
    return float(prob)


if __name__ == '__main__':
    print('orientations', calibration(), 'max_error', explicit(), 'fixed_hit', passage())
    result = json.loads(Path(__file__).with_name('alarms.json').read_text())
    for scene, stats in result['counts'].items():
        assert stats['mixture']['stable_any'] < a.N*.06
        for name in a.METHODS:
            data = stats[name]
            print(scene, name, data['stable_any'], data.get('premature_any', '-'),
                  [data[str(h)]['timely_any'] for h in a.H if str(h) in data],
                  (data.get('64') or {}).get('total_capped'))
        if scene != 'steady':
            print('discordant at H=64', stats['paired_mixture_vs_marginal']['64'])
    for scene, stats in result['counts'].items():
        if scene == 'steady':
            continue
        for h in map(str, a.H):
            gained, lost = stats['paired_mixture_vs_marginal'][h]
            assert stats['mixture'][h]['timely_any'] - stats['marginal'][h]['timely_any'] == gained-lost
            for method in a.METHODS:
                v = stats[method][h]
                assert 0 <= v['timely_all'] <= v['timely_any'] <= a.N
                saved = a.N*int(h)-v['total_capped']
                assert v['timely_any'] <= saved <= (int(h)-a.LAG)*v['timely_any']
