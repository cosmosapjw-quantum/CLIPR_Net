"""Role-wise alarms on one frozen calibrated region. Python 3 and NumPy."""
import json
from itertools import product
from pathlib import Path
import numpy as np

N, K, LAG, SEED = 8192, 64, 2, 712873
H = (16, 32, 64, 128)
T = K-1+H[-1]
LAWS = dict(steady=(), strong=(0,), weak=(1,), invert=(1,), redraw=(0, 1, 2))
METHODS = ('marginal', 'mixture', 'fast')
M = np.array([.54, .36, .36])
S = np.array([.50, 1., 1.])


def votes(x):
    return x[:, 0:6:2] * x[:, 1:6:2]


def majority(v):
    return np.sign(v.sum(1)).astype(np.int16)


def law(x, v, kind):
    new = v.copy()
    if kind in ('strong', 'weak'):
        new[:, LAWS[kind][0]] = x[:, 6] * x[:, 7]
    elif kind == 'invert':
        new[:, 1] *= -1
    elif kind == 'redraw':
        new = x[:, :3] * x[:, 4:7]
    else:
        assert kind == 'steady'
    return 72 * majority(new) + 18 * new[:, 0] + 6 * x[:, 8]


def factors(v, r, y, s=S):
    # The subtraction below removes the tested sign from its own control.
    b = (v @ M + .06 * r)[:, None] - M*v
    return (1 - M*v*(y[:, None] - s*b))/(1 - M*M)


def grid():
    x = np.array(list(product((-1, 1), repeat=9)))
    v = votes(x)
    out = {}
    for name, broken in LAWS.items():
        mu = law(x, v, name)
        logs = []
        for s in (0., .25, .5, .75, 1.):
            e = np.zeros(3)
            a = np.zeros(3)
            for sign in (-1, 1):
                p = (100+mu*sign)[:, None]/(200*len(x))
                l = factors(v, x[:, 8], np.full(len(x), sign), s)
                assert l.min() > 0
                a += (p*l).sum(0)
                e += (p*np.log(l)).sum(0)
            stable = sorted(set(range(3))-set(broken))
            assert np.allclose(a[stable], 1, atol=2e-13, rtol=0)
            logs.append(e.round(10).tolist())
        out[name] = logs
    return out


def step(t, a, lr):
    a += int(t < K)
    a *= lr
    return (a + max(K-1-t, 0)) / K


def simulate(name):
    gen = np.random.default_rng(SEED)
    onset = gen.integers(K, size=N)
    first = np.full((3, N, 3), T, dtype=np.int16)
    slow = np.zeros((2, N, 3))
    fast = np.zeros((N, 3))
    fifo = []
    for now in range(T):
        if len(fifo) == LAG:
            t, v, r, d, c, visit = fifo.pop(0)
            assert t + LAG == now
            y = d * (2*c - 1)
            lr = np.stack([factors(v, r, y, 0), factors(v, r, y)])
            lr[:, ~visit] = 1
            wealth = step(t, slow, lr)
            fast = np.maximum(1, fast) * lr[1]
            crossed = (wealth[0] >= 60, wealth.mean(axis=0) >= 60, fast >= 10)
            for i, mask in enumerate(crossed):
                first[i][mask & (first[i] == T)] = now
        x = gen.integers(2, size=(N, 9), dtype=np.int16)*2 - 1
        v, r = votes(x), x[:, -1]
        d = majority(v)
        visit = gen.integers(3, size=N) == 0
        mu = np.where(visit & (now >= onset), law(x, v, name), law(x, v, 'steady'))
        y = np.where(gen.integers(200, size=N) < 100 + mu, 1, -1)
        fifo.append((now, v, r, d, y == d, visit))
    changes = LAWS[name]
    stable = sorted(set(range(3))-set(changes))
    out = {}
    hits = {}
    for method, alarm in zip(METHODS, first):
        out[method] = dict(stable_any=int((alarm[:, stable] < T).any(1).sum()),
                           by_edge=int_vector((alarm < T).sum(0)))
        if not changes:
            continue
        rel = alarm[:, changes] - onset[:, None]
        out[method]['premature_any'] = int((rel < LAG).any(1).sum())
        hits[method] = {}
        for h in H:
            delays = np.where((rel >= LAG) & (rel < h), rel, h).min(1)
            hit = delays < h
            hits[method][h] = hit
            out[method][h] = dict(timely_any=int(hit.sum()), total_capped=int(delays.sum()),
                                  timely_all=int(((rel >= LAG) & (rel < h)).all(1).sum()))
    if changes:
        out['paired_mixture_vs_marginal'] = {}
        for h in H:
            a, b = hits['mixture'][h], hits['marginal'][h]
            out['paired_mixture_vs_marginal'][h] = [int((a & ~b).sum()), int((b & ~a).sum())]
    return out


def int_vector(v):
    return [int(x) for x in v]


if __name__ == '__main__':
    result = dict(paths=N, seed=SEED, ticks=T, lag=LAG, starts=K,
                  grid_s0_to_1_step_025=grid(), counts={k: simulate(k) for k in LAWS})
    Path(__file__).with_name('alarms.json').write_text(json.dumps(result, indent=2)+'\n')
