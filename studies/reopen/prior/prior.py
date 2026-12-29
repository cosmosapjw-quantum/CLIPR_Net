"""Conditional graph experiment. Run with Python 3.12 and NumPy 2.x."""
import json
from itertools import combinations, product
from pathlib import Path

import numpy as np

SEED = 758503
TRIALS = 3072
HORIZONS = (8, 16, 32)
EDGES = np.array(list(combinations(range(8), 2)))
IDX = {tuple(v): i + 1 for i, v in enumerate(EDGES)}
OLD = np.array([IDX[0, 1], IDX[2, 3], IDX[4, 5]])
SPARE = IDX[6, 7]
X = np.array(list(product((-1, 1), repeat=8)), dtype=np.int8)


def catalogs():
    rows = []
    for abc in combinations(range(1, 29), 3):
        if len(set(EDGES[np.array(abc) - 1].flat)) < 6:
            continue
        for d in abc:
            for signs in product((-1, 1), repeat=3):
                e = [d] + [i for i in abc if i != d]
                rows.append([i * s for i, s in zip(e, signs)])
    g = np.array(rows, dtype=np.int16)
    d = g[:, 0] == OLD[0]
    b = (g[:, 1:] == OLD[1]).any(1)
    c = (g[:, 1:] == OLD[2]).any(1)
    near = d.astype(int) + b + c >= 2
    groups = dict(locked=d & b, neighbors=near,
                  one=near & (np.abs(g) == SPARE).any(1),
                  redraw=~np.isin(np.abs(g), OLD).any(1))
    assert [len(g)] + [int(k.sum()) for k in groups.values()] == [10080, 12, 34, 6, 7248]
    return g, groups


def design(g):
    left, right = EDGES[np.abs(g) - 1].transpose(2, 0, 1)
    votes = X[:, left] * X[:, right] * np.sign(g)
    decision = np.sign(votes.sum(2))
    mean = 72 * decision + 18 * votes[:, :, 0]
    return decision.astype(np.int8), mean.astype(np.int8)


def observations(rng, truth, d, mean):
    """One prediction per row. Return only (X index,Y) at t+2."""
    shape = (len(truth), max(HORIZONS))
    x = rng.integers(256, size=shape)
    r = 2 * rng.integers(2, size=shape) - 1
    cut = 100 + 6 * r + mean[x, truth[:, None]]
    assert np.all((cut >= 4) & (cut <= 196))
    y = 2 * (rng.integers(200, size=shape) < cut) - 1
    C = np.zeros((len(truth), shape[1] + 2), dtype=bool)
    C[:, 2:] = d[x] == y
    released = d[x] * (2 * C[:, 2:] - 1)
    assert np.array_equal(released, y)
    return x + 256 * (released < 0)


def likelihoods(n):
    # Raw factors after r is integrated out. Encode counts in base 33.
    keys = []
    for a in range(n + 1):
        for b in range(n - a + 1):
            for c in range(n - a - b + 1):
                L = 95**a * 77**b * 23**c * 5**(n - a - b - c)
                code = a + b * 33 + c * 1089
                keys.extend([(L * 34, code), (L * 10114, code + 33**3)])
    rank = {p: j for j, p in enumerate(sorted(set(p for p, _ in keys)))}
    table = np.full(2 * 33**3, -1, np.int16)
    for p, i in keys:
        table[i] = rank[p]
    return table


def choices(weights, groups, kind, u):
    for name in ('locked', 'neighbors', 'informed', 'open', 'mixture'):
        ids = None
        if name in ('open', 'mixture'):
            w = weights[:, :, int(name == 'mixture')]
        else:
            ids = np.flatnonzero(groups[kind if name == 'informed' else name])
            w = weights[:, ids, 0]
        ties = w == w.max(1, keepdims=True)
        k = ties.sum(1)
        # Uniform among tied graph modes. Use common uniforms within trial.
        indices = np.flatnonzero(ties)
        j = indices[k.cumsum() - k + (u * k).astype(int)] % w.shape[1]
        yield name, j if ids is None else ids[j]


def evaluate(g, groups, truth, pred):
    target, model = g[truth], g[pred]
    match = target[:, :, None] == model[:, None, :]
    hit = match.any(2)
    same = np.abs(target[:, :, None]) == np.abs(model[:, None, :])
    signed = (2 * hit.astype(int) - same.any(2))
    union = np.sort(EDGES[np.abs(g) - 1].reshape(len(g), 6), axis=1)
    same6 = (union[truth] == union[pred]).all(1)
    s6 = same6 * np.sign(target * model).prod(1)
    score = (200 + signed @ [54, 36, 36] + 36 * s6) / 400
    return dict(exact=truth == pred, support=hit.all(1), dominant=match[:, 0, 0],
                overlap=hit.any(1), near=groups['neighbors'][pred], accuracy=score)


def summarize(arr):
    a = arr.astype(float)
    return [round(float(a.mean()), 8), round(float(a.std(ddof=1) / len(a)**.5), 8)]


def experiment():
    g, groups = catalogs()
    d, mean = design(g)
    incumbent = d[:, (g == OLD).all(1)].reshape(-1)
    # Index by X plus one bit marking a negative Y.
    m = np.concatenate([mean, -mean], axis=0)
    code = np.zeros_like(m, dtype=np.int32, order='C')
    code[m == 90], code[m == 54], code[m == -54] = 1, 33, 1089
    assert (code[m == -90] == 0).all()
    offset = groups['neighbors'].astype(np.int32) * 33**3
    lookup = {n: likelihoods(n) for n in HORIZONS}
    summary = dict(seed=SEED, trials_per_family=TRIALS, horizons=HORIZONS,
                   columns=['mean', 'Monte Carlo standard error'], data={})
    for l, kind in enumerate(('one', 'redraw')):
        rng = np.random.default_rng(SEED + l)
        truth = rng.choice(np.flatnonzero(groups[kind]), size=TRIALS)
        rows = observations(rng, truth, incumbent, mean)
        U = rng.random((TRIALS, len(HORIZONS)))
        records = {n: {} for n in HORIZONS}
        for lo in range(0, TRIALS, 32):
            sub = slice(lo, lo + 32)
            packed = np.zeros((32, len(g)), np.int32)
            for t, row in enumerate(rows[sub].T, 1):
                packed += code[row]
                if t not in HORIZONS:
                    continue
                w = np.stack([lookup[t][packed], lookup[t][packed + offset]], axis=2)
                assert w.min() >= 0
                for name, out in choices(w, groups, kind, U[sub, HORIZONS.index(t)]):
                    records[t].setdefault(name, []).append(out)
        summary['data'][kind] = {}
        for n, policy in records.items():
            metrics = {k: evaluate(g, groups, truth, np.concatenate(v)) for k, v in policy.items()}
            assert not metrics['locked']['exact'][~groups['locked'][truth]].any()
            if kind == 'redraw':
                assert not metrics['neighbors']['exact'].any()
            report = {k: {m: summarize(a) for m, a in score.items()} for k, score in metrics.items()}
            for other in ('locked', 'neighbors', 'open'):
                report['mixture_minus_' + other] = {
                    m: summarize(a.astype(float) - metrics[other][m]) for m, a in metrics['mixture'].items()}
            summary['data'][kind][n] = report
    return summary


if __name__ == '__main__':
    out = json.dumps(experiment(), sort_keys=True, indent=2) + '\n'
    target = Path(__file__).with_name('results.json')
    if target.exists():
        assert target.read_text() == out
        print('Exact result replay')
    else:
        target.write_text(out)
        print('Created results.json')
