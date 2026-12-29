"""Independent integer likelihood and explicit predictive checks."""
import numpy as np
from prior import (EDGES, HORIZONS, OLD, SEED, X, catalogs, choices, design, evaluate,
                   likelihoods, observations)


def check():
    g, subsets = catalogs()
    d, m = design(g)
    assert len(set(map(tuple, g))) == len(g)
    rng = np.random.default_rng(SEED + 119)
    incumbent = d[:, (g == OLD).all(1)].reshape(-1)
    truths = rng.integers(len(g), size=4096)
    pred = rng.integers(len(g), size=4096)
    acc = evaluate(g, subsets, truths, pred)['accuracy']
    exact = .5 + (m[:, truths].astype(float) * d[:, pred]).mean(0) / 200
    assert np.max(np.abs(acc - exact)) < 2e-16
    assert np.all(evaluate(g, subsets, truths, truths)['accuracy'] == .905)
    # All raw input signs, all valid graph likelihood factors.
    assert set(np.unique(m)) == {-90, -54, 54, 90}
    for y in (-1, 1):
        mean = m.astype(int)
        assert np.array_equal(2 * (100 + y * mean),
                              (100 + y * (mean + 6)) + (100 + y * (mean - 6)))
    # One emitted answer does not alter reconstructed outcomes.
    def release(answer):
        return observations(np.random.default_rng(SEED + 120), truths, answer, m)
    rows = release(incumbent)
    assert np.array_equal(rows, release(-incumbent))
    # Known fit rate on released rows including private nuisance sign.
    mu = m[rows % 256, truths[:, None]].astype(int)
    rate = (np.sign(mu) == np.where(rows < 256, 1, -1)).mean()
    assert abs(rate - .905) < .005
    # Independent integer products, no packed counts or log reductions.
    row = rows[3]
    u = .4389
    products = []
    for graph in g.tolist():
        total = 1
        for t, token in enumerate(row.tolist(), 1):
            x = X[token % 256].tolist()
            y = 1 if token < 256 else -1
            votes = []
            for e in graph:
                i, j = EDGES[abs(e)-1]
                votes.append((1 if e > 0 else -1) * x[i] * x[j])
            total *= 50 + y * (36 * sorted(votes)[1] + 9 * votes[0])
            if t in HORIZONS:
                products.append(total)
    p = np.array(products, dtype=object).reshape(len(g), len(HORIZONS))
    for j, n in enumerate(HORIZONS):
        arr = m[row[:n] % 256] * np.where(row[:n, None] < 256, 1, -1)
        pack = (arr == 90).sum(0) + 33 * (arr == 54).sum(0) + 1089 * (arr == -54).sum(0)
        rank = likelihoods(n)
        weights = np.stack([rank[pack], rank[pack + subsets['neighbors'] * 33**3]], axis=1)[None]
        for name, mode in choices(weights, subsets, 'redraw', np.array([u])):
            prior = (np.where(subsets['neighbors'], 10114, 34) if name == 'mixture'
                     else np.ones(len(g), int) if name == 'open'
                     else subsets['redraw' if name == 'informed' else name])
            q = prior * p[:, j]
            ties = np.flatnonzero(q == q.max())
            assert mode[0] == ties[int(len(ties) * u)]
            w = weights[0, :, int(name == 'mixture')]
            order = w.argsort()
            q, w = q[order], w[order]
            ok = q > 0
            q, w = q[ok], w[ok]
            assert np.array_equal(np.sign(np.diff(q)), np.sign(np.diff(w)))
    print('Exact ranks and ties verified for 5 policies and 3 prefixes.')
    print('4096 prediction audits, 131072 delayed releases, true fresh fit', rate)


if __name__ == '__main__':
    check()
