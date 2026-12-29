"""Finite-window converse. Run python limits.py > limits.json on a CPU with NumPy."""
import itertools as it
import json
import math
from collections import Counter
from fractions import Fraction as F

import numpy as np

HORIZONS = (16, 32, 64, 128)
N = max(HORIZONS) - 2


def atoms(kind, state=0):
    """Law under truth of Q(y|x)/P(y|x). Units are hundredths before division."""
    rows = Counter()
    for a, b, c, f, r in it.product((-1, 1), repeat=5):
        def response(h, j, k):
            return (72 if h + j + k > 0 else -72) + 18*h + 6*r

        if kind == "weak":
            cand = [response(a, old, flip*f) for old in (b, c) for flip in (-1, 1)]
        elif kind == "role":
            cand = [response(a, b, c), response(b, a, c), response(c, a, b)]
        elif kind == "fair":
            cand = [response(a, b, c)]
        else:
            raise ValueError(kind)
        mu = cand[state]
        nu = 0 if kind == "fair" else F(sum(cand), len(cand))
        for y in (-1, 1):
            rows[F(100+y*nu, 100+y*mu)] += F(100+y*mu, 200*32)
    assert sum(rows.values()) == sum(w*p for w, p in rows.items()) == 1
    return rows


def bounds(rows, sizes, delta, nmax=N):
    """Conditional success ceilings with positive expectation-preserving rounding."""
    if not (0 < delta <= 0.02 and 0 <= nmax <= N and min(sizes) >= 2):
        raise ValueError("unsupported grid, sample size or target")
    weights = Counter()
    for w, mass in rows.items():
        k = math.floor(math.log(w)/delta)
        upper = math.expm1(math.log(w)-k*delta)/math.expm1(delta)
        weights[k] += float(mass)*(1-upper)
        weights[k+1] += float(mass)*upper
    lo, hi = min(weights), max(weights)
    grid = np.exp(np.arange(lo*nmax, hi*nmax+1)*delta)
    assert lo < 0 < hi and np.isfinite(grid).all()
    out = np.empty((nmax+1, len(sizes)))
    budget = 1/np.array(sizes, float)
    current = np.array([1.])
    for n in range(nmax+1):
        if n:
            prev = current
            current = np.zeros(len(prev)+hi-lo)
            for k, prob in weights.items():
                if prob:
                    current[k-lo:k-lo+len(prev)] += prob*prev
        start = lo*(n-nmax)
        w = grid[start:start+len(current)]
        spend = np.cumsum(current*w)
        assert abs(spend[-1]-1) < 1e-11
        j = np.searchsorted(spend, budget)
        cumulative = np.cumsum(current)
        assert abs(cumulative[-1]-1) < 1e-11
        out[n] = cumulative[j] - (spend[j]-budget)/w[j]
    return out.T


def contract(delta):
    g, full, edge, signs = bounds(atoms("fair"), (3360, 10080, 56, 8), delta)
    role, = bounds(atoms("role"), (3,), delta)
    weak, = bounds(atoms("weak"), (4,), delta)
    edge = np.minimum(edge, role)
    full = np.minimum(full, np.minimum(g, edge))
    return dict(graph=g, state=full, dominant=edge, role_given_graph=role,
                survival_sign_only=signs, weak_swap=weak)


def visits(T, p=1/3):
    previous = max(0, T-2)
    return np.array([math.comb(previous, n)*p**n*(1-p)**(previous-n)
                     for n in range(previous+1)] + [0.]*(N-previous))


def entropy(p):
    return -p*math.log2(p)-(1-p)*math.log2(1-p)


def evidence(delta=.002):
    tab = contract(delta)
    gap = np.sqrt(np.expm1(np.arange(N+1)*math.log1p(math.sinh(delta/2)**2)))/2
    tab["rounding_max_gap"] = gap
    result = {}
    for T in HORIZONS:
        pooled = sum(visits(t) for t in range(1, T+1))/T
        result[T] = {when: {name: round(float(values @ weight), 9)
                            for name, values in tab.items()}
                     for when, weight in (("last", visits(T)), ("pooled", pooled))}
    return dict(delta=delta, lag=2, region_probability=1/3,
                bits_per_full_redraw_report=entropy(.53)-sum(
                    float(p)*entropy(.5/float(w)) for w, p in atoms("fair").items()),
                ceiling=result)


if __name__ == "__main__":
    print(json.dumps(evidence(), indent=2))
