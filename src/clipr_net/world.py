"""Simulator boundary. Only explicit selected action feedback crosses this boundary."""

import numpy as np

from .decision import ARMS as K
from .decision import BITS, N

T, D, B, n, d = 4096, 8, 16, 128, 6
X = (BITS * 2 - 1).astype("float32")


def schedule(seed, n, b):
    rng = np.random.default_rng([seed, b, 123])
    x = rng.integers(N, size=T)
    u = rng.random(T)
    slots = rng.permutation(T - D)[: K * n].reshape(K, n)
    return x, u, np.sort(slots, 1)


def environment(seed, variant):
    rng = np.random.default_rng([seed, 42])

    def draw():
        while True:
            m = rng.choice(d, 3, replace=False)
            signs = rng.choice([-1, 1], 3)
            v = X[:, m] * signs
            if variant == "mux":
                r = np.where(v[:, 0] > 0, v[:, 1], v[:, 2])
            else:
                order = rng.integers(1, 4)
                r = np.prod(v[:, :order], axis=1)
            if all(abs((s * r).mean()) < 0.99 for s in seen):
                seen.append(r)
                return r

    seen = []
    a, b, c, e, h = [draw() for _ in range(5)]
    perm = rng.permutation(K)

    # One duplication becomes two other functions, a reversal, and one unchanged arm.
    def block(v):
        z = 0.5 + 0.35 * np.stack(v)[perm].astype(float)
        return np.vstack([np.full(N, 0.60), z])

    A = block([a, a, b, c])
    H = block([-a, e, h, c])
    Z = block([a * 0] * K)
    # No schedules, permutation ids, or phase labels are passed into learners.
    return [A] * 4 + [H] * 5 + [Z] * 3 + [A] * 4


def world(seed, kind):
    fst = environment(seed, "mux" if kind == "mux" else "main")[0]
    rng = np.random.default_rng([131, seed])
    dense = np.vstack([np.full(64, 0.6), 0.5 + 0.35 * rng.choice([-1, 1], (4, 64))])
    null = fst.copy()
    null[1:] = 0.5
    if kind == "reverse":
        dense = fst.copy()
        dense[1:] = 1 - fst[1:]
    if kind == "null":
        return np.stack([fst, dense, null, fst]), [
            3 * T + 1301,
            8 * T + 1753,
            11 * T + 2903,
        ]
    if kind == "indep":
        fst = dense
    if kind == "fixed":
        dense = fst
    return np.stack([fst, dense, fst]), [4 * T + 1301, 10 * T + 1753]


def block(seed, b, table, probabilities, cuts):
    x, u, slots = schedule(seed, n, b)
    act = table[x]
    act[slots] = np.arange(1, K + 1)[:, None]
    phase = np.searchsorted(cuts, np.arange(T) + b * T, side="right")
    outcome = (u < probabilities[phase, act, x]).astype("int64")
    # Block updates use only probe bits released by the next block boundary.
    assert slots.max() + D < T
    return x[slots], outcome[slots], int(outcome.sum())
