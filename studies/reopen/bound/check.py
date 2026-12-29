"""Independent finite enumerations and grid regression. Run with python check.py."""
import itertools as it
import json
import math
from collections import Counter
from fractions import Fraction as F
from pathlib import Path

import numpy as np

import limits


def combinatorics():
    edges = list(it.combinations(range(8), 2))
    matches = [p for p in it.combinations(edges, 3) if len(set(sum(p, ()))) == 6]
    assert len(matches) == 420
    old = {((0, 1), 1), ((2, 3), 1), ((4, 5), 1)}
    overlap = Counter(len(set(zip(m, s)) & old)
                      for m in matches for s in it.product((-1, 1), repeat=3))
    assert sum(overlap.values()) == 3360 and overlap[0] == 3360-540+36-1
    print("signed overlap counts", dict(sorted(overlap.items())))
    x = np.array(list(it.product((-1, 1), repeat=9)))
    h = x[:, :6:2] * x[:, 1:6:2]
    mu = 72*np.sign(h.sum(axis=1))+18*h[:, 0]+6*x[:, -1]
    coeff = [sum(x[:, i]*x[:, j]*mu)/len(x) for i, j in edges]
    assert sorted(coeff) == [0]*25+[36, 36, 54]
    assert np.mean(abs(mu)) == 81
    rows = Counter()
    for value in map(int, mu):
        for sign in (-1, 1):
            rows[F(100, 100+sign*value)] += F(100+sign*value, 200*len(x))
    assert rows == limits.atoms("fair")


def exact(kind, m):
    law = limits.atoms(kind)
    for i in range(dict(weak=4, role=3, fair=1)[kind]):
        assert limits.atoms(kind, i) == law
    test = limits.bounds(law, (m,), .002, 3)[0]
    for n in range(4):
        products = Counter()
        for sequence in it.product(law, repeat=n):
            products[math.prod(sequence)] += math.prod(law[w] for w in sequence)
        # Minimize directly over all breakpoints using exact rationals.
        best = min(g/F(m) + sum(p*max(0, 1-g*w) for w, p in products.items())
                   for g in (F(1, z) for z in products))
        assert -1e-12 <= test[n]-float(best) <= .00051*math.sqrt(n)+1e-12
        if n <= 1:
            assert best <= F(2**n, m)
    print(kind, m, "n=0..3 exact rational comparison passed")


def grid():
    reference = json.loads(Path(__file__).with_name("limits.json").read_text())["ceiling"]
    coarse = limits.evidence(.004)["ceiling"]
    differences = []
    for t, row in coarse.items():
        for when, outcomes in row.items():
            finer = reference[str(t)][when]
            for k, v in outcomes.items():
                if k == "rounding_max_gap":
                    continue
                diff = v-finer[k]
                assert -finer["rounding_max_gap"]-2e-9 <= diff <= outcomes["rounding_max_gap"]+2e-9
                differences.append(abs(diff))
    for t in range(1, 129):
        w = limits.visits(t)
        assert abs(w.sum()-1) < 1e-12
        assert abs(w @ np.arange(len(w))-max(0, t-2)/3) < 1e-11
    print("largest absolute change on refining 0.004 to 0.002", max(differences))


if __name__ == "__main__":
    combinatorics()
    for family, size in (("fair", 3360), ("role", 3), ("weak", 4)):
        exact(family, size)
    grid()
