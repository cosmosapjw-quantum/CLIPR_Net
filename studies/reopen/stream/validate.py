"""Scalar audit of the native challenge() interface. Independent of PyTorch."""
import ctypes as ct
import collections
import itertools
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np


pairs = dict(enumerate(itertools.combinations(range(8), 2), 1))
initial = ((1, -14, 23), (-3, 10, 28))
index = np.repeat(np.arange(2, dtype=np.int32), 48)
source = Path(__file__).resolve().parents[3]/'extensions/discovery/src/clipr_discovery/reopen.cpp'


def sign(v):
    return 1 if v >= 0 else -1


def lookup():
    logs = [[], []]
    for r, c, b, a in itertools.product((-1, 1), repeat=4):
        p = (100 + 72 * sign(a+b+c) + 18*a + 6*r) / 200
        for side, value in enumerate((1-p, p)):
            logs[side].append(round(1e6 * math.log(value)))
    return np.asarray(logs, dtype=np.int32)


def votes(row):
    obj = {abs(int(e))-1: sign(e) for e in row[2:]}
    return {s*k:s*obj[i]*obj[j] for k, (i, j) in pairs.items() for s in (1, -1)}


def disjoint(g):
    return len({n for e in g for n in pairs[abs(e)]}) == 6


def key(g):
    return (g[0], *sorted(g[1:]))


class State:
    def __init__(self, g, mode, limit):
        self.mode, self.home, self.limit = mode, g, limit
        self.history = []
        self.sizes = set()
        self.assign(g, 0)

    def assign(self, g, why):
        self.graph, self.reason, self.bank = g, why, {}
        if self.mode < 2:
            return
        self.propose(self.home, 1)
        for k in ([2] if self.mode == 2 else range(3)):
            for e in pairs:
                for edge in (e, -e):
                    candidate = (*g[:k], edge, *g[k+1:])
                    if disjoint(candidate):
                        self.propose(candidate, 2)
        if self.mode >= 3:
            self.propose((g[1], g[0], g[2]), 3)
            self.propose((g[2], g[1], g[0]), 3)
        self.sizes.add(len(self.bank))

    def propose(self, g, src):
        if key(g) != key(self.graph):
            self.bank.setdefault(key(g), (g, src, len(self.history), 0))

    def release(self, vote, r, y, table):
        def score(g):
            i = sum(f for f, val in zip((1, 2, 4, 8), (vote[g[0]], vote[g[1]], vote[g[2]], r)) if val > 0)
            return int(table[int(y > 0), i])
        self.history.append((vote, y))
        current = score(self.graph)
        contenders = []
        for name, (g, src, first, wealth) in self.bank.items():
            wealth = max(0, wealth + score(g)-current)
            self.bank[name] = (g, src, first, wealth)
            delta = wealth - (self.limit*3//5 if src == 1 else self.limit)
            if delta >= 0:
                contenders.append((delta, g, src))
        if contenders:
            _, other, why = max(contenders, key=lambda row: row[0])
            self.assign(other, why)
        n = len(self.history)
        if self.mode not in (1, 4, 5) or n < 32 or n % 4:
            return
        # Direct sum over the entire suffix, no shared ring buffer logic.
        sums = {e:sum(v[e]*z for v, z in self.history[-32:]) for e in pairs}
        chosen = []
        for _ in range(3):
            e = max(sums, key=lambda j: abs(sums[j]))
            chosen.append(e*sign(sums[e]))
            sums = {k:v for k, v in sums.items() if set(pairs[k]).isdisjoint(pairs[e])}
        if self.mode == 1:
            self.graph = tuple(chosen)
        else:
            self.bank = {k:v for k, v in self.bank.items() if v[1] != 4 or n-v[2]<32}
            self.propose(tuple(chosen), 4)


def reference(rows, y, table, mode, limit):
    states = [State(g, mode, limit) for g in initial]
    pending = collections.deque()
    result = []
    if mode >= 2:
        assert all(len(s.bank) == (11 if mode == 2 else 35) for s in states)
    for t, row in enumerate(rows):
        if t >= 2:
            target, report, r, prediction = pending.popleft()
            bit = int(prediction == y[t-2])
            if mode:
                decoded = prediction*(2*bit-1)
                assert decoded == y[t-2]
                target.release(report, r, decoded, table)
        st = states[int(index[row[0]])]
        v = votes(row)
        idx = int(''.join('1' if z>0 else '0' for z in (row[1], *(v[e] for e in reversed(st.graph)))), 2)
        d = 1 if table[1, idx] >= table[0, idx] else -1
        initial_d = d
        if mode == 5:
            def mean(slot):
                return math.exp(int(table[1,slot])/1e6)-math.exp(int(table[0,slot])/1e6)
            terms = [mean(idx)]
            for g, _, _, wealth in st.bank.values():
                ix = 8*int(row[1] > 0) + sum((2**k) for k,e in enumerate(g) if v[e] > 0)
                factor = math.exp(min(110, wealth//100000)/10-5)
                terms.append(factor*mean(ix))
            d = sign(math.fsum(terms))
        result.append((d, *st.graph, st.reason, int(d!=initial_d)))
        pending.append((st, v, row[1], d))
    return result


def build(path):
    out = str(path/'challenge.so')
    subprocess.run(['g++', '-std=c++17', '-O3', '-Werror', '-Wall', '-Wextra', '-fPIC', '-shared',
                    str(source), '-o', out], check=True)
    f = ct.CDLL(out).challenge
    f.restype = None
    a, b = ct.c_void_p, ct.c_int
    f.argtypes = [a,b,a,a,a,b,b,b,b,a,a]
    return f


def kernel(f, rows, y, table, mode, limit):
    out = np.zeros(y.shape, np.uint32)
    graph = np.array(initial, np.int32)
    f(graph.ctypes.data, len(graph), index.ctypes.data, rows.ctypes.data,
      y.ctypes.data, *y.shape, mode, limit, table.ctypes.data, out.ctypes.data)
    return out


def unpack(raw):
    x = int(raw)
    return (2*(x & 1)-1, *((x >> k & 63)-28 for k in (1, 7, 13)), (x >> 19) & 7, x >> 22)


def data():
    rng = np.random.default_rng(19761)
    n, t = 6, 448
    rows = np.empty((n, t, 10), dtype=np.int8)
    y = np.empty((n, t), dtype=np.int8)
    alternatives = ((1, -14, 28), (-28, -14, 23), (4, -11, 17), (-14, 1, 23), (-1, 14, -23), (4, -11, 17))
    assert all(disjoint(g) for g in (*initial, *alternatives))
    for p, alt in enumerate(alternatives):
        for i in range(t):
            j = int(p == 5 and rng.random() < .42)
            row = rows[p, i]
            row[0] = rng.integers(48)+48*j
            row[1] = rng.choice((-1, 1))
            row[2:] = rng.permutation(np.arange(1,9)) * rng.choice((-1, 1), size=8)
            g = alt if 64 <= i < 280 and not j else initial[j]
            v = votes(row)
            a, b, c = [v[e] for e in g]
            mu = 72*sign(a+b+c)+18*a+6*int(row[1])
            y[p,i] = 1 if rng.integers(200)<100+mu else -1
    return rows,y


def main(f):
    rows, y = data()
    table = lookup()
    total = interventions = 0
    observed = set()
    overrides = 0
    for mode in range(6):
        for threshold in ((11_000_000,) if mode == 5 else (5_000_000, 8_000_000)):
            out = kernel(f, rows, y, table, mode, threshold)
            for p in range(len(rows)):
                expected = reference(rows[p], y[p], table, mode, threshold)
                for t, (r, value) in enumerate(zip(out[p], expected)):
                    assert unpack(r) == value, (mode, threshold, p, t, unpack(r), value)
                    total += 1
                    observed.add(value[-2])
                    overrides += value[-1]
            if mode == 5:
                # At a common threshold the override may change the answer,
                # never the reconstructed label, graph, or source.
                hard = kernel(f, rows, y, table, 4, threshold)
                override = (out >> 22)
                assert np.array_equal((out ^ hard) & 1, override)
                assert np.array_equal(out & 0x3ffffe, hard & 0x3ffffe)
                assert np.any(override[:, :-2])
                changed = override.astype(bool)
                actual = np.where((out & 1)>0, 1, -1) == y
                old = np.where((hard & 1)>0, 1, -1) == y
                assert int(actual.sum())-int(old.sum()) == int((2*actual[changed]-1).sum())
            for k in (0, 1, 31, 64, 170, 280, 375, 446):
                altered = y.copy()
                altered[:, k:] *= -1
                future = kernel(f, rows, altered, table, mode, threshold)
                assert np.array_equal(out[:, :k+2], future[:, :k+2])
                interventions += len(rows)
    assert observed.issuperset({0, 1, 2, 3})
    # All logits tied. All moments exactly zero starting with the first update.
    rows[:,:,:] = [0,1,1,2,3,4,5,6,7,8]
    y[:,::2],y[:,1::2] = 1,-1
    for mode in range(6):
        out = kernel(f, rows, y, np.zeros_like(table), mode, 5_000_000)
        assert np.all((out & 1)==1)
        assert all(unpack(u)[1:4] == ((1,14,23) if mode == 1 and i>=33 else initial[0])
                   for i,u in enumerate(out[0]))
    # Exact threshold and equal score for multiple passing challengers.
    # Every sign is positive except the incumbent's second vote, code 13.
    bonus = np.zeros_like(table)
    bonus[0,13] = -5_000_000
    y.fill(-1)
    for mode in (2,3,4,5):
        out = kernel(f, rows, y, bonus, mode, 5_000_000)
        assert unpack(out[0,1]) == (1,1,-14,23,0,0)
        first = (1,-14,-23) if mode == 2 else (-1,-14,23)
        assert unpack(out[0,2]) == (1,*first,2,0)
    print('initial bank sizes 11/35, first rolling update at tick 33, all ties verified')
    print('records',total,'future perturbations',interventions,'modes 6','overrides',overrides,'sources',sorted(observed))


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(build(Path(tmp)))
