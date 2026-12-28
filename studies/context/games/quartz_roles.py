"""Two paid nominee observations per pair of independent archived positions.

Usage: with NumPy installed, run python quartz_roles.py /path/to/Quartz.
Regenerate with one BLAS thread. Reads frozen data, never fits on audited positions.
"""
import gzip
import hashlib
import importlib.util
import json
import struct
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np


QUARTZ = "362a7d2b6ce46e55cade003a487def94212961b7"
MANIFESTS = dict(reply="16fcb847ccce273aee8323fef63f01c0f75b66826b09b3259403b699bfa4f1f8",
                 access="f0b089f28822de2af42a6154d04841a3b9ff9a8e6a95f854617faf67f9870002")
RULES = "ea008e84e5433ca3116cd70fe66be034fa657ddd901fc988cac74572b6f252b0"
SEEDS = range(291201, 291209)
PRIMARY = ('split', 'gap', 'direct', 'profiles', 'conditional')
EXPLORATORY = ('logit_then_geometry', 'gap_then_logit')


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Input mismatch: {path.name}")
    return data


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def rules_from(root):
    p = root/"depth"/"rules.py"
    checked(p, RULES)
    spec = importlib.util.spec_from_file_location("quartz_archived_rules", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def canonical(moves, n, rules):
    b, side = rules._start(n), 1
    for x in moves:
        legal = rules._othello(b, side) if n == 8 else {j: () for j, y in enumerate(b) if not y}
        assert x in legal
        if x < n*n:
            b[x] = side
            for j in legal[x]:
                b[j] = side
            assert n == 8 or not rules._five(b, x)
        side = -side
    grid = np.asarray(b, dtype=np.int8).reshape(n, n) * side
    return min(np.rot90(g, k).tobytes() for g in (grid, grid.T) for k in range(4))


@dataclass(frozen=True)
class Visible:
    x: tuple
    w: tuple
    rank: tuple

    def priority(self, i, value):
        return value, i == 0, -self.rank[i]

    def possible(self, lowered):
        return lowered < self.w[2]


@dataclass(frozen=True)
class Record:
    public: Visible
    nominee: tuple
    reference: tuple

    def winner(self, prefix):
        # The winner, runner or third are sufficient for a prefix of length <= 2.
        assert 0 <= prefix <= 2
        def key(j):
            v = self.public.w[j]
            if j < prefix:
                v = min(v, self.nominee[j])
            return self.public.priority(j, v)
        return max(range(3), key=key)

    def pattern(self):
        return self.winner(1), self.winner(2)


def features(v):
    # This function receives a whitelist. 'proposed', 'j', game, moves, keys,
    # all non-direct values and the reference vector are absent.
    if len(v) < 3:
        return None
    rank = tuple(sorted(range(len(v)), key=lambda i: (-v[i]['w'], i)))
    if any(v[i]['total'] <= 4 for i in rank[:2]):
        return None
    w = tuple(v[i]['w'] for i in rank)
    gaps = [w[0] - w[1], w[1] - w[2]]
    spread = []
    flags = []
    for i in rank[:2]:
        a = v[i]
        assert len(a['four']) == 4 and min(a['four']) == a['w']
        spread.append(max(a['four']) - a['w'])
        s, t, u = a['head']
        flags += [int(i == 0), int(f32(s-u) > 2*f32(s-t))]
    scale = sum(gaps + spread) or 1.
    x = [1.] + [z/scale for z in gaps + spread] + [int(g == 0) for g in gaps] + flags
    return Visible(tuple(x), w, rank)


def record(values, audit):
    v = [dict(w=f32(a["w"]), four=tuple(map(f32, a["values"][:4])),
              head=tuple(map(f32, a["head"])), total=a["total"]) for a in values]
    public = features(v)
    if public is None:
        return None
    ref = []
    nominees = []
    for i in public.rank:
        a = values[i]
        observed = tuple(map(f32, a["values"]))
        assert len(observed) == (a["total"] if audit else min(4, a["total"]))
        assert min(observed[:4], default=f32(a["w"])) == f32(a["w"])
        if audit:
            ref.append(min(observed, default=f32(a["w"])))
        if len(nominees) < 2:
            assert 4 <= a["j"] < min(12, a["total"])
            if audit:
                assert observed[a["j"]] == f32(a["proposed"])
            nominees.append(f32(a["proposed"]))
    out = Record(public, tuple(nominees), tuple(ref))
    first, second = out.pattern()
    assert (first, second) in {(0, 0), (1, 0), (1, 1), (1, 2)}
    assert (first == 1) == (nominees[0] < public.w[1])
    assert second != 2 or public.possible(nominees[0])
    # Independently verify winners by scanning in the original direct order.
    for k in (0, 1, 2):
        s = [a['w'] for a in v]
        for i in range(k):
            j = public.rank[i]
            s[j] = min(s[j], nominees[i])
        b = public.rank[0]
        chosen = b if s[b] == max(s) else s.index(max(s))
        assert chosen == public.rank[out.winner(k)]
    return out


def load(root):
    read = {}
    for kind, pin in MANIFESTS.items():
        m = checked(root/kind/'SHA256SUMS', pin).decode().splitlines()
        read[kind] = {tag: key for key, tag in map(str.split, m)}
    def data(kind, name):
        return checked(root/kind/"evidence"/name, read[kind]["./evidence/"+name])
    rules = rules_from(root)
    train, test, details = {}, {}, {}
    for game, dim in [('g15', 15), ('o8', 8)]:
        seen = set()
        count = Counter()
        for s in SEEDS:
            examples = json.loads(data('reply', f'{game}-{s}-fit.json'))["examples"]
            assert len(examples) == 64
            rows = []
            for m, v in examples:
                seen.add(canonical(m, dim, rules))
                r = record(v, False)
                if r:
                    assert not r.reference
                    rows.append(r)
            count["training_retained"] += len(rows)
            train[game, s] = rows
        count['training_unique'] = len(seen)
        for s in SEEDS:
            targets = gzip.decompress(data('access', f'{game}-{s}-reference.jsonl.gz')).splitlines()
            assert len(targets) == 128
            rows = []
            for line in targets:
                x = json.loads(line)
                board = canonical(x["moves"], dim, rules)
                if board in seen:
                    count["excluded_repeat"] += 1
                    continue
                seen.add(board)
                r = record(x['v'], True)
                if r is not None:
                    rows.append(r)
                else:
                    count["excluded_ineligible"] += 1
            if len(rows) % 2:
                rows.pop()
                count["excluded_odd"] += 1
            test[game, s] = rows
            count["test_retained"] += len(rows)
        details[game] = dict(count)
    return train, test, details


def prob(x):
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def fit(X, y):
    # Symmetric multinomial logits, all parameters penalized, no early
    # stopping on test outcomes. Newton solve with backtracking.
    classes = sorted(set(y))
    X = np.asarray(X, dtype=float)
    Y = np.eye(len(classes))[[classes.index(a) for a in y]]
    W = np.zeros((X.shape[1], len(classes)))
    def obj(w):
        v = X @ w
        return float(np.sum(np.logaddexp.reduce(v, axis=1)) - np.sum(Y*v) + .5*np.sum(w*w))
    D = [np.diag(x) for x in np.eye(len(classes))]
    for _ in range(60):
        p = prob(X @ W)
        g = X.T @ (p-Y) + W
        if np.max(np.abs(g)) < 2e-7:
            break
        R = np.einsum("nc,cij->nij", p, D) - np.einsum("ni,nj->nij", p, p)
        H = np.einsum("na,nb,nij->aibj", X, X, R, optimize=True).reshape(W.size, W.size)
        step = np.linalg.solve(H + np.eye(W.size), g.reshape(-1)).reshape(W.shape)
        scale = 1.
        while obj(W-scale*step) > obj(W) - 1e-4*scale*np.sum(step*g) + 1e-12:
            scale *= .5
            assert scale > 1e-10
        W -= scale*step
    else:
        raise RuntimeError('fit did not converge')
    def expectation(Xnew, f):
        vals = np.asarray([f(a) for a in classes], dtype=float)
        return prob(np.asarray(Xnew)@W) @ vals
    return expectation


def incremental(pattern):
    i, j = pattern
    return int(i != 0), int(j not in (0, i))


def models(train, public):
    X = [r.public.x for r in train]
    A = [r.pattern() for r in train]
    Y = [incremental(a) for a in A]
    Xnew = [p.x for p in public]
    direct = np.stack([fit(X, list(y))(Xnew, float) for y in zip(*Y)], axis=1)
    profiles = fit(X, A)(Xnew, incremental)
    alive = [r for r in train if r.public.possible(r.nominee[0])]
    assert alive
    conditional = fit([r.public.x for r in alive],
                      [incremental(r.pattern())[1] for r in alive])
    on_alive = conditional(Xnew, float)
    assert np.all(profiles[:, 1] <= profiles[:, 0]+1e-12)
    return direct, profiles, on_alive, len(alive)


def choose(scores):
    # Static split, both on A, both on B. Deterministic ties.
    gains = [scores[0, 0]+scores[1, 0], scores[0].sum(), scores[1].sum()]
    return [(1,1), (2,0), (0,2)][int(np.argmax(gains))]


def query(public, probe, direct, profiles, on_alive, strategy):
    if strategy == 'split':
        plan = (1, 1)
    elif strategy in ('profiles', 'direct'):
        plan = choose(profiles if strategy == 'profiles' else direct)
    else:
        assert strategy in ('gap', 'conditional') + EXPLORATORY
        first = (int(public[1].x[1] < public[0].x[1]) if strategy in ('gap', 'gap_then_logit')
                 else int(direct[1, 0] > direct[0, 0]))
        alive = public[first].possible(probe(first, 0))
        follow = alive and (strategy in ('gap', 'logit_then_geometry') or
                            on_alive[first] > direct[1-first, 0])
        if follow:
            probe(first, 1)
        else:
            probe(1-first, 0)
        return (2, 0) if follow and first == 0 else ((0, 2) if follow else (1, 1))
    for board, k in enumerate(plan):
        for j in range(k):
            probe(board, j)
    return plan


def fold(train, test):
    assert all(not r.reference for r in train)
    d, p, c, live = models(train, [r.public for r in test])
    plans = {}
    for strategy in PRIMARY + EXPLORATORY:
        plans[strategy] = []
        for a in range(0, len(test), 2):
            pair = test[a:a+2]
            used = []
            def probe(i, j):
                assert i in (0, 1) and j in (0, 1) and (i, j) not in used
                assert j == 0 or (i, 0) in used
                used.append((i, j))
                return pair[i].nominee[j]
            plan = query([r.public for r in pair], probe, d[a:a+2], p[a:a+2],
                         c[a:a+2], strategy)
            assert len(used) == 2 and sorted(used) == [
                (i,j) for i,k in enumerate(plan) for j in range(k)]
            plans[strategy].append(plan)

    # All budgets are closed. Only post-hoc diagnostics below see full outcomes.
    truth = np.asarray([incremental(r.pattern()) for r in test])
    result = dict(n=len(test), train=len(train), alive_train=live,
                  signatures=dict(Counter(''.join(map(str, r.pattern())) for r in test)))
    for key, score in [('direct', d), ('profiles', p)]:
        result[key+'_loss'] = np.square(score-truth).sum(axis=0).tolist()
        result[key+'_incoherent'] = int((score[:, 1] > score[:, 0]+1e-12).sum())
    result['alive_test'] = sum(r.public.possible(r.nominee[0]) for r in test)
    result['oracle'] = sum(int(max(
        truth[i,0]+truth[i+1,0], truth[i].sum(), truth[i+1].sum()))
        for i in range(0, len(test), 2))
    for strategy in plans:
        count = Counter()
        for a, plan in zip(range(0, len(test), 2), plans[strategy]):
            pair = test[a:a+2]
            count['both'] += int(2 in plan)
            for i, k in enumerate(plan):
                r = pair[i]
                count['new'] += sum(truth[a+i, :k])
                gain = r.reference[r.winner(k)] - r.reference[0]
                count['gain'] += gain
                count['helped'] += int(gain > 0)
                count['hurt'] += int(gain < 0)
        result[strategy] = {k:float(v) if k=='gain' else int(v) for k,v in count.items()}
        assert result[strategy]['new'] <= result['oracle']
    return result


def summarize(folds):
    z = {}
    for key in PRIMARY + EXPLORATORY:
        z[key] = {j:sum(r[key][j] for r in folds) for j in folds[0][key]}
        z[key]['vs_split'] = [r[key]['new'] - r['split']['new'] for r in folds]
    for key in ('alive_test', 'oracle'):
        z[key] = sum(r[key] for r in folds)
    z['n'] = n = sum(r['n'] for r in folds)
    for key in ('direct','profiles'):
        z[key+'_brier'] = (np.asarray([r[key+'_loss'] for r in folds]).sum(axis=0)/n).tolist()
        z[key+'_incoherent'] = sum(r[key+'_incoherent'] for r in folds)
    z['signatures'] = dict(sum((Counter(r['signatures']) for r in folds), Counter()))
    return z


def main(root):
    train, test, details = load(root/'tools')
    answer = dict(pin=QUARTZ, manifests=MANIFESTS, openings=details, folds={}, summary={})
    for target, other in [('g15','o8'), ('o8','g15')]:
        for source in (target, other):
            key = source+'_to_'+target
            results = []
            for s in SEEDS:
                rows = [r for j in SEEDS if j != s for r in train[source, j]]
                results.append(dict(seed=s, **fold(rows, test[target,s])))
            answer['folds'][key] = results
            answer['summary'][key] = summarize(results)
    return answer


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions must be enabled')
    print(json.dumps(main(Path(sys.argv[1])), indent=1, sort_keys=True, allow_nan=False))
