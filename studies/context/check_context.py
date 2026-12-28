"""Finite checks and explicit error bounds for categorical interaction recovery.

Use Python 3.10 or newer with assertions enabled. No third-party dependencies.
All enumeration is integer or rational. Transcendental bounds are rounded to
10 significant digits for display. No fitting or timing data are read.
"""
import json
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, permutations, product
from math import comb, exp, factorial, log, sqrt


def signs(masks):
    return tuple(tuple(2*((row >> j) & 1)-1 for j in range(len(masks))) for row in masks)


def transpose(table):
    return tuple(zip(*table))


def valid(masks):
    r = signs(masks)
    return all(len(set(a)) == len(r) and not any(map(sum, a)) for a in [r, transpose(r)])


def rank(table):
    rows = [list(map(Fraction, row)) for row in table]
    p = 0
    for j in range(len(rows[0])):
        k = next((k for k in range(p, len(rows)) if rows[k][j]), None)
        if k is None:
            continue
        rows[k], rows[p] = rows[p], rows[k]
        for i in range(p+1, len(rows)):
            t = rows[i][j]/rows[p][j]
            rows[i] = [x-t*y for x, y in zip(rows[i], rows[p])]
        p += 1
    return p


def complementary(table):
    return sum(all(a+b == 0 for a,b in zip(r, s)) for r,s in combinations(table, 2))


def orbit(masks):
    # Rows are unordered throughout. Visit every column permutation.
    return {tuple(sorted(sum(((x >> j) & 1) << k for k,j in enumerate(p)) for x in masks))
            for p in permutations(range(len(masks)))}


def classify(d):
    candidates = [x for x in range(1 << d) if x.bit_count() == d//2]
    remaining = {t for t in combinations(candidates, d) if valid(t)}
    records = []
    while remaining:
        masks = min(remaining)
        group = orbit(masks)
        assert group <= remaining
        remaining -= group
        a = signs(masks)
        nr, nc = complementary(a), complementary(transpose(a))
        assert nr == nc
        records.append(dict(masks=masks, count=len(group)*factorial(d),
                            real_rank=rank(a), complementary_row_pairs=nr))
    return sorted(records, key=lambda r: r['real_rank'])


def expand(masks):
    a = signs(masks)
    return tuple(tuple(a[i//2][j//2] for j in range(12)) for i in range(12))


def ambiguity():
    a = (7,11,21,42,52,56)
    b = tuple(x ^ 9 if i in (0,3) else x for i,x in enumerate(a))
    assert valid(a) and valid(b)
    f, g = expand(a), expand(b)
    diff = [(i,j) for i,j in product(range(12), repeat=2) if f[i][j] != g[i][j]]
    assert diff == list(product((0,1,6,7), repeat=2))
    assert (rank(f), rank(g)) == (3,4)
    return dict(masks_a=a, masks_b=b, agreement=144-len(diff), opposite=len(diff))


def matchings(ids):
    if not ids:
        yield ()
    for k in range(1,len(ids)):
        edge = (ids[0],ids[k])
        for rest in matchings(ids[1:k]+ids[k+1:]):
            yield (edge,)+rest


def double_count(r):
    return factorial(2*r)//(2**r * factorial(r))


def profile_weights(sums):
    return {(i,j): sum(abs(a+b) for a,b in zip(sums[i],sums[j]))
            for i,j in combinations(range(len(sums)),2)}


def optimize(weights):
    @lru_cache(None)
    def best(ids):
        if not ids:
            return 0, ()
        options = []
        for k in range(1, len(ids)):
            edge = (ids[0],ids[k])
            score, rest = best(ids[1:k]+ids[k+1:])
            options.append((score+weights[edge], (edge,)+rest))
        return max(options)
    return best(tuple(range(12)))


def verify_profiles(classes):
    all_matchings = list(matchings(tuple(range(12))))
    truth = tuple((k,k+1) for k in range(0,12,2))
    freq = Counter(len(set(m)-set(truth)) for m in all_matchings)
    counts = [comb(6,h)*sum((-1)**j*comb(h,j)*double_count(h-j)
                          for j in range(h+1)) for h in range(7)]
    assert counts == [freq[k] for k in range(7)] == [1,0,30,160,900,3264,6040]
    assert sum(counts) == len(all_matchings) == double_count(6)
    checks = 0
    for rec in classes:
        a = expand(rec['masks'])
        for f in (a, transpose(a)):
            for i,j in combinations(range(12),2):
                distance = sum(x != y for x,y in zip(f[i],f[j]))
                assert (distance == 0 if i//2 == j//2 else distance in (4,8,12))
            # Each truth profile and its twin have one entry omitted on different
            # columns. A single other observation is sign-flipped.
            for gaps in (False, True):
                z = [list(row) for row in f]
                if gaps:
                    for i in range(12):
                        z[i][i] = 0
                    z[0][5] *= -1
                w = profile_weights(z)
                optimum = optimize(w)
                scores = [(sum(w[e] for e in m), m) for m in all_matchings]
                assert optimum == max(scores) and optimum[1] == truth
                assert sum(s == optimum[0] for s, m in scores) == 1
                checks += 1
    return dict(changed_pairs=counts, matchings=len(all_matchings), exhaustive_comparisons=checks)


def check_score():
    # Every assignment of four trials to two cells and every sign pattern.
    n = 4
    trials = 0
    for cells in product(range(2), repeat=n):
        values = []
        for labels in product([-1,1], repeat=n):
            groups = defaultdict(list)
            for x,y in zip(cells,labels):
                groups[x].append(y)
            q = sum(Fraction(sum(s)**2,len(s)) for s in groups.values())
            target = sum(y*(-1)**x for x,y in zip(cells,labels))
            assert q*n >= target**2 and 0 <= q <= n
            values.append(q)
            trials += 1
        assert sum(values) == len(values)*len(set(cells))
    return trials


def bounds(n, counts, k=8, p=.05):
    # Fixed integer separator, chosen using the bound only.
    def estimate(u):
        prob = (1+sqrt(u/n))/2
        d = prob*log(prob/(1-p)) + (1-prob)*log((1-prob)/p)
        return (k*k-1)*exp(-(u-144-144*log(u/144))/2) + exp(-n*d)
    candidates = [(estimate(u), u) for u in range(145,n) if u < n*(1-2*p)**2]
    e, threshold = min([(1.,0)]+candidates)
    delta = n*(1-2*sqrt(p*(1-p)))/144
    b = (2*exp(-delta))**4*(1+exp(-2*delta))**8
    matches = 2*sum(counts[h]*b**h for h in range(2,7))
    vote = 36*exp(-4*delta)
    metrics = dict(screen_error=e, partitions_error=min(1.,matches), vote_error=min(1.,vote),
                   joint_error=min(1.,e+matches+vote), new_raw=(143/144)**n,
                   new_role=(35/36)**n, new_role_given_new_raw=(140/143)**n)
    return dict(n=n, cut=threshold or None, **{k: float('%.10g'%v) for k,v in metrics.items()})


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions for finite checks')
    small, large = classify(4),classify(6)
    assert [(r['real_rank'], r['count']) for r in small] == [(2,72)]
    assert [(r['real_rank'],r['count']) for r in large] == [(3,43200),(4,129600),(5,21600)]
    results = verify_profiles(large)
    return dict(four=small,six=large,ambiguity=ambiguity(),profiles=results,
                score_checks=check_score(),bank_width=8,noise=.05,
                bounds=[bounds(n,results['changed_pairs']) for n in [96,192,384,768,1536]])


if __name__ == '__main__':
    print(json.dumps(main(), indent=2, sort_keys=True, allow_nan=False))
