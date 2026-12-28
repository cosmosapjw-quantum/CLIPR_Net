"""Finite tests of delayed one-report discovery from two banks of fresh signs.

Run python check_limit.py with the standard library and assertions enabled.
Every comparison with an analytic formula uses integer or rational arithmetic.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import comb
import json


def direct_limit(k, t):
    """Wait for each outcome, or permit an upper bound with delay."""
    n = k*k
    if t < n:
        return (1+F(t, 2))/n
    successes = sum(comb(t, b)*min(n, 1+b) for b in range(t+1))
    return F(successes, n*(1 << t))


def direct_value(k, t, d):
    """Exhaustive action recursion on unnormalized posterior probabilities.

    Every tick queries exactly one pair and submits a report. After a query,
    each latent pair either predicts a deterministic answer or a fair coin.
    With d waiting ticks, responses from d most recent queries are pending.
    Final selection occurs after every submitted bit has become available.
    """
    n = k*k

    @lru_cache(None)
    def best(left, weights, pending):
        if not left and not pending:
            return max(weights)
        if len(pending) > d or not left:
            a = pending[0]
            match = tuple(2*w if i == a else w for i, w in enumerate(weights))
            fail = tuple(0 if i == a else w for i, w in enumerate(weights))
            return (best(left, match, pending[1:])+best(left, fail, pending[1:]))/2
        return max(best(left-1, weights, pending+(a,)) for a in range(n))

    return best(t, (F(1, n),)*n, ())


def unknown_limit(k, t):
    """Optimal identification of the pair alone, with orientation unobserved."""
    n = k*k
    tails = sum((F(sum(comb(t-a, b) for b in range(a, t-a+1)), 1 << (t-a))
                 for a in range(1, min(n-1, t//2)+1)), F(0))
    return (1+tails)/n


def unknown_value(k, t):
    """Direct adaptive recursion on all 2N signed hypotheses, with immediate bits.

    An observation is Y times the product of the two queried entries. Its sign
    is deterministic if the selected address is true and fair otherwise.
    Keep both orientation masses until the final selection of an address.
    """
    n = k*k

    @lru_cache(None)
    def score(left, weights):
        if not left:
            return max(x+y for x, y in weights)
        best = 0
        for i, (x, y) in enumerate(weights):
            # Unnormalized weights for the two possible observations. A
            # common denominator of two per observation is applied at the end.
            m = weights[:i]+((2*x, 0),)+weights[i+1:]
            p = weights[:i]+((0, 2*y),)+weights[i+1:]
            best = max(best, score(left-1, m)+score(left-1, p))
        return best

    result = F(score(t, ((1, 1),)*n), (2*n)*(1 << t))
    score.cache_clear()
    return result


def block_exact(k, h, r, unknown=False):
    """Probability of finding the pair, with a uniform prior and a fixed schedule."""
    if k < 1 or h < 1 or k % h or r < 1:
        raise ValueError("Require h dividing k, and at least one sample per block")
    m = 1 << (r-int(unknown))
    counts = {0: 1}
    for _ in range(h):
        nxt = {}
        for s, c in counts.items():
            if s:
                nxt[s] = nxt.get(s, 0)+s*c
            if s < m:
                nxt[s+1] = nxt.get(s+1, 0)+(m-s)*c
        counts = nxt
    assert sum(counts.values()) == m**h
    # Conditional on s distinct left signatures all h right signatures avoid them.
    q = F(sum(c*(m-s)**h for s, c in counts.items()), m**(2*h))
    return F(m, k*k)*(1-q**((k//h)**2))


def signature(left, right, observed, unknown):
    """A direct path through bits of sign histories. No pair table is built."""
    def bits(seq):
        anchor = seq[0] if unknown else 1
        return tuple(a*anchor for a in seq[int(unknown):])

    root = {}
    for i, x in enumerate(zip(*left)):
        node = root
        for b in bits(x):
            node = node.setdefault(b, {})
        node.setdefault('index', i)
    for j, z in enumerate(zip(*right)):
        node = root
        for b in bits([y*v for y, v in zip(observed, z)]):
            if b not in node:
                break
            node = node[b]
        else:
            return node['index'], j
    return None


def full_observation_check(h, r, unknown):
    """Integrate the true data law over all sign arrays for a single full block.

    An actual sign estimate is issued. Its correctness is the only feedback.
    No hidden index or sign reaches the decoder. The set of surviving pairs
    is checked by direct product repeats, independently of the lookup tree.
    """
    hits = total = 0
    signs = (-1, 1) if unknown else (1,)
    for rows in product(list(product((-1, 1), repeat=2*h)), repeat=r):
        x = [u[:h] for u in rows]
        z = [u[h:] for u in rows]
        pred = [u[0]*v[0] for u, v in zip(x, z)]
        for i, j, phase in product(range(h), range(h), signs):
            feedback = [a == phase*u[i]*v[j] for a, u, v in zip(pred, x, z)]
            y = [a if b else -a for a, b in zip(pred, feedback)]
            pair = signature(x, z, y, unknown)
            assert pair is not None
            ii, jj = pair
            factors = [a*u[ii]*v[jj] for a, u, v in zip(y, x, z)]
            assert len(set(factors)) == 1 and factors[0] in signs
            hits += pair == (i, j)
            total += 1
    return F(hits, total), total


def multiblock_check(h, r, blocks, unknown):
    """Count all target strings actually attainable under the null for one block.

    Combine independent blocks by multiplication. Includes schedules with
    repeated row groups, whose trials have independent signs.
    """
    none = total = 0
    signs = (-1, 1) if unknown else (1,)
    for rows in product(list(product((-1, 1), repeat=2*h)), repeat=r):
        possible = {tuple(s*u[i]*u[h+j] for u in rows)
                    for s, i, j in product(signs, range(h), range(h))}
        none += (1 << r)-len(possible)
        total += 1 << r
    return F(1 << r, len(signs)*h*h*blocks)*(1-F(none, total)**blocks)


def check():
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    direct = {}
    for t in range(9):
        v = direct_value(2, t, 0)
        assert v == direct_limit(2, t)
        direct[t] = str(v)
    unknown_direct = {}
    for t in range(9):
        v = unknown_value(2, t)
        assert v == unknown_limit(2, t)
        assert v <= (1+F(t, 3))/4
        unknown_direct[t] = str(v)
    assert unknown_value(3, 4) == unknown_limit(3, 4)
    assert unknown_value(1, 4) == unknown_limit(1, 4) == 1
    late = direct_value(2, 2, 1)
    assert late == F(7, 16) < direct_limit(2, 2)
    assert direct_limit(1, 0) == direct_limit(1, 3) == 1
    assert direct_value(3, 3, 0) == direct_limit(3, 3)
    tests = []
    for h, r in [(1, 2), (2, 1), (2, 2), (2, 3), (3, 2)]:
        for unknown in (False, True):
            val, n = full_observation_check(h, r, unknown)
            assert val == block_exact(h, h, r, unknown)
            second = multiblock_check(h, r, 4, unknown)
            assert second == block_exact(2*h, h, r, unknown)
            tests.append(dict(h=h, r=r, unknown=unknown, full_law_cases=n,
                              full_law_accuracy=str(val), four_block_accuracy=str(second)))
    examples = []
    for k, h, r in [(64, 32, 18), (64, 32, 19)]:
        t = r*(k//h)**2
        val = block_exact(k, h, r)
        other = block_exact(k, h, r, True)
        assert other == block_exact(k, h, r-1)
        assert val >= 1-F(k*k-1, 1 << r)
        examples.append(dict(k=k, h=h, r=r, trials=t, paid_reads=2*h*t,
                             known_sign=float(val), unknown_sign=float(other),
                             direct_upper_bound=str(direct_limit(k, h*t)),
                             unknown_direct_bound=str((1+F(h*t, 3))/(k*k))))
    return dict(direct_k2=direct, direct_k2_two_delayed=str(late),
                unknown_direct_k2=unknown_direct, checks=tests,
                total_true_worlds=sum(t['full_law_cases'] for t in tests),
                examples=examples)


if __name__ == '__main__':
    print(json.dumps(check(), indent=2))
