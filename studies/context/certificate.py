"""Independent exact certificate for the rank-five table. Python 3.10+, stdlib.

A raw row (a,s) and column (b,t) have groups modulo three and bits s,t.
The positive entries are b=a, and b=a+1 when s=t. The three pairs of
rows sharing two positives must be mapped to pairs, as must the columns.
Full and empty blocks fix a common cyclic shift u. The diagonal match in
each remaining block fixes the column flip once the row flip v[a] is set.
Thus p(a,s)=(a+u,s xor v[a]), q(b,t)=(b+u,t xor v[b-1]). Check this list
against all possible row permutations independently. Targets are the
oppositely directed cross table, and all 24 target patterns are distinct.

A query (a,d,h) means the physical cell (row 2a, column 2(a+d)+h),
with the column group taken modulo 3. It answers 1 at u=d, 0 at u=d+1,
and [v[a]=h] at u=d-1. Only the last case can reveal a flip. Each query
can reveal one flip to just one of the three possible shifts.

Immediate: 2**4 < 24. Complementary tests at d=0 identify u, then test
each flip. Static: each of nine (a,d) has two test functions. Changing
only v[a] at u=d-1 can be separated only by one of them. All nine tests
with h=0 suffice. Lag two: the first three tests are fixed. Five total
would require one of the first three for each shift since two tests remain
and every shift needs all three flips. Both remaining tests must then
target the true shift. At decision four only the first answer is visible.
Each possible first answer is compatible with two shifts, a contradiction.
For six tests first learn u and v[0] from three tests. For test four choose
(1,1,0) after a positive first answer, (1,2,0) otherwise. Test five
uses (1,0,0). At least one retrieves v[1]. Test six can use the known
shift to recover v[2]. See check_confirm.py for a forward check.

Also certify the lag-two optimum at five. Grant knowledge of u to a
decoder after all measurements. For each state, each unmeasured flip
leaves four distinct target cells equiprobable, costing two errors in
expectation. Unmeasured bits remain independent fair conditional on the
shift and transcript, since queried bits alone determine that transcript.
The first three tests can reveal at most 8 flips each over the 24 states.
Test four can target at most 16 states (one shift per first answer).
Test five can target at most 20 if the first two tests concern different
(a,d), by enumerating their four answer branches, or 24 if they concern
the same (a,d), in which case only 16 distinct exposures are possible in
the first three tests. Thus at most 60 of the 72 flips can be observed.
The total score is at most 864-2*(72-60)=840. Verify explicit witnesses
by forward simulation rather than Bellman optimization.
"""
from collections import Counter, defaultdict
from itertools import permutations, product
from fractions import Fraction
import json

ROW = (7, 11, 28, 44, 49, 50)
R = range(6)
D = range(3)
B = range(2)
STATES = tuple(product(D, product(B, repeat=3)))
TESTS = tuple(product(D, D, B))


def table(i, j):
    return ROW[i] >> j & 1


def maps(u, v):
    return (tuple(2*((i//2+u) % 3) + ((i%2)^v[i//2]) for i in R),
            tuple(2*((j//2+u) % 3) + ((j%2)^v[j//2-1]) for j in R))


def automorphisms():
    columns = {tuple(table(i, j) for i in R): j for j in R}
    assert len(columns) == 6
    group = set()
    for p in permutations(R):
        # Column k after reordering rows must be old column j, so q[j]=k.
        old = [columns.get(tuple(table(i, k) for i in p)) for k in R]
        if None not in old:
            group.add((p, tuple(old.index(j) for j in R)))
    return group


def answer(state, test):
    u, v = state
    a, d, h = test
    return int(u == d or ((u+1) % 3 == d and v[a] == h))


def target(state):
    _, q = maps(*state)
    return tuple(table(i, q[j]) for i in R for j in R)


def verify_model():
    assert automorphisms() == set(maps(*s) for s in STATES)
    assert len(set(target(s) for s in STATES)) == len(STATES) == 24
    assert len({tuple(answer(s, t) for s in STATES) for t in TESTS}) == 18
    for state in STATES:
        p, q = maps(*state)
        for i, j in product(R, repeat=2):
            assert table(p[i], q[j]) == table(i, j)
            test = (i//2, (j//2-i//2) % 3, (i % 2) ^ (j % 2))
            assert answer(state, test) == table(p[i], j)
    assert 2**4 < len(STATES) <= 2**5


def static_certificate():
    keys = []
    for a, d in product(D, repeat=2):
        u = (d-1) % 3
        x = u, (0, 0, 0)
        y = u, tuple(int(i == a) for i in D)
        sep = [t for t in TESTS if answer(x, t) != answer(y, t)]
        assert sep == [(a, d, h) for h in B]
        assert sum(i != j for i, j in zip(target(x), target(y))) == 4
        keys.extend(sep)
    assert len(set(keys)) == len(keys) == 18
    return 9


def lag_certificate():
    for t in TESTS:
        for y in B:
            shifts = {s[0] for s in STATES if answer(s, t) == y}
            assert len(shifts) == 2
    # Maximum number of states on which one test can target the correct
    # shift when only the prefix 'tests' has been observed.
    def hits(tests):
        cells = defaultdict(Counter)
        for s in STATES:
            cells[tuple(answer(s, t) for t in tests)][s[0]] += 1
        return sum(max(c.values()) for c in cells.values())
    fourth = max(hits((t,)) for t in TESTS)
    fifth = {kind: max(hits((t, w)) for t, w in product(TESTS, repeat=2)
                       if int(t[:2] == w[:2]) == kind) for kind in B}
    assert fourth == 16 and fifth == {0: 20, 1: 24}
    learned = max(8*(3-kind)+fourth+fifth[kind] for kind in B)
    bound = 24*36 - 2*(24*3-learned)
    assert learned == 60 and bound == 840
    return dict(first_two_test_pairs=18**2, fourth=fourth,
                fifth_distinct=fifth[0], fifth_repeated=fifth[1],
                max_total_flip_exposures=learned, max_score=bound)


def now(t, bits):
    if t < 2:
        return 0, 0, t
    a, b = bits[:2]
    u = (0 if a else 1) if a == b else 2
    if u == 2:
        # v[0] is known, and the last query can be omitted.
        return (t-1, 0, 0) if t < 4 else (0, 1, 0)
    return t-2, (u+1) % 3, 0


def lag(t, bits):
    if t < 3:
        return 0, t, 0
    if t == 3:
        return 1, (1 if bits[0] else 2), 0
    if t == 4:
        a, b = bits[:2]
        return (2, 2-a, 0) if b else (1, 0, 0)
    u, = [d for d in D if bits[d] == 1 and bits[(d-1) % 3] == 0]
    if u == 2:
        return 2, 0, 0
    if u == 0 and not bits[1]:
        return 2, 1, 0
    return 2, (u+1) % 3, 1   # No further information needed.


def static(t, bits):
    return t//3, t%3, 0


def simulate(rule, steps, delay):
    blocks = defaultdict(list)
    for s in STATES:
        bits = ()
        seen = set()
        for t in range(steps):
            available = bits[:max(0, t-delay)]
            query = rule(t, available)
            assert query in TESTS and query not in seen
            seen.add(query)
            bits += (answer(s, query),)
        blocks[bits].append(target(s))
    correct = sum(max(Counter(signs).values()) for block in blocks.values()
                  for signs in zip(*block))
    return dict(steps=steps, histories=len(blocks), correct=correct,
                accuracy=str(Fraction(correct, 24*36)))


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    verify_model()
    lower = static_certificate()
    cert = lag_certificate()
    records = dict(immediate=simulate(now, 5, 0), lag2_at_five=simulate(lag, 5, 2),
                   lag2=simulate(lag, 6, 2), static=simulate(static, 9, 9))
    assert records['lag2_at_five']['correct'] == cert['max_score']
    for method in ('immediate', 'lag2', 'static'):
        assert records[method]['correct'] == 864 and records[method]['histories'] == 24
    return dict(row_masks=ROW, shifts=3, flips_per_shift=3, orientations=24,
                distinct_tests=18, max_score=864, disjoint_pairs=lower,
                lag2_five_bound=cert, witnesses=records,
                minimum_reads=dict(immediate=5, lag2=6, static=9))


if __name__ == '__main__':
    print(json.dumps(main(), sort_keys=True, indent=2))
