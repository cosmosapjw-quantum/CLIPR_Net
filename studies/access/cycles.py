"""Exact finite controls for the role/context tests. Python 3, standard library."""
from itertools import product, permutations, combinations
import json

EDGES = tuple(product(range(3), repeat=2))


def potentials(values):
    """Solve f[i]-g[j]=value by propagation on all connected components."""
    adj = [[] for _ in range(6)]
    for (i, j), x in zip(EDGES, values):
        if x is not None:
            adj[i].append((j+3, -x))
            adj[j+3].append((i, x))
    p = {}
    for u in range(6):
        if u in p:
            continue
        p[u] = 0
        stack = [u]
        while stack:
            b = stack.pop()
            for c, d in adj[b]:
                if c in p:
                    if p[c] != p[b]+d:
                        return False
                else:
                    p[c] = p[b]+d
                    stack.append(c)
    return True


def cycles():
    # In K_3,3 simple cycles have 4 or 6 edges. Enumerate both directions.
    found = set()
    for k in (2, 3):
        for rows in permutations(range(3), k):
            for cols in permutations(range(3), k):
                plus = sorted(3*i+j for i, j in zip(rows, cols))
                minus = sorted(3*i+j for i, j in zip(rows[1:]+rows[:1], cols))
                found.add(tuple(sorted((tuple(plus), tuple(minus)))))
    assert len(found) == 15
    return tuple(sorted(found))


def bad_cycle(values, cycle, ordinal):
    a, b = cycle
    x = [values[k] for k in a]
    y = [values[k] for k in b]
    if None in x or None in y:
        return False
    if ordinal:
        return abs(sum(x)-sum(y)) == 2*len(a)
    return sum(x) != sum(y)


def feasible_signs():
    # A strict finite potential ordering extends to one of these permutations.
    realized = set()
    for p in permutations(range(6)):
        signs = tuple(1 if p[i] > p[j+3] else -1 for i, j in EDGES)
        realized.add(signs)
    return {tuple(v if keep else None for v, keep in zip(s, mask))
            for s in realized for mask in product((False, True), repeat=9)}


def audit():
    result = {}
    cs = cycles()
    signs = feasible_signs()
    for ordinal in (True, False):
        total = bad = long_only = 0
        alphabet = (None, -1, 1) if ordinal else (None, -1, 0, 1)
        for vals in product(alphabet, repeat=9):
            fail4 = any(bad_cycle(vals, c, ordinal) for c in cs if len(c[0]) == 2)
            fail = fail4 or any(bad_cycle(vals, c, ordinal) for c in cs if len(c[0]) == 3)
            feasible = vals in signs if ordinal else potentials(vals)
            if feasible == fail:
                raise AssertionError((ordinal, vals))
            total += 1
            bad += int(fail)
            long_only += int(fail and not fail4)
        result['choice' if ordinal else 'value'] = dict(tables=total, rejected=bad,
                                                        missed_by_squares=long_only)
    return result


if __name__ == '__main__':
    print(json.dumps(audit(), sort_keys=True, indent=2))
