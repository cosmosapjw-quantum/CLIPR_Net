"""Small exact checks, standard library only. Run with assertions enabled.

A residual edge is an unknown binary entry. Demands count remaining ones
after measured signs are removed. The enumeration has no rate or noise
model for those margins. Only the subsequent probes have readout noise.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import product
import json


def cyclic(n, edges, bits):
    """Transitive closure in the directed witness, independent of enumeration."""
    reach = [1 << i for i in range(n)]
    for (i, j), b in zip(edges, bits):
        u, v = (i, j) if b else (j, i)
        reach[u] |= 1 << v
    for k in range(n):
        for v in range(n):
            if reach[v] >> k & 1:
                reach[v] |= reach[k]
    return {e for e, (i, j) in enumerate(edges)
            if reach[i] >> j & 1 and reach[j] >> i & 1}


def verify(n, edges):
    inc = [set() for _ in range(n)]
    for e, (u, v) in enumerate(edges):
        inc[u].add(e)
        inc[v].add(e)
    groups = defaultdict(list)
    for bits in product((0, 1), repeat=len(edges)):
        groups[tuple(sum(bits[e] for e in ids) for ids in inc)].append(bits)
    sizes = Counter()
    for demand, worlds in groups.items():
        sizes[len(worlds)] += 1
        varies = {e for e, col in enumerate(zip(*worlds)) if min(col) != max(col)}
        for bits in worlds:
            assert cyclic(n, edges, bits) == varies
        if max(map(len, inc)) > 2:
            continue
        # Propagation uses only residual counts, never the truth.
        left = set(range(len(edges)))
        need = list(demand)
        while True:
            before = len(left)
            for i, ids in enumerate(inc):
                free = ids & left
                if not free or need[i] not in (0, len(free)):
                    continue
                b = int(need[i] > 0)
                for e in free:
                    assert all(w[e] == b for w in worlds)
                    for vertex in edges[e]:
                        need[vertex] -= b
                left -= free
            if len(left) == before:
                break
        assert left == varies
        assert all(len(ids & left) == 2 * count for ids, count in zip(inc, need))
        representatives = []
        while left:
            seed = min(left)
            representatives.append(seed)
            todo = {seed}
            while todo:
                e = todo.pop()
                left.remove(e)
                for v in edges[e]:
                    todo.update(inc[v] & left)
        patterns = {tuple(w[e] for e in representatives) for w in worlds}
        assert len(patterns) == len(worlds) == 2 ** len(representatives)
    return sizes


def risk(q, p, reads):
    """Unconditional Bayes error from a prior q and independent binary reports."""
    loss = F(0)
    for outcome in product((0, 1), repeat=reads):
        k = sum(outcome)
        loss += min(q*(1-p)**k*p**(reads-k), (1-q)*p**k*(1-p)**(reads-k))
    return loss


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    grid = list(product(range(3), range(3, 6)))
    sizes = Counter()
    for flags in product((0, 1), repeat=9):
        sizes.update(verify(6, [e for e, keep in zip(grid, flags) if keep]))
    total = sum(s * n for s, n in sizes.items())
    assert total == 3**9
    two = verify(8, [(i, j+4) for i in range(4) for j in range(4) if i//2 == j//2])
    assert two[4] == 1
    assert verify(5, list(product(range(2), range(2, 5))))[3] == 2
    for i, j in product(range(17), range(9)):
        q, p = F(i, 16), F(j, 16)
        assert risk(q, p, 1) == min(q, 1-q, p)
    # Two cycles of length 6 and 16 with 4 and 12 clean test edges.
    # Distinct spare edges supply sign probes. B has one old read.
    # Commit both probes before seeing either response, then drain.
    p = F(1, 4)
    def cost(a, b):
        return 4*risk(F(1, 2), p, a) + 12*risk(p, p, b)
    assert F(1, 2) > p + (1-2*p)*p   # A's next report has higher entropy.
    saved = [cost(0, 0)-cost(a, 2-a) for a in (2, 1, 0)]
    assert saved == [1, 1, F(9, 8)]
    print(json.dumps(dict(grid_worlds=total, grid_fibres_by_size=dict(sizes),
                          two_cycles_fibres_by_size=dict(two), one_probe_grid=153,
                          saved_errors_AA_AB_BB=list(map(str, saved))),
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
