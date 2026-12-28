"""Exact finite experiments on conditional roles. Python 3.10+, standard library."""
from collections import defaultdict
from functools import lru_cache
from fractions import Fraction as F
from itertools import combinations, permutations, product
import json


def accuracy(n, length, rounds):
    if n < 2 or n % 2 or length < 0 or rounds < 1:
        raise ValueError("Use even n >= 2, a nonnegative length and positive rounds")
    cuts = (length + 1) // rounds
    return (1 + F(2, n)**cuts) / 2


def population(n, length):
    """World is a tuple of cells in layer order. Target is the required binary action."""
    ids = tuple(range(n))
    maps = tuple(permutations(ids))
    for start in ids:
        for graph in product(maps, repeat=length):
            live = start
            for layer in graph:
                live = layer[live]
            prefix = (start,) + sum(graph, ())
            for ones in combinations(ids, n // 2):
                bits = tuple(int(i in ones) for i in ids)
                yield prefix + bits, bits[live]


def exhaustive(n=4, length=2):
    # Direct posterior counts. Neither a contraction formula nor learned estimates
    # enter the dynamic program. Cells in one round are fixed before any response.
    cells, labels = zip(*population(n, length))
    count = len(cells)
    horizon = length + 2
    groups = [(0,)] + [tuple(range(1+i*n, 1+(i+1)*n)) for i in range(length+1)]
    cells_all = tuple(range(len(cells[0])))
    full = frozenset(product(*groups))
    half = count // 2
    assert sum(labels) == half
    maxima = []
    checked_masks = 0
    # Check every fixed mask at the full cap as well as one below it. Any
    # transcript with no new information has equal counts under both labels.
    for width in (horizon-1, horizon):
        best = 0
        for choice in combinations(cells_all, width):
            signed = defaultdict(int)
            for row, y in zip(cells, labels):
                key = tuple(row[k] for k in choice)
                signed[key] += 2*y-1
            checked_masks += 1
            if choice not in full:
                assert not any(signed.values())
            correct = half + sum(max(0, v) for v in signed.values())
            best = max(best, correct)
        maxima.append(best)
    # Since every other full mask has balanced leaves, restrict to one cell
    # per layer. This does not remove a better strategy: aborting for 1/2
    # after any history is always weakly dominated by a Bayes readout.
    @lru_cache(None)
    def members(history):
        if not history:
            return tuple(range(count))
        key, answer = history[-1]
        return tuple(i for i in members(history[:-1]) if cells[i][key] == answer)

    @lru_cache(None)
    def solve(history, rounds):
        rows = members(history)
        ones = sum(labels[i] for i in rows)
        best = max(ones, len(rows)-ones)
        if not rounds or len(history) == horizon:
            return best
        unseen = [g for g in groups if all(k not in g for k, z in history)]
        widths = (len(unseen),) if rounds == 1 else range(1, len(unseen)+1)
        for width in widths:
            for selected in combinations(unseen, width):
                for keys in product(*selected):
                    parts = defaultdict(lambda: [0, 0])
                    for i in rows:
                        parts[tuple(cells[i][k] for k in keys)][labels[i]] += 1
                    if width == len(unseen):
                        value = sum(max(pair) for pair in parts.values())
                    else:
                        value = sum(solve(tuple(sorted(history+tuple(zip(keys, z)))),
                                          rounds-1) for z in parts)
                    best = max(best, value)
        return best

    actual = [solve((), r) for r in range(1, horizon+1)]
    assert maxima == [half, actual[0]]
    assert [F(x,count) for x in actual] == [accuracy(n,length,r) for r in range(1,horizon+1)]
    solve.cache_clear()
    members.cache_clear()
    return dict(n=n, length=length, worlds=count, checked_masks=checked_masks,
                optimal_counts=actual, optimal_scores=[str(F(x,count)) for x in actual],
                one_fewer_best=str(F(maxima[0],count)))


def decision_examples():
    # Actions 0 and 1 win on hidden labels 0 and 1, respectively.
    # Each tuple gives counts of those labels for a distinct fine context.
    def values(rows):
        total = sum(map(sum,rows))
        full = sum(max(row) for row in rows)
        coarse = max(map(sum,zip(*rows)))
        return tuple(str(F(x,total)) for x in (coarse, full))
    return dict(shared_action=values([(3,1),(4,0)]),
                conflicting_actions=values([(3,1),(1,3)]),
                common_tie=values([(2,2),(3,1)]))


if __name__ == '__main__':
    cases = [(2,2),(4,0),(4,1),(4,2)]
    print(json.dumps(dict(cases=[exhaustive(*p) for p in cases],
                          examples=decision_examples()), indent=2))
