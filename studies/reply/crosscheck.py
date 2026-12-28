"""Verify a Quartz evidence checkout and recompute the study endpoints.

Run from anywhere with Python 3.10+ and the path of a Quartz checkout.
No external dependencies. Uses only tracked data and no Git credentials.
"""
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from itertools import product
from math import isclose
from pathlib import Path
import sys

GAMES = ('g15', 'o8')


def verify(path):
    for line in (path / 'SHA256SUMS').read_text().splitlines():
        key, name = line.split('  ', 1)
        target = (path / name).resolve()
        assert target.is_relative_to(path) and target.is_file()
        assert hashlib.sha256(target.read_bytes()).hexdigest() == key, name


def result(folder, game, clock, extra):
    blocks = defaultdict(list)
    for seed in range(291201, 291209):
        stem = f'{game}-{seed}' + ('' if extra else f'-{clock}')
        with gzip.open(folder / (stem + '.jsonl.gz'), 'rt') as stream:
            for row in map(json.loads, stream):
                sides = [row['plus'], row['minus']]
                final = row['result']
                late = next((t for t in row['trace'] if t['late']), None)
                observed = -late['player'] if late else final
                assert observed == row['scored']
                blocks[frozenset(sides)].append((seed, sides[0], observed, final, bool(late)))
    data = json.loads((folder / 'summary.json').read_text())
    cell = data['cells'][game if extra else f'{game}_{clock}']['comparisons']
    assert len(blocks) == len(cell) == 3
    for matchup, ref in cell.items():
        left, right = matchup.split('_')
        series = blocks[frozenset((left, right))]
        assert len(series) == 96
        wdl = Counter()
        means = Counter()
        assert set(Counter((s, a) for s, a, *_ in series).values()) == {6}
        terminal = 0
        for seed, first, score, board, _ in series:
            sign = 1 if first == left else -1
            wdl[score*sign] += 1
            means[seed] += score*sign
            terminal += board*sign
        assert [wdl[i] for i in (1, 0, -1)] == ref['strict_wdl']
        assert sum(x[-1] for x in series) == ref['late_games']
        assert isclose(.5+terminal/192, ref['terminal'])
        total = sum(means.values())
        assert len(means) == 8 and isclose(.5+total/192, ref['score'])
        tails = sum(abs(sum(x*y for x, y in zip(row, means.values()))) >= abs(total)
                    for row in product((-1, 1), repeat=8))
        assert tails/256 == ref['sign_p']
        ratios = []
        for item in ref['cost'].values():
            for i in range(2):
                assert isclose(item['train'] + item['load'] + item['calibration'][i]
                               + item['service'][i], item['full'][i], abs_tol=1e-12)
            fractions = [max(item[k])/min(item[k]) for k in ('full', 'mean')]
            assert fractions[0] <= 1.05 and fractions[1] <= 1.1
            ratios.append(fractions[0])
        yield dict(experiment=folder.name, game=game, clock=clock, pair=matchup, wdl=ref['strict_wdl'],
                   score=ref['score'], sign_p=tails/256, largest_ratio=max(ratios))


def main(q):
    src = (q / 'tools/reply').resolve()
    verify(src)
    rows = []
    for g in GAMES:
        rows.extend(result(src / "joint", g, 7000, False))
        for clock, extra in [(7000, False), (3500, False), (7000, True)]:
            rows.extend(result(src / ('guard' if extra else 'evidence'), g, clock, extra))
    assert len(rows) == 24
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    main(Path(sys.argv[1]))
