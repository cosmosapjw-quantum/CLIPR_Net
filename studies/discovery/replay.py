"""Replay deterministic results of the installed distribution. Timing is hardware specific."""
import json
from pathlib import Path

import torch

from clipr_discovery.trial import run
from experiment import clean


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = Path(__file__).resolve().parent
    for name in ('tiled', 'trials'):
        data = json.loads((root / (name + '.json')).read_text())
        for row in data['fixed']:
            k = row['K']
            actual = run(row['seed'], K=k, h=k//4, method=row['method'])
            fixed = {key: val for key, val in row.items()
                     if key not in ('K', 'cpu_wall', 'collection', 'fit')}
            if fixed != {key: actual[key] for key in fixed}:
                raise AssertionError((name, k, row['method'], row['seed']))
        print(name, len(data['fixed']), 'fixed outcomes reproduced', flush=True)
        if 'clean' in data and clean() != data['clean']:
            raise AssertionError('clean benchmark mismatch')
        for record in data.get('controls', []):
            rows = [run(i, errors=record['d'], condition=record['condition'])
                    for i in range(24000, 24000+record['n'])]
            for key in ['found', 'accepted', 'wins', 'compared', 'proposed']:
                total = sum(r[key] if key != 'proposed' else r['prediction'] is not None for r in rows)
                if total != record[key]:
                    raise AssertionError((record, key, total))
    print('Clean sample and control totals reproduced.')


if __name__ == '__main__':
    main()
