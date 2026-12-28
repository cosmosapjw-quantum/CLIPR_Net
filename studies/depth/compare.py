"""Verify the cross-repository inputs. Use original archived receipts, not a new run."""
import hashlib
from pathlib import Path
import sys
import json


def verify(d):
    files={'SHA256SUMS':'ecab30c3ee015e5131331253a43bc063b509026492f545f3c542fcbdff8dd7ff',
           'evidence/summary.json':'f54c6ffe96734a42ccd91f907221fb1a1e30963f5241b8d476c4d8111f0ab945',
           'sensitivity/summary.json':'7c6824035659e5e187f1731432ad891304bfe8ac86485074ace6e993b9747800'}
    for f,h in files.items():
        assert hashlib.sha256((d/f).read_bytes()).hexdigest()==h
    for line in (d/'SHA256SUMS').read_text().splitlines():
        h,p=line.split('  ',1)
        assert hashlib.sha256((d/p).read_bytes()).hexdigest()==h
    a,b=[json.loads((d/f).read_text()) for f in list(files)[1:]]
    assert (a['games'],b['games'])==(1152,1344)
    assert a['moves']+b['moves']==78537 and a['passes']+b['passes']==775
    contrasts=[r for s in (a,b) for c in s['cells'].values() for r in c['comparisons'].values()]
    assert len(contrasts)==26
    for r in contrasts:
        assert sum(r['strict_wdl'])==96
        assert abs((r['strict_wdl'][0]+r['strict_wdl'][1]/2)/96-r['score'])<1e-12
        for cost in r['cost'].values():
            totals=[cost['base']+x for x in cost['service']]
            assert totals==cost['full'] and max(totals)<=1.05*min(totals)
            assert cost['mean_ratio']<=1.10 and cost['prefix_ratio']<=1.05
    primary=a['cells']['g15_7000']['comparisons']
    assert all(primary[k]['ci'][0]>.5 for k in ['Restore_Wide','Restore_Cut'])
    x=primary['Restore_Wide']
    assert x['breadth'][0]<x['breadth'][1] and x['depth'][0]>x['depth'][1]
    print(len(contrasts),'contrasts,',sum(r['late_games'] for r in contrasts),'games with time losses')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    verify(Path(sys.argv[1]))
