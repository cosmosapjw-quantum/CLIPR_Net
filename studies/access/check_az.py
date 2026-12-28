"""After running az.py, verify signed score counts from the report."""
import json
import math
from pathlib import Path
import sys


def check(d):
    assert len(d['trials']) == 8
    assert d['ntrain'] == 768 and d['ntest'] == 512
    for block in d['trials']:
        assert block['parity'] == 132
        p = block['paired']
        x = block['stats']
        assert x['fixed']['wide'] == 0 and x['wide']['wide'] == 512
        assert x['roles']['wins']-x['summary']['wins'] == p['helped']-p['harmed']
        assert p['helped']+p['harmed'] <= p['attainable']
        assert p['helped']+p['harmed'] <= p['changed'] <= p['different_gate']
        for name, stat in x.items():
            assert stat['continuation_visits'] == 12*stat['continuation_calls']
            for i in (0,1):
                elapsed = block['setup'][i]+stat['service'][i]
                if name in block['fits']:
                    elapsed += block['train'][i]+block['fits'][name][i]
                assert math.isclose(stat['full'][i],elapsed,rel_tol=1.e-10)
    for name, row in d['roles_minus'].items():
        diff = d['totals']['roles']['wins']-d['totals'][name]['wins']
        assert math.isclose(row['delta'],diff/4096)
        assert row['matched'] == all(1/1.05 <= x <= 1.05 for x in row['ratio'])


if __name__=='__main__':
    check(json.loads(Path(sys.argv[1]).read_text()))
    print('Checked eight blocks, clock components and paired counts')
