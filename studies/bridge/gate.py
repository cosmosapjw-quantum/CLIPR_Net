"""Secondary mechanisms, same fresh public panels. No learned timing claim."""
import json
import time
from pathlib import Path

import torch
from clipr_discovery.bridge import one_path, solve, exact_rates
from world import draw, states, SIZE
from run import gen, PANEL

TESTS = {'cheap': (0,0), 'largest': (0,0), 'selected': (0,0),
         'priced': (.6,0), 'both_costs': (.6,3)}


def test(seed, name):
    price, activation = TESTS[name]
    g=gen(seed+200000+100*SIZE[-1])
    weights=torch.tensor(SIZE)-4
    rates=exact_rates()
    hits=active=paid=work=expect=0
    for _ in range(PANEL//256):
        records=draw(256,SIZE,g)
        # Tie guess positive outside the activated subset.
        base=[(r.b+r.b.roll(-1,1)).sign() for r in records]
        touching=torch.stack([z.gather(1,r.targets).ne(0).sum(1)
                              for r,z in zip(records,base)],1)
        expect += float((touching.sum()+256*weights.sum())*.5)
        if name!='cheap':
            path,k,delta=one_path(states(records),weights,touching,rates,price,
                                  activation,largest=name=='largest')
            expect += float(delta.sum())
            paid += int(k.sum())
            for i,r in enumerate(records):
                use=path==i
                # A selected slice alone goes through the nonlocal solver.
                if not use.any():
                    continue
                z=r.observe(k*use)
                base[i][use]=solve(r.b[use],z[use])
                active+=int(use.sum())
                work+=int(use.sum())*SIZE[i]
        hits+=sum(int(r.score(s)[2].sum()) for r,s in zip(records,base))
    assert paid<=2*active and active<=PANEL and work<=max(SIZE)*active
    return [hits,active,paid,work,expect]


if __name__=='__main__':
    torch.set_num_threads(1)
    out={}
    for i,seed in enumerate(range(74400,74406)):
        for name in list(TESTS)[i%5:]+list(TESTS)[:i%5]:
            out.setdefault(name,[]).append(test(seed,name))
    print(json.dumps(out,sort_keys=True,indent=1))
