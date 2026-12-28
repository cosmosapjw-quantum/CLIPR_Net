"""Finite check of completed-path diagnostics. No data from engine search."""
from itertools import product
from fractions import Fraction
import json
def one(path_list):
    n = len(path_list)
    counts = [sum(a == b for a,d in path_list) for b in {a for a,d in path_list}]
    survival = [sum(d >= h for a,d in path_list) for h in range(1,4)]
    assert sum(survival)==sum(d for a,d in path_list)
    eff = Fraction(n*n,sum(k*k for k in counts)) if n else None
    if n:
        assert 1<=eff<=len(counts)
        assert (eff==len(counts)) == (min(counts)==max(counts))
    return dict(n=n,breadth=len(counts),effective=float(eff) if eff else None,survival=survival)
def main():
    count = 0
    for n in range(5):
        for paths in product(product(range(3),range(4)),repeat=n):
            one(paths)
            count += 1
    print(json.dumps(dict(count=count,broad=one([(i,1) for i in range(8)]),
                       deep=one([(i,3) for i in range(2)]),empty=one([])),indent=2))
if __name__=='__main__':
    main()
