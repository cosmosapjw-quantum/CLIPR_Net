"""Exact policy integration, independent binary check and delayed feedback experiment."""
from itertools import combinations, permutations, product
from functools import lru_cache
import json
import math
import numpy as np

K = 3
S = tuple((-1, 1))
ROWS = np.array([[0, 0, 0], [2, 3, 0], [-2, 0, 3]], dtype=float)
PAIRS = list(combinations(range(K), 2))
CASES = np.stack([ROWS[:, list(p)] for p in permutations(range(K))])
NS = [128, 8192, 262144]
TRIALS = 8
ALPHA = 0.05
DELAY = 7


def candidate_values(a, first, u, second):
    return np.array([a[:, first]*u + a[:, second]*v for v in S])


def policy(a, adaptive):
    """Enumerate 3 x 2 x 2 possible acquisition plans; tie order is lexicographic."""
    rows = []
    for j in range(K):
        others = [k for k in range(K) if k != j]
        for m, n in product(others, repeat=2):
            if not adaptive and m != n:
                continue
            val = np.concatenate([candidate_values(a,j,-1,m), candidate_values(a,j,1,n)])
            rows.append((float(val.max(axis=1).mean()), j,m,n,val.argmax(axis=1)))
    return max(rows, key=lambda x:x[0])


def truth(t, rule):
    """Independently average outcomes over the 8 complete assignments."""
    _, j,m,n,answers = rule
    gain = 0.
    for raw in product(S, repeat=3):
        k = m if raw[j] < 0 else n
        idx = 2*int(raw[j] > 0)+int(raw[k] > 0)
        gain += t[answers[idx]] @ np.array(raw)
    return gain / 8


def fit(t, n, rng):
    # For each action and each pair to be read, collect n/2 fresh decisions.
    # A row and the column identities are supplied only to the simulator.
    # The estimator receives one action's bit and only the two requested signs.
    a = np.zeros_like(t)
    m = n//2
    for arm, (i,j) in product(range(K), PAIRS):
        x = rng.integers(0,2,(m,3),dtype=np.int8)*2-1
        score = (x*t[arm]).sum(axis=1)
        y = np.where(rng.random(m) < .5+score/10.,1,-1)
        # Frozen exploration permits batched collection. Deliver in order and drain.
        emitted = np.zeros(m+DELAY,dtype=np.int8)
        emitted[DELAY:] = y
        for k in (i,j):
            a[arm,k] += np.sum(emitted[DELAY:]*x[:,k])
    return a*(5./n)


def binary_check():
    @lru_cache(None)
    def optimum(d,c,k):
        if not k:
            return abs(d)
        return max(sum(optimum(d+v*s,c[:i]+c[i+1:],k-1) for s in S)/2
                   for i,v in enumerate(c))
    tested = 0
    for c in product(range(-2,3), repeat=4):
        for d,k in product(range(-3,4),range(5)):
            active = sorted(c,key=abs,reverse=True)[:k]
            answer = sum(abs(d+sum(s*a for s,a in zip(bits,active)))
                         for bits in product(S,repeat=k))/(2**k)
            assert optimum(d,c,k)==answer
            tested += 1
    return tested


def run():
    assert all(truth(t,policy(t,True))==2.5 and truth(t,policy(t,False))==2.25
               for t in CASES)
    assert all(sum((t@x).max() for x in product(S,repeat=3))/8==2.75 for t in CASES)
    assert [max(candidate_values(ROWS,1,u,k).max(axis=1).mean()
                for k in [0,2]) for u in S] == [1.5,3.5]
    # A second response that duplicates the first may break fixed largest-first.
    # With d=3x+3y+z and y=-x, the two largest observations have zero value.
    bad = [(x,-x,z) for x,z in product(S,repeat=2)]
    assert all(3*x+3*y==0 for x,y,z in bad)
    assert sum(abs(3*x+3*y+z) for x,y,z in bad)/len(bad)==1
    count = binary_check()
    out = dict(binary_cases=count, exact=[2.25,2.5,2.75], runs=[])
    for n in NS:
        err = math.sqrt(50*math.log(2*CASES.size*TRIALS*len(NS)/ALPHA)/n)
        stats = []
        for seed in range(TRIALS):
            rng = np.random.default_rng(82000+n+seed)
            for t in CASES:
                a = fit(t,n,rng)
                fixed,adapt = policy(a,False),policy(a,True)
                f,r = truth(t,fixed),truth(t,adapt)
                certify = adapt[0]-fixed[0] > 4*err
                stats.append([f,r,r if certify else f,int(certify),
                              np.max(np.abs(a-t)),int(r>2.25),int(r<f)])
        s = np.array(stats)
        out['runs'].append(dict(n=n, drawings=n*9//2, radius=err,
            avg_raw=s[:,:3].mean(axis=0).tolist(),
            success=(.5+s[:,:3].mean(axis=0)/10).tolist(),
            certified=int(s[:,3].sum()), max_error=float(s[:,4].max()),
            beats_true_fixed=int(s[:,5].sum()), losses_to_fitted_fixed=int(s[:,6].sum())))
    return out


if __name__ == '__main__':
    print(json.dumps(run(),indent=2))
