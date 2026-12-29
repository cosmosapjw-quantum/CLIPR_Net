"""Scalar population integration and delay checks, independent of the simulation RNG."""
import math
import itertools as it
from fractions import Fraction as F
import json
import numpy as np
from repair import one, run, design, source, dense, code, drain, tied_max


def population():
    old = new = disagreement = wins = 0
    cond = [0]*6
    events = 0
    for row in it.product((-1, 1), repeat=9):
        x, r = row[:8], row[8]
        a, b, c, u = [x[i]*x[i+1] for i in range(0, 8, 2)]
        d = sorted([a, b, c])[1]
        f = sorted([a, -u, c])[1]
        m = F(72*f+18*a+6*r, 100)
        old += (1+d*m)/2
        new += (1+f*m)/2
        if d != f:
            disagreement += 1
            wins += (1+f*m)/2
        if a != c:
            events += 1
            for k, (i, j) in enumerate(it.combinations([2, 3, 6, 7], 2)):
                cond[k] += x[i]*x[j]*m
    assert old/512 == F(725, 1000) and new/512 == F(905, 1000)
    assert disagreement == 128 and wins/disagreement == F(86, 100)
    assert [v/events for v in cond] == [0]*5+[F(-72, 100)]
    def tail(p, k):
        return sum(math.comb(20, j)*p**j*(1-p)**(20-j) for j in range(k, 21))
    assert tail(.5, 15) < .05 < tail(.5, 14)
    return {'false_promotion_bound': tail(.5, 15), 'oracle_power': tail(.86, 15),
            'states': 512, 'oracle_gain': float((new-old)/512)}


def check_channel():
    assert tied_max(np.array([[.1, .1+5e-12], [.1, .1+2e-11]])).tolist() == [0, 1]
    # All signs +1. At lag two, the first and second eligible probes must match.
    x = np.ones((1, 2, 8), int)
    r = np.ones((1, 2), int)
    pool = np.array([list(range(6))])
    gate = np.ones_like(r, bool)
    for success in (True, False):
        h, s, k = one(x, r, np.array([[False, False, success, success]]),
                      gate, pool, True)
        assert h.item()==0 and s.item()==2*int(success)-1 and k.item()==2
    # No gate can acquire evidence.
    assert one(x, r, np.zeros((1,4), bool), ~gate, pool, True)[2].item()==0
    # Scalar dense reconstruction with stable ordering on ties.
    rng = np.random.default_rng(3175)
    t = design(rng, 32)[1]
    x, r, due = source(rng, 83, *t)
    estimate = code(*dense(x, drain(r, due)))
    for row in range(len(x)):
        scores = []
        for j, (i, k) in enumerate(it.combinations(range(8), 2)):
            m = sum(int(r[row,b])*int(x[row,b,i])*int(x[row,b,k])*
                    (1 if due[row,b+2] else -1) for b in range(83))
            scores.append((-abs(m), j, (j+1)*(1 if m>=0 else -1)))
        assert sorted(t[2] for t in sorted(scores)[:3])==list(estimate[row])


def audit(rows):
    n = rows["trials"]
    assert len(rows['rows']) == 48
    for q in rows['rows']:
        assert 0 <= q['approved'] <= n
        if 'exact' in q:
            assert 0 <= q['approved_exact'] <= min(q['approved'], q['exact']) <= n
        if q['mode'] == 'dense':
            assert q['products'] == q['budget']*28*n
    pairs = {(q['mode'], q['budget']):q for q in rows['rows'] if q['law']=='replacement'}
    for mode, ref in [('info','cycle'), ('six','dense')]:
        for t in [64,128,256,512]:
            a, b = pairs[mode, t], pairs[ref, t]
            assert a['new_only']-a['ref_only'] == a['approved_exact']-b['approved_exact']
            if mode=='info':
                assert a['products']==b['products']
    assert run(12)==run(12)


if __name__ == '__main__':
    check_channel()
    results = population()
    audit(json.load(open('measurements.json')))
    print(json.dumps(results, indent=1))
