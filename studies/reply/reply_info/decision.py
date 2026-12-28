"""Exact controls for a timely binary switch. No board or engine parameters."""
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
import json


def probability(x):
    if not isinstance(x, (F, int)) or not 0 <= x <= 1:
        raise ValueError('use rational numbers in [0,1]')
    return F(x)


def signed_value(rows):
    """Atoms are (mass, on_time, receipt, incumbent, challenger)."""
    groups = defaultdict(lambda: [F(0), F(0)])
    total = base = late = F(0)
    for p, timely, z, a, b in rows:
        p, a, b = map(probability, (p, a, b))
        if type(timely) is not bool:
            raise ValueError('on_time must be binary')
        total += p
        base += p*a
        if timely:
            groups[z][int(b > a)] += p*abs(a-b)
        else:
            late += p*a
    if total != 1:
        raise ValueError('masses must sum to one')
    neg = sum((x[0] for x in groups.values()), F(0))
    pos = sum((x[1] for x in groups.values()), F(0))
    scale = pos+neg
    correct = sum((max(x) for x in groups.values()), F(0))
    gain = correct-neg-late
    return dict(base=base, positive=pos, negative=neg,
                expired_utility=late, weight=scale,
                prior_guess=max(pos, neg)/scale if scale else None,
                posterior_guess=correct/scale if scale else None,
                premium=correct-max(pos, neg), gain=gain, score=base+gain)


def cases(theta, expired_bad=F(1,64)):
    """The one bad class has mass 1/4. Total expired mass is 1/16."""
    late = F(1,16)
    if not 0 <= expired_bad <= late:
        raise ValueError('impossible timing coupling')
    for bad, p, fail in [(0, F(3,4), late-expired_bad), (1, F(1,4), expired_bad)]:
        for on, mass in [(True,p-fail),(False,fail)]:
            yield mass, on, bad, (theta if bad else F(1)), F(1,2)


def binary_tests(count, reliability):
    """Signals are independent conditional on the bad class."""
    q = probability(reliability)
    for bad, p in [(0, F(3,4)),(1,F(1,4))]:
        for bits in product(range(2), repeat=count):
            n = bits.count(bad)
            yield p*q**n*(1-q)**(count-n), True, bits, 1-bad, F(1,2)


def crossing(u, m, v):
    u, m, v = map(probability, (u,m,v))
    if m > u:
        raise ValueError('the chosen action must lead or tie')
    return u > m > v, max(F(0), m-min(u,v))


def run():
    return dict(independent=[dict(theta=t, **signed_value(cases(t)))
                             for t in (F(0),F(3,8))],
                correlated=[dict(theta=F(5,16), expired_bad=f,
                                 **signed_value(cases(F(5,16),f)))
                            for f in (F(0),F(1,64),F(1,16))],
                signals=[dict(accuracy=q, count=n, **signed_value(binary_tests(n,q)))
                         for q in (F(2,3),F(1)) for n in (0,1,2)])


if __name__=='__main__':
    print(json.dumps(run(), default=str, indent=2))
