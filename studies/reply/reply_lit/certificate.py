"""One-reply worst-case decision diagnostic. Scores in units of 1/4 for finite checks."""
from collections import Counter
from itertools import combinations_with_replacement, product
import json


def bounds(u, m, v, pair=None):
    """Return extremal changes in m-v on a product of intervals with u>=m.

    Optionally condition on a justified interval for m-v. None means that
    even a tie-winning incumbent is incompatible with the constraints.
    """
    for interval in [u,m,v] + ([] if pair is None else [pair]):
        if not interval[0] <= interval[1]:
            raise ValueError('unordered endpoints')
    cap = min(m[1], u[1])
    if cap < m[0]:
        return None
    low, high = m[0]-v[1], cap-v[0]
    if pair is not None:
        low, high = max(low,pair[0]), min(high,pair[1])
    return (low, high) if low <= high else None


def decide(interval):
    if interval is None:
        return 'inconsistent'
    if interval[1] <= 0:
        return 'safe'
    if interval[0] > 0:
        return 'forced'
    return 'unresolved'


def unrestricted_completions(u, m, v):
    """Explicit two-action minimax. Priority order of root actions is fixed."""
    worlds = []
    for own, rival, reply in product(*(range(a,b+1) for a,b in (u,m,v))):
        before = [own, rival]
        if before.index(max(before)) != 0:
            continue
        after = [min(own,reply), rival]
        worlds.append((rival-reply,after.index(max(after)),max(after)-after[0]))
    return worlds


def oracle(worlds):
    if not worlds:
        return 'inconsistent', None
    diffs, flipped, losses = zip(*worlds)
    label = 'forced' if min(flipped) else 'unresolved' if max(flipped) else 'safe'
    return label, (min(diffs),max(diffs),min(losses),max(losses))


def compare(interval, worlds):
    value = decide(interval)
    actual, extrema = oracle(worlds)
    if value != actual:
        raise AssertionError((value,actual,interval,worlds))
    if interval is not None:
        a,b=interval
        if extrema != (a,b,max(0,a),max(0,b)):
            raise AssertionError((extrema,interval,worlds))
    return actual


def run():
    boxes = list(combinations_with_replacement(range(5),2))
    delta = list(combinations_with_replacement(range(-4,5),2))
    base, paired, refinement = Counter(),Counter(),Counter()
    for u,m,v in product(boxes,repeat=3):
        worlds = unrestricted_completions(u,m,v)
        status = compare(bounds(u,m,v),worlds)
        base[status]+=1
        for a,b in delta:
            with_pair = [w for w in worlds if a <= w[0] <= b]
            kind = compare(bounds(u,m,v,(a,b)),with_pair)
            paired[kind]+=1
            refinement[status+' to '+kind]+=1
    return dict(units='quarter points',boxes=dict(base),paired=dict(paired),
                transitions=dict(refinement),tests=sum(base.values())+sum(paired.values()))


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,indent=2))
