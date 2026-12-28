"""Finite support recovery with delayed, fallible, single-bit observations."""
import json
from fractions import Fraction
from math import comb

import numpy as np

from .geometry import pack, projector, rowspace


def cutoff(positive, negative, alpha=Fraction(1, 20)):
    # Exact probabilities. 1/20 for low cells, 16/20 for high.
    # The two binomial numerators have the same denominator, so no rounding.
    if positive <= 0 or negative <= 0 or not 0 < alpha < 1:
        raise ValueError("invalid family")
    for m in range(1, 500):
        den = 20**m
        left, right = 0, den
        choices = []
        for k in range(1, m+1):
            j = k-1
            left += comb(m,j) * 16**j * 4**(m-j)
            right -= comb(m,j) * 19**(m-j)
            choices.append((positive*left + negative*right, k, left, right))
        bound, k, fn, fp = min(choices)
        if Fraction(bound,den) <= alpha:
            return dict(m=m, threshold=k, bound=float(Fraction(bound,den)),
                        fn=float(Fraction(fn,den)), fp=float(Fraction(fp,den)),
                        previous_best=previous if m>1 else None)
        previous = float(Fraction(bound,den))
    raise ValueError("increase the design range")


def observations(high, m, seed, p0=.05, p1=.8):
    # Each pass visits all cells once in a random order. One choice per reset
    # episode, with no refitting before the cohort is fully observed.
    rng=np.random.default_rng(seed)
    prob=np.where(high.ravel(),p1,p0)
    cells=np.concatenate([rng.permutation(len(prob)) for _ in range(m)])
    bits=rng.random(len(cells))<prob[cells]
    due=np.arange(len(cells))+8
    if (np.diff(due)!=1).any() or due[-1]!=len(cells)+7:
        raise AssertionError("delivery")
    return np.bincount(cells,weights=bits,minlength=len(prob)).reshape(high.shape).astype(int)


def estimate(support, high, a, p):
    complete=(support.sum(axis=-1)==1).all(axis=-1)
    f=np.flatnonzero(complete)
    d=np.zeros((len(f),p.shape[0]))
    if len(f):
        index=np.arange(len(f))
        for side,sign in ((0,1),(1,-1)):
            j=support[f,side].argmax(axis=1)
            d[index,a[f,j]]+=sign
    rank,ph=projector(d)
    return dict(completed=len(f),fp=int((support&~high).sum()),fn=int((~support&high).sum()),
                rank=rank,distance=float(np.linalg.norm(p-ph,2)))


def main():
    rows,a,t,_=pack(5)
    high=(a[:,None,:]==t[:,:,None])
    n1=int(high.sum())
    n0=int((~high).sum())
    assert n1==516 and n0==8256
    target,p=projector(rowspace(t,5))
    plan=cutoff(n1,n0)
    m,k=plan["m"],plan["threshold"]
    assert plan["bound"]<=.05<plan["previous_best"]
    z=observations(high,m,1117201)
    naive=estimate(z>0,high,a,p)
    filtered=estimate(z>=k,high,a,p)
    violating=estimate(observations(high,m,1117201,.20,.65)>=k,high,a,p)
    assert filtered["rank"]==target and filtered["distance"]<1.e-10
    assert naive["rank"]!=target and naive["fp"]>0
    # Multiple high-probability cells on each side. This abstract reward
    # experiment does not use four-in-line rules.
    true=np.array([[1.,1.,-1.,-1.]])
    eye=np.eye(4)
    cross=np.stack([eye[i]-eye[j] for i in (0,1) for j in (2,3)])
    assert projector(true)[0]==1 and projector(cross)[0]==3
    intervals=[]
    for s in range(1117211,1117311):
        count=observations(high,m,s)
        intervals.append(int(np.count_nonzero((count>=k)!=high)))
    failures=sum(x>0 for x in intervals)
    assert abs(plan['bound']-n1*plan['fn']-n0*plan['fp'])<1.e-13
    expected=1-(1-plan['fn'])**n1*(1-plan['fp'])**n0
    return dict(design=plan,cohort_size=m*(n1+n0),mover_orientations=2*len(rows),
                alternatives=a.shape[1],positive=n1,negative=n0,delay=8,
                boundary_law_family_failure=expected,uniform_bound=plan['bound'],
                seed=1117201,one_hit=naive,thresholded=filtered,
                outside_assumptions=violating,replicate_seed_min_max=[1117211,1117310],
                independent_replicates=100,cohorts_with_any_mistake=failures,
                errors_by_cohort=intervals,multiple_winner_true_rank=1,
                multiple_winner_forced_edges_rank=3,
                scope="Designed binary rewards with known probability gap. No game strength claim.")


if __name__=="__main__":
    print(json.dumps(main(),indent=2,allow_nan=False))
