"""Exact finite decision experiment. No game-specific rules or external data."""
from fractions import Fraction as F
from math import comb, log
import json


def count_success(width, repetitions, high=F(4, 5), low=F(1, 5)):
    """Success given the target is retained. Uniform ties, independent bits."""
    if min(width, repetitions) < 1 or not 0 <= low <= high <= 1:
        raise ValueError("invalid independent probe law")
    def mass(p, k):
        return comb(repetitions, k) * p**k * (1 - p)**(repetitions - k)
    total, below = F(), F()
    for k in range(repetitions + 1):
        same = mass(low, k)
        total += mass(high, k) * sum(
            comb(width-1, j) * same**j * below**(width-1-j) / (j+1)
            for j in range(width))
        below += same
    return total


def decision(rows):
    """Each row is (probability, observable, eligible, punctual, Q, choice).
    Q has one entry per action. Record must determine the eligible set.
    Returns unnormalized score factors, including actual posterior regret.
    """
    weights, menus, policy = {}, {}, {}
    total, coverage, actual, punctual = F(), F(), F(), F()
    for p, obs, eligible, ok, q, choice in rows:
        if p < 0 or ok not in (0, 1) or any(not 0 <= x <= 1 for x in q):
            raise ValueError("invalid probability or reward")
        if choice not in eligible or not set(eligible) <= set(range(len(q))):
            raise ValueError("illegal action")
        if menus.setdefault(obs, set(eligible)) != set(eligible):
            raise ValueError("support is not measurable")
        if policy.setdefault(obs, choice) != choice:
            raise ValueError("unobserved decision information")
        total += p
        punctual += p * ok
        coverage += p * ok * max(q[a] for a in eligible)
        actual += p * ok * q[choice]
        bucket = weights.setdefault(obs, {a: F() for a in eligible})
        for a in eligible:
            bucket[a] += p * ok * q[a]
    if total != 1:
        raise ValueError("probabilities must sum to one")
    bayes = sum(max(b.values()) for b in weights.values())
    return dict(punctual=punctual, timely_coverage=coverage,
                vulnerability=bayes / coverage if coverage else None,
                best=bayes, score=actual, regret=bayes-actual)


def frac(x):
    return dict(exact=str(x), value=float(x))


def frame(covered_punctual, gate=F(17, 20), coverage=F(1, 2)):
    joint = (covered_punctual, gate-covered_punctual,
             coverage-covered_punctual, 1-coverage-gate+covered_punctual)
    if min(joint) < 0:
        raise ValueError("infeasible joint law")
    wide, deep = count_success(8, 1), count_success(2, 3)
    return dict(joint_probabilities=[frac(z) for z in joint],
                broad=frac(gate*wide), selective=frac(covered_punctual*deep),
                difference=frac(covered_punctual*deep-gate*wide))


def run():
    wide, deep = count_success(8,1), count_success(2,3)
    gate, cover = F(17,20), F(1,2)
    return dict(
        scope="Exact repeated binary measurements, no engine data",
        observed_width=[8,2], setup=[0,2], probes_per_move=[1,3],
        work=[8,8], mean_delivery=frac(8 + (1-gate)),
        availability=frac(gate), nominal_pair_coverage=frac(cover),
        conditional_success=[frac(wide),frac(deep)],
        min_entropy_nats=[-log(wide),-log(deep)],
        timely_conditional_coverage_threshold=frac(wide/deep),
        joint_threshold=frac(gate*wide/deep),
        broad_to_selective_ratio_if_independent=frac(wide/(cover*deep)),
        joint_order=["timely covered","timely missed","late covered","late missed"],
        late_all_missed=frame(cover),
        independent=frame(cover*gate),
        late_all_covered=frame(cover+gate-1),
        under_equal_prior=[
            dict(actions_tested=m, probes_each=k, setup=8-m*k,
                 conditional=frac(count_success(m,k)),
                 unconditional=frac(F(m,8)*count_success(m,k)))
            for m,k in [(8,1),(4,2),(2,4),(1,8)]])


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
