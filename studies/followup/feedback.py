"""Prospective paired policy evaluation with one delayed binary receipt.

For a deterministic policy selecting j, reward model m fixed before action A,
known propensity p_j > 0, and observed bit Y, use

    V_j = m_j + 1[A=j] (Y - m_j) / p_j.

Conditional on pre-action history, randomization makes E[V_j]=E[Y(j)].
Use the SAME receipt for the paired difference. This estimates one-step
value under the logging distribution, not the return of a different
trajectory. All receipts must arrive. No censoring adjustment, simultaneous
test, optional stopping guarantee, or hidden counterfactual labels here.

When A is uniform, replacing the unchosen outcome by 1-Y distorts levels
but the distortions cancel for a fixed contrast, even without complementary
rewards. That contrast equals the above one with both m_j=1/2. Reusing
post-fit predictions on replay or changing propensities breaks the argument.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from fractions import Fraction as F
import json
import math
import random


def _natural(value):
    return type(value) is int and value >= 0


def _probability(x):
    return type(x) in (int, float) and 0 <= x <= 1 and math.isfinite(x)


def _arm(x):
    return type(x) is int and x in (0, 1)


@dataclass(frozen=True)
class Issued:
    serial: int
    tick: int
    due: int
    candidate: int
    reference: int
    probability_one: float
    means: tuple[float, float]
    action: int


@dataclass(frozen=True)
class Score:
    serial: int
    candidate_value: float
    reference_value: float

    @property
    def difference(self):
        return self.candidate_value - self.reference_value


def _estimate(policy, action, y, probability_one, means):
    if policy != action:
        return means[policy]
    p = probability_one if action else 1 - probability_one
    return means[policy] + (y - means[policy]) / p


class DelayedPair:
    """In-memory, single-threaded assessment. Allocate a fresh serial per decision.

    Supply policies and outcome means from past data ONLY. The logger draws
    the action after freezing those inputs. Use a private random seed
    independent of the reward process. Replay may update the model, never
    call issue/receive for old data. Each pending serial is consumed once.
    """

    def __init__(self, seed: int, min_propensity: float = 0.05):
        if not _natural(seed) or not _probability(min_propensity) or not 0 < min_propensity <= .5:
            raise ValueError("seed or support bound")
        self._rng = random.Random(seed)
        self._eps = min_propensity
        self._clock = 0
        self._next = 0
        self._open: dict[int, Issued] = {}
        self._total = 0.0

    @property
    def pending(self):
        return len(self._open)

    @property
    def count(self):
        return self._next - self.pending

    def issue(self, tick, delay, candidate, reference, probability_one, means=(.5, .5)):
        if not _natural(tick) or tick < self._clock or not _natural(delay) or delay < 1:
            raise ValueError("nonmonotone clock or invalid delay")
        if not _arm(candidate) or not _arm(reference):
            raise ValueError("invalid policy")
        if not (_probability(probability_one) and 0 < probability_one < 1
                and self._eps <= probability_one <= 1 - self._eps):
            raise ValueError("insufficient support")
        frozen = tuple(means)
        if len(frozen) != 2 or not all(map(_probability, frozen)):
            raise ValueError("invalid outcome predictions")
        row = Issued(self._next, tick, tick + delay, candidate, reference,
                     probability_one, frozen, int(self._rng.random() < probability_one))
        self._open[row.serial] = row
        self._clock = tick
        self._next += 1
        return row

    def receive(self, serial, tick, action, bit):
        if not _natural(serial) or serial not in self._open:
            raise ValueError("unknown or already consumed receipt")
        row = self._open[serial]
        if not _natural(tick) or tick < max(row.due, self._clock):
            raise ValueError("premature receipt or nonmonotone clock")
        if not _arm(action) or action != row.action or not _arm(bit):
            raise ValueError("mismatched action or invalid bit")
        args = action, bit, row.probability_one, row.means
        score = Score(serial, _estimate(row.candidate, *args), _estimate(row.reference, *args))
        if not math.isfinite(score.difference) or not math.isfinite(self._total + score.difference):
            raise ArithmeticError("unstable importance weight")
        self._total += score.difference
        self._clock = tick
        del self._open[serial]
        return score

    def final_mean(self):
        if self.pending or not self.count:
            raise ValueError("empty or incomplete cohort")
        return self._total / self.count


def _legacy(policy, a, y):
    return y if policy == a else 1 - y


def exact_control(p1=(F(9, 10), F(8, 10)), logging=(F(1, 10), F(9, 10))):
    """Exact expectations over (context, observed action, bit), no simulation.

    Each context has mass 1/2. Action 0 pays with probability 1/2.
    Candidate chooses 1 in context 0 and 0 in context 1. Reference does
    the opposite. Means are deliberately misspecified but predictable.
    """
    out = dict.fromkeys(("true", "legacy", "paired", "true_candidate",
                         "legacy_candidate", "paired_candidate"), F(0))
    for c in (0, 1):
        prob = (F(1, 2), p1[c])
        policy, reference = 1-c, c
        out["true"] += (prob[policy]-prob[reference])/2
        out["true_candidate"] += prob[policy]/2
        for a in (0, 1):
            for bit in (0, 1):
                mass = (logging[c] if a else 1-logging[c]) * (prob[a] if bit else 1-prob[a]) / 2
                args = a, bit, logging[c], (F(3, 5), F(1, 4))
                v = _estimate(policy, *args)
                w = _legacy(policy, a, bit)
                out["paired"] += mass * (v - _estimate(reference, *args))
                out["legacy"] += mass * (w - _legacy(reference, a, bit))
                out["paired_candidate"] += mass * v
                out["legacy_candidate"] += mass * w
    return {k: str(v) for k, v in out.items()}


def run(n=32_768, seed=28122026):
    """Known-propensity paired check. One Bernoulli draw per scene, delay 3."""
    logger = DelayedPair(seed)
    env = random.Random(seed + 1000000)
    queue = {}
    old = 0
    for t in range(n + 3):
        if t in queue:
            row, y = queue.pop(t)
            logger.receive(row.serial, t, row.action, y)
            old += _legacy(row.candidate, row.action, y) - _legacy(row.reference, row.action, y)
        if t < n:
            c = env.randrange(2)
            row = logger.issue(t, 3, 1-c, c, (.1, .9)[c], means=(.6, .25))
            y = int(env.random() < ((.9, .8)[c] if row.action else .5))
            queue[row.due] = row, y
    return dict(seed=seed, issued=n, received=logger.count, delay=3,
                legacy_difference=old/n, paired_difference=logger.final_mean())


def main():
    cli = argparse.ArgumentParser(description="Single-read delayed policy-value check")
    cli.add_argument("--n", type=int, default=32768)
    cli.add_argument("--seed", type=int, default=28122026)
    args = cli.parse_args()
    if args.n < 1 or args.seed < 0:
        cli.error("positive sample count and nonnegative seed required")
    print(json.dumps(dict(scope="Estimator control only. No trained-model or deployment claim.",
                          uniform=exact_control(logging=(F(1, 2),)*2),
                          nonuniform=exact_control(), zero_effect=exact_control(p1=(F(4, 5),)*2),
                          simulation=run(args.n, args.seed)), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
