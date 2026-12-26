"""Prospective CPU study for the six-bit world, separate from the J06-pinned benchmark.

Run with PYTHONPATH=src python -m studies.joint.prospective --seed 22612001 --blocks 3.
Standard output only. A smoke run is not a locked confirmation or evidence of
equal cost. The null is success <= 0.60 on a frozen parity stratum of one
probed arm, NOT superiority to the direct policy. The simulator has a known
constant default. Its random probe schedule is independent of rewards. The
one-sided tail requires independent Bernoulli observations under this null
(or a conditional success bound on every trial). A new data source would
require a new design. Each accepted relation expires after one block.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass

import numpy as np

from clipr_net.decision import ARMS, BASE, BITS, CHARACTERS, CUBE, N, action, proposal
from clipr_net.world import D, T, X, block, n, schedule, world
from studies.joint import screen

BUNDLE_G, BUNDLE_M = 4, 1
CUT = T // 2
MODES = ("direct", "cheap_proxy", "joint")


@dataclass(frozen=True, order=True)
class Pair:
    arm: int  # zero-based probe row. Deployed actions are numbered 1..4.
    mask: int
    sign: int

    def support(self, x):
        return CHARACTERS[self.mask - 1, x] == self.sign


def _check(x, y, slots):
    if (x.ndim != 2 or x.shape[0] != ARMS or x.dtype.kind not in "iu"
            or x.shape != y.shape or slots.shape != x.shape
            or np.any((x < 0) | (x >= N)) or not np.isin(y, (0, 1)).all()
            or slots.dtype.kind not in "iu" or np.any((slots < 0) | (slots >= T - D))
            or np.unique(slots).size != slots.size):
        raise ValueError("one distinct mature slot, context and observed bit per probe")


def freeze(x, y, slots, seed, previous=()):
    """One top pair per arm from released prefix only, plus incumbent retests.

    The gap immediately before CUT is not used for discovery or testing.
    Mask, sign and arm are independent of all suffix labels AND fitted MLP scores.
    """
    _check(x, y, slots)
    selected = set(previous)
    for a in range(ARMS):
        before = slots[a] < CUT - D
        if not before.any():
            continue
        bundles = screen.random_bundle_propose(
            BITS[x[a, before]], 2 * y[a, before].astype(np.int64) - 1,
            g=BUNDLE_G, m=BUNDLE_M, order=2, seed=seed + a,
        )
        masks = bundles["proposed_masks"]
        if masks:
            stat = bundles["mask_stats"]
            pair = min(masks, key=lambda k: (-abs(stat[k]), k))
            if stat[pair]:
                selected.add(Pair(a, sum(1 << i for i in pair), int(np.sign(stat[pair]))))
    return tuple(sorted(selected))


def _tail(wins, count):
    # Integer arithmetic for BASE = 3/5, including the no-observation case.
    return sum(math.comb(count, j)*3**j*2**(count-j)
               for j in range(wins, count+1)) / 5**count


def confirm(family, x, y, slots, looks):
    """Bonferroni over every frozen member, including missing strata, and all looks."""
    if type(looks) is not int or looks <= 0 or BASE != 0.60:
        raise ValueError("positive planned horizon and fixed simulator base required")
    passed = []
    evidence = []
    for pair in family:
        a = pair.arm
        support = (slots[a] >= CUT) & pair.support(x[a])
        count, wins = int(support.sum()), int(y[a, support].sum())
        adjusted = min(1.0, _tail(wins, count) * len(family) * looks)
        evidence.append(dict(**asdict(pair), count=count, wins=wins, adjusted=adjusted))
        if adjusted <= .05:
            passed.append(pair)
    return tuple(passed), evidence


def matched_audit(direct, deployed, x, y):
    """Score only prior overrides on actually matching randomized probes.

    These are observed failures, not paired causal regret or counterfactual outcomes.
    """
    chosen = deployed[x]
    matched = (chosen != direct[x]) & (chosen == np.arange(1, ARMS + 1)[:, None])
    return matched, matched & (y == 0)


def _attention(keys):
    # Scaled dot-product self-attention within one observed bit pattern.
    logits = keys @ keys.T / math.sqrt(keys.shape[1])
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


def reconstruct(scores, passed):
    """Spend only on accepted relations, retaining the direct action on ties."""
    direct = action(scores)
    chosen = direct.copy()
    best = np.maximum(BASE, scores.max(axis=0))
    paid = 0
    for pair in passed:
        positive = CUBE[pair.support(CUBE)]
        for value in np.unique(positive & pair.mask):
            rows = positive[(positive & pair.mask) == value]
            recovered = _attention(X[rows]) @ scores[pair.arm, rows]
            paid += 1
            improve = recovered > best[rows]
            chosen[rows[improve]] = pair.arm + 1
            best[rows[improve]] = recovered[improve]
    return chosen, paid


def update(scores, x, y, slots, seed, looks, previous, previous_direct, deployed):
    """Validate frozen pairs. A lapse withdraws a pair until fresh rediscovery."""
    family = freeze(x, y, slots, seed, previous)
    passed, evidence = confirm(family, x, y, slots, looks)
    matched, failures = matched_audit(previous_direct, deployed, x, y)
    # The override audit is a diagnostic, never evidence for a different arm.
    chosen, paid = reconstruct(scores, passed)
    meta = dict(family=[asdict(p) for p in family], tests=evidence,
                accepted=[asdict(p) for p in passed], paid=paid,
                expired=len(set(previous) - set(passed)),
                retained=len(set(previous) & set(passed)),
                audits=int(matched.sum()), failures=int(failures.sum()))
    return chosen, passed, meta


def _proxy(scores, x, y):
    # Same cheap proxy decision as Bank.apply(..., mode="proxy").
    approx, _ = proposal(x, y)
    weak = np.abs(approx[:, 0] - .5) <= .10 + math.sqrt(math.log(126) / (2*x.shape[1]))
    approx[weak] = .5
    candidate = action(approx)
    direct = action(scores)
    mu = np.vstack((np.full(N, BASE), approx))
    use = mu[candidate, CUBE] > np.maximum(BASE, mu[direct, CUBE])
    return np.where(use, candidate, direct)


def run(seed, blocks, mode, kind="mixed", steps=12, budget_ms=None):
    """Warm-process CPU wall time including simulation, fitting and all selection.

    A late table is discarded. The completed work is still charged and the
    run is ineligible for a budget claim. Probe losses count in total hits.
    """
    import torch
    from studies.joint.bench import _fit_mlp

    if (mode not in MODES or type(seed) is not int or seed < 0
            or type(blocks) is not int or blocks < 2 or type(steps) is not int or steps < 1
            or kind not in ("mixed", "mux", "fixed", "null", "reverse", "indep")
            or (budget_ms is not None and (not math.isfinite(budget_ms) or budget_ms <= 0))):
        raise ValueError("invalid stream settings")
    started = time.perf_counter_ns()
    dev = torch.device("cpu")
    grid = torch.from_numpy(X.reshape(N, 1, 2, 3))
    probabilities, cuts = world(seed, kind)
    direct = deployed = np.zeros(N, dtype=np.int64)
    incumbent = ()
    history = []
    correct = paid = 0
    for b in range(blocks):
        x, y, hits = block(seed, b, deployed, probabilities, cuts)
        correct += hits
        if b + 1 == blocks:
            break
        # Fitting on ALL matured probes is for next-block decisions only.
        # Neither this fit nor its action labels enter the frozen family.
        scores, _, _ = _fit_mlp(x, y, grid, dev, seed * 1000 + 10*b + 2, steps, None)
        candidate = action(scores)
        meta = dict(paid=0)
        if mode == "joint":
            slots = schedule(seed, n, b)[2]
            candidate, incumbent, meta = update(
                scores, x, y, slots, (seed*blocks+b)*ARMS, blocks-1, incumbent, direct, deployed,
            )
        elif mode == "cheap_proxy":
            candidate = _proxy(scores, x, y)
        paid += meta["paid"]
        direct = action(scores)
        elapsed = (time.perf_counter_ns() - started) / 1e6
        missed = budget_ms is not None and elapsed > budget_ms * (b+1) / blocks
        if missed:
            # No use of any late prediction or learned state, even for a baseline.
            direct = candidate = np.zeros(N, dtype=np.int64)
            incumbent = ()
        deployed = candidate
        history.append(dict(block=b, hits=hits, deadline_miss=missed,
                            changed=int((direct != deployed).sum()), **meta))
    wall = (time.perf_counter_ns() - started) / 1e6
    return dict(mode=mode, seed=seed, kind=kind, blocks=blocks, steps=steps,
                reads=blocks*T, probe_reads=blocks*ARMS*n, hits=correct, paid=paid,
                wall_ms=wall, budget_ms=budget_ms,
                within_budget=(budget_ms is not None and wall <= budget_ms
                               and not any(t["deadline_miss"] for t in history)),
                history=history)


def matched_cost(reference, comparator):
    """Like-quantile timing diagnostic. Does not grant a release verdict."""
    a, b = np.asarray(reference, dtype=float), np.asarray(comparator, dtype=float)
    if (a.ndim != 1 or a.shape != b.shape or len(a) < 2
            or not all(np.isfinite(v).all() and (v > 0).all() for v in (a, b))):
        raise ValueError("paired positive finite times required")
    ratio = np.quantile(b, [.5, .9]) / np.quantile(a, [.5, .9])
    return dict(median_ratio=float(ratio[0]), p90_ratio=float(ratio[1]),
                matched=bool(.95 <= ratio[0] <= 1.05 and .90 <= ratio[1] <= 1.10))


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--kind", default="mixed")
    parser.add_argument("--budget-ms", type=float)
    args = parser.parse_args()
    torch.set_num_threads(1)
    # Equal warm-up exposure. No outcome-based tuning.
    for mode in MODES:
        run(0, 2, mode, steps=1)
    runs = [run(mode=mode, **vars(args)) for mode in MODES]
    print(json.dumps(dict(scope="development_cpu_only", promotion_allowed=False,
                          m=BUNDLE_M, g=BUNDLE_G, delay=D, runs=runs), sort_keys=True))


if __name__ == "__main__":
    main()
