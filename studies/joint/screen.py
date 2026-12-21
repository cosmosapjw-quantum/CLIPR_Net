"""Exploratory one-arm relation screen for independent, already released probes.

No gates in the installed package use this module. Inputs are packed context
indices and the observed bit of the single arm probed at each of those ticks.
"""
from dataclasses import dataclass
import json
from math import exp, log, sqrt

import numpy as np


def chars(x, masks):
    """Walsh characters in a bounded dictionary, without building a cube table."""
    q = np.bitwise_and(np.asarray(x)[:, None], np.asarray(masks, dtype=np.int64))
    for shift in (32, 16, 8, 4, 2, 1):
        q ^= q >> shift
    return 1.0 - 2.0 * (q & 1)


@dataclass(frozen=True)
class Proposal:
    masks: tuple
    coefficients: tuple
    intercept: float
    base: float

    def ask(self, x, single=False):
        k = 1 if single else len(self.masks)
        delta = chars(x, self.masks[:k]) @ np.asarray(self.coefficients[:k])
        return self.intercept + delta > self.base


def _positive_int(k):
    return isinstance(k, (int, np.integer)) and not isinstance(k, (bool, np.bool_)) and k > 0


def _data(context, bit, width):
    if not _positive_int(width) or width > 62:
        raise ValueError("need 1 to 62 context bits")
    x, y = np.asarray(context), np.asarray(bit)
    if (x.ndim != 1 or not x.size or x.dtype.kind not in "iu" or
            (x < 0).any() or (x >= 1 << int(width)).any()):
        raise ValueError("invalid context indices")
    if y.shape != x.shape or y.dtype.kind not in "biuf" or not np.isin(y, (0, 1)).all():
        raise ValueError("one released correctness bit per probe required")
    return x.astype(np.int64), y.astype(float)


def _discover(x, y, width, budget, terms, base, seed):
    n_masks = (1 << int(width)) - 1
    count = min(budget, n_masks)
    if count == n_masks:
        masks = np.arange(1, count + 1, dtype=np.int64)
    else:
        # Exogenous dictionary. It can miss the entire support on a large cube.
        masks = np.sort(np.random.default_rng(seed).choice(n_masks, count, replace=False) + 1)
    phi = chars(x, masks)
    beta = (y - 0.5) @ phi / len(y)
    rank = np.argsort(-np.abs(beta), kind="stable")[:terms]
    # No term has to clear a usefulness threshold before summation.
    scores = y.mean() + np.cumsum(phi[:, rank] * beta[rank], axis=1)
    gains = ((scores > base) * (y - base)[:, None]).sum(axis=0)
    kept = rank[:int(np.argmax(gains)) + 1]
    return Proposal(tuple(map(int, masks[kept])), tuple(map(float, beta[kept])),
                    float(y.mean()), base)


def _test(g, h, y, base, span):
    diff = g.astype(float) - h.astype(float)
    n = int(np.count_nonzero(diff))
    total = float((y - base) @ diff)
    # For a frozen pair, conditional on the number of disagreements, their
    # observed contrasts are iid from the disagreement population.
    upper_p = exp(-2 * max(0.0, total) ** 2 / (n * span ** 2)) if n else 1.0
    return dict(disagreements=n, advantage=total / len(y), p_bound=upper_p)


def screen(context, bit, *, width=6, budget=63, terms=8, base=0.60, alpha=0.05, seed=0):
    """One fixed-look test. Freeze the proposal before evaluating the suffix.

    Require iid probes and a known constant default mean. Do not rescreen at
    this alpha after inspecting any suffix or choosing a preferred seed.
    """
    x, y = _data(context, bit, width)
    if not _positive_int(budget) or not _positive_int(terms) or len(y) < 2:
        raise ValueError("need a positive budget, term cap and two or more probes")
    if not (0 < base < 1 and 0 < alpha < 1):
        raise ValueError("base and alpha must lie in (0, 1)")
    split = len(y) // 2
    frozen = _discover(x[:split], y[:split], width, budget, terms, base, seed)
    x, y = x[split:], y[split:]
    g = frozen.ask(x)
    tests = {
        "default": _test(g, np.zeros_like(g), y, base, 1.0),
        "always": _test(g, np.ones_like(g), y, base, 1.0),
        "single": _test(g, frozen.ask(x, single=True), y, base, 2 * max(base, 1 - base)),
    }
    return frozen, tests, all(t["p_bound"] <= alpha for t in tests.values())


def demo(repetitions=64):
    """Toy diagnostic. Ground truth is confined to the simulator and audit."""
    report = {"runs_per_cell": repetitions,
              "legacy_cutoff_128": 0.1 + sqrt(log(126) / 256)}
    for n in (128, 512):
        for kind in ("fair", "constant_high", "single", "mux"):
            accepted = 0
            sizes = []
            for seed in range(repetitions):
                rng = np.random.default_rng([15100, n, seed])
                x = rng.integers(64, size=n)
                indices = rng.choice(6, 3, replace=False)
                signs = rng.choice([-1, 1], 3)
                a, b, c = (chars(x, 1 << indices) * signs).T
                f = {"fair": 0, "constant_high": 1, "single": a, "mux": np.where(a > 0, b, c)}[kind]
                y = rng.random(n) < 0.5 + 0.35 * f
                proposal, _, accept = screen(x, y)
                accepted += int(accept)
                sizes.append(len(proposal.masks))
            report[f"{kind}_{n}"] = dict(accepted=accepted, mean_terms=float(np.mean(sizes)))
    return report


if __name__ == "__main__":
    print(json.dumps(demo(), indent=2, sort_keys=True))
