"""A finite-window certificate for an adaptively selected, unpaid restart proposal."""

from __future__ import annotations

import json
from dataclasses import dataclass
from fractions import Fraction
from math import log

import numpy as np
from clipr_net.decision import CHARACTERS
from clipr_net.world import D, T, schedule

K, N, M, B, H = 4, 64, 128, 16, 64
W = B * (B + 1) // 2
SIGNS = np.vstack([np.ones(N), CHARACTERS]).astype(np.int64)
ALPHA = 0.05
RATE = 0.004
FEE = 0.01


@dataclass(frozen=True)
class Plan:
    first: int
    arm: int
    mask: int
    sign: int
    now: float
    lifetime: int


def generate(seed):
    """Offline generator. Return selected observations and separate validation truth."""
    rng = np.random.default_rng([213, seed])
    masks = rng.choice(np.arange(1, N), size=K, replace=False)
    orientations = rng.choice([-1, 1], size=K)
    true = np.zeros((B, K, N))
    # Signed sum is kept on the integer lattice in units of 1/2.
    empirical = np.zeros((B, K, N), dtype=np.int64)
    early = empirical.copy()
    pending = np.zeros((B, K), dtype=np.int64)
    for b in range(B):
        amp = 0.35 - RATE * b
        true[b, np.arange(K), masks] = amp * orientations
        x, u, slots = schedule(seed, M, b)
        assert np.unique(slots).size == K * M and slots.max() + D < T
        for a in range(K):
            idx = x[slots[a]]
            p = 0.5 + amp * orientations[a] * SIGNS[masks[a], idx]
            y = 2 * (u[slots[a]] < p).astype(int) - 1
            observed = (slots[a] + D < T - D) if b == B - 1 else np.ones(M, dtype=bool)
            signs = SIGNS[:, idx]
            empirical[b, a] = signs @ y
            early[b, a] = signs @ (observed * y)
            pending[b, a] = (~observed).sum()
    return empirical, early, pending, true, masks, orientations


def windows(sums, pending):
    """Fixed design. Simultaneous coverage over every contiguous window and coefficient."""
    if sums.shape != (B, K, N) or pending.shape != (B, K):
        raise ValueError("certificate has a fixed probe layout")
    if (
        not np.issubdtype(sums.dtype, np.signedinteger)
        or not np.issubdtype(pending.dtype, np.signedinteger)
        or np.any(pending < 0)
        or np.any(pending > M)
        or np.any(np.abs(sums) > (M - pending[:, :, None]))
    ):
        raise ValueError("invalid number of pending or realized observations")
    lo, hi = np.triu_indices(B)
    size = M * (hi - lo + 1)

    def prefix(a):
        p = np.concatenate((np.zeros_like(a[:1]), a.cumsum(axis=0)))
        return p[hi + 1] - p[lo]

    scores = prefix(sums) / (2 * size[:, None, None])
    radius = np.sqrt(log(2 * K * N * W / ALPHA) / (2 * size))[:, None] + prefix(
        pending
    ) / (2 * size[:, None])
    return lo, hi, scores, radius


def choose(sums, pending, rate, fee):
    """No simulator law or future observations enter the menu or the gate."""
    if not (np.isfinite(rate) and rate >= 0 and np.isfinite(fee) and fee >= 0):
        raise ValueError("a nonnegative shift bound and fee are required")
    lo, hi, scores, radius = windows(sums, pending)
    final = hi == B - 1
    starts = lo[final]
    s = scores[final]
    # A half-cube indicator has two coefficients of magnitude 1/2.
    age = (B - 1 - starts) / 2
    net = (
        0.5 * (s[:, :, 0:1] + np.abs(s[:, :, 1:]) - 0.10)
        - radius[final, :, None]
        - 0.5 * rate * age[:, None, None]
        - fee
    )
    i, a, j = np.unravel_index(net.argmax(), net.shape)
    sign = 1 if s[i, a, j + 1] >= 0 else -1
    now = float(net[i, a, j])
    lifetime = int(np.sum(now > 0.5 * rate * np.arange(1, H + 1)))
    return Plan(int(starts[i]), int(a), int(j + 1), sign, now, lifetime)


def validate(seed):
    sums, early, pending, true, masks, orientations = generate(seed)
    proposals = []
    for obs, missing in [(early, pending), (sums, np.zeros_like(pending))]:
        lo, hi, s, r = windows(obs, missing)
        # The source coefficients are affine in time by construction.
        target = 0.5 * (true[lo] + true[hi])
        worst = np.max(np.abs(s - target) - r[:, :, None])
        plan = choose(obs, missing, RATE, FEE)
        proposals.append((plan, worst))
    partial, complete = [z[0] for z in proposals]
    p = complete
    aligned = p.sign * int(orientations[p.arm]) if p.mask == masks[p.arm] else 0
    horizons = np.arange(1, H + 1)
    actual = 0.5 * (aligned * (0.35 - RATE * (B - 1 + horizons)) - 0.1) - FEE
    inverted = 0.5 * (-aligned * (0.35 - RATE * (B - 1 + horizons)) - 0.1) - FEE
    # The two continuations share the entire issued history.
    return [
        seed,
        int(pending.sum()),
        partial.lifetime,
        p.lifetime,
        p.first,
        int(aligned == 1),
        int(any(w > 1e-14 for _, w in proposals)),
        int((actual[: p.lifetime] <= 0).sum()),
        int((inverted[: p.lifetime] <= 0).sum()),
    ]


def exact_obstruction():
    # Unlogged half-cube, other half takes the same action. Both endpoints attainable.
    lo, hi = -Fraction(3, 10), Fraction(1, 5)
    fee = Fraction(1, 100)
    a, b = fee - lo, hi - fee
    q = b / (a + b)
    assert q * a == (1 - q) * b
    return dict(
        minimum=str(lo),
        maximum=str(hi),
        randomized_rate=str(q),
        randomized_regret=str(q * a),
        deterministic_regret=str(min(a, b)),
    )


def run():
    rows = [validate(s) for s in range(8201, 8265)]
    a = np.asarray(rows)
    return dict(
        seeds=[8201, 8264],
        alpha=ALPHA,
        rate=RATE,
        fee=FEE,
        windows=W,
        hidden_bits=int(a[:, 1].sum()),
        partial_mean=float(a[:, 2].mean()),
        complete_mean=float(a[:, 3].mean()),
        minimum=int(a[:, 3].min()),
        maximum=int(a[:, 3].max()),
        positive=int((a[:, 3] > 0).sum()),
        certified_future_blocks=int(a[:, 3].sum()),
        aligned=int(a[:, 5].sum()),
        family_failures=int(a[:, 6].sum()),
        invalid_smooth=int(a[:, 7].sum()),
        invalid_shock=int(a[:, 8].sum()),
        unsupported=exact_obstruction(),
        rows=rows,
    )


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, indent=2))
