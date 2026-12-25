"""Finite-cube operations. No latent state or deployment outcomes enter here."""

from math import isfinite, log, sqrt

import numpy as np

N = 64
ARMS = 4
BASE = 0.60
CUBE = np.arange(N)
BITS = (CUBE[:, None] >> np.arange(6)) & 1
CHARACTERS = 1.0 - 2.0 * ((BITS[1:] @ BITS.T) & 1)
ROWS = np.arange(ARMS)[:, None]


def action(values):
    """Return arm numbers. Unchecked; NaN values are not handled.

    Ties against ``BASE`` (0.60) are evaluated in ``float64`` because ``np.vstack``
    promotes lower-precision inputs (e.g. ``np.float32(0.6)`` becomes
    ``0.6000000238418579 > 0.6`` and beats the default, while ``np.float64(0.6)``
    ties and picks arm 0).
    """
    return np.vstack((np.full(N, BASE), values)).argmax(axis=0)


def proposal(contexts, bits):
    """Fit a one-character signed sketch for each arm from fitting probes only."""
    n = contexts.shape[1]
    histogram = np.bincount(
        (contexts + N * ROWS).ravel(), weights=(bits - 0.5).ravel(), minlength=ARMS * N
    )
    coefficients = histogram.reshape(ARMS, N) @ CHARACTERS.T / n
    k = np.abs(coefficients).argmax(axis=1)
    beta = coefficients[np.arange(ARMS), k]
    return 0.5 + beta[:, None] * CHARACTERS[k], k + 1


def recover(network, masks):
    """Conditional mean of the network given the selected bits. Never called asleep.

    Unchecked: expects ``network`` of shape ``(arms, 64)`` and one mask in
    ``0..63`` per arm.
    """
    grouping = CUBE[None, :] & masks[:, None]
    restored = np.empty_like(network, dtype=float)
    for arm, group in enumerate(grouping):
        mass = np.bincount(group)
        total = np.bincount(group, weights=network[arm])
        restored[arm] = total[group] / mass[group]
    return restored


def estimate(direct, candidate, contexts, bits):
    """Checked public interface for four stratified arms and uniform 6-bit inputs."""
    direct, candidate, contexts, bits = map(
        np.asarray, (direct, candidate, contexts, bits)
    )
    if any(
        z.shape != (N,) or z.dtype.kind not in "iu" or np.any((z < 0) | (z > ARMS))
        for z in (direct, candidate)
    ):
        raise ValueError("policies must map the 64 contexts to 0..4")
    if (
        contexts.shape != bits.shape
        or contexts.ndim != 2
        or contexts.shape[0] != ARMS
        or contexts.shape[1] == 0
        or contexts.dtype.kind not in "iu"
        or np.any((contexts < 0) | (contexts >= N))
        or not np.isin(bits, (0, 1)).all()
    ):
        raise ValueError("need K x m context indices and binary rewards with m > 0")
    return advantage(direct, candidate, contexts, bits)


def advantage(direct, candidate, contexts, bits):
    """Stratified control variate and disagreement mass. Inputs already validated."""
    arms = ROWS + 1
    weight = (candidate == arms).astype(np.int8) - (direct == arms)
    signed = weight[ROWS, contexts]
    gain = (signed * (bits - 0.5)).sum() / contexts.shape[1]
    gain += (0.5 - BASE) * weight.sum() / N
    return float(gain), float(np.abs(weight).sum() / N)


def radius(mass, n, alpha=0.05):
    """Pointwise one-sided Bernstein deviation in reward units, natural logs."""
    if not 0 < alpha < 1 or not 0 <= mass <= 2 or not isfinite(n) or n < 1:
        raise ValueError("bad mass, sample count or tail probability")
    if mass == 0:
        return 0.0
    t = log(1 / alpha)
    b = t / (3 * n)
    return b + sqrt(b * b + t * mass / (2 * n))
