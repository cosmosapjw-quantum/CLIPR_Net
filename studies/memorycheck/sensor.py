"""Exact certificate for a priced pre-call metadata sensor.

W is a noisy record of whether the final update was refreshed. It is not a
feedback label. The decoder chooses whether to pay for W after its one-bit
register is fixed, and then decides whether to purchase the address queries.
"""

import json
from fractions import Fraction as F
from functools import lru_cache
from math import lcm

import numpy as np

from seven import SCALE, read_values, symbol_counts


@lru_cache(None)
def gross(p):
    """Scaled gross continuation over default, conditional on refresh law p.

    For each table and symbol, mass includes that symbol's probability.
    Use the entire adaptive query tree, without assuming a posterior formula.
    """
    ones, per = symbol_counts(p)
    joint = np.stack((ones, per - ones), axis=1)
    w, inv = np.unique(joint.reshape(-1, 4), axis=0, return_inverse=True)
    mass = w.sum(1)
    g = np.maximum(0, read_values(w)[2] - 48 * mass)
    idx = inv.reshape(-1, 2)
    return g[idx], SCALE * mass[idx], SCALE * per * 4


def value(error, fee):
    if not 0 <= error <= F(1, 2) or fee < 0:
        raise ValueError("Invalid noise or cost")
    base, mass, den = gross(F(1, 2))
    x, _, dx = gross(error)
    y, _, dy = gross(1 - error)
    scale = lcm(den * fee.denominator, 2 * dx, 2 * dy)
    # Joint mass of each output includes its prior 1/2.
    skip = base * (scale // den)
    pay = x * (scale // (2 * dx)) + y * (scale // (2 * dy))
    pay -= mass * (scale // (den * fee.denominator)) * fee.numerator
    utility = np.maximum(skip, pay).sum(1)
    # This row-first map chooses to inspect only symbol zero.
    idx = np.ravel_multi_index((3, 0b00111100, 1), (16, 256, 16))
    witness = int(skip[idx, 0] + max(skip[idx, 1], pay[idx, 1]))
    return F(int(utility.max()), scale), F(witness, scale)


def certificate():
    # Boundaries of the affine faces for (binary error, acquisition price).
    vertices = [(F(0), F(0)), (F(1, 3), F(0)), (F(1, 2), F(0)), (F(0), F(1, 80))]
    summary = []
    for e, c in vertices + [(F(1, 4), F(1, 400)), (F(1, 4), F(1, 256))]:
        best, witness = value(e, c)
        formula = F(1, 16) + max(0, (1 - 3 * e) / 128 - 5 * c / 8)
        if witness != best or best != formula:
            raise ArithmeticError((e, c, best, witness, formula))
        summary.append(
            {
                "error": str(e),
                "sensor_fee": str(c),
                "gain": str(best),
                "vertex": (e, c) in vertices,
            }
        )
    return summary


if __name__ == "__main__":
    print(json.dumps(certificate(), indent=2))
