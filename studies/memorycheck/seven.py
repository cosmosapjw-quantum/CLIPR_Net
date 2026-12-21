"""Finite exact replay of a two-tick binary register and a seven-address read.

All optimizations operate on integer counts. The experiment has four possible
frame translations. Each query returns one correctness bit, revealed only
between batches. There are three queries per purchase, no refund.
"""

import json
from fractions import Fraction
from functools import lru_cache
from itertools import combinations

import numpy as np

STATES = 4
SCENES = 128
PRICE_DEN = 32
SCALE = 2 * SCENES
FRAMES = np.arange(STATES, dtype=np.int64)
SCENE = np.arange(SCENES, dtype=np.int64)
MASKS = np.arange(16, dtype=np.int64)
RULES = np.arange(256, dtype=np.int64)
LEAF = 2 * (SCENE & 1) + ((SCENE >> (1 + (SCENE & 1))) & 1)
TARGET = 2 * ((SCENE[:, None] >> (3 + (LEAF[:, None] ^ FRAMES))) & 1) - 1


def symbol_counts(refresh):
    """Each row counts mass for symbol 1 across four terminal frames.

    A command is a translation, visible at its tick. At tick 1 the command
    identifies the new frame. At tick 2, the erasure rule sees a symbol and
    a command. A refreshed input also sees the true terminal frame. For any
    fixed terminal decoder, one optimal refreshed rule depends only on this
    last frame, because the query scene is independent of all memory traces.
    """
    if not 0 <= refresh <= 1:
        raise ValueError("refresh probability must lie in [0,1]")
    p, q = refresh.numerator, refresh.denominator
    first = (MASKS[:, None] >> FRAMES) & 1
    erase = np.zeros((16, 256, STATES), dtype=np.int64)
    for g in FRAMES:
        for a in FRAMES:
            index = 4 * first[:, g] + a
            erase[:, :, g ^ a] += (RULES >> index[:, None]) & 1
    # The same final frame has four equiprobable incoming displacements.
    counts = (q - p) * erase[:, :, None, :] + 4 * p * first[None, None, :, :]
    return counts.reshape(-1, STATES), 4 * q


def read_values(weights):
    """Best three-query prediction for each unnormalized posterior row.

    Return 256 times unnormalized excess over 1/2 for R in {1,2,3}.
    A fixed +1 query maps correctness exactly to the revealed scene bit.
    Splits enumerate *all* choices of batch size and unseen addresses before
    reading the replies for that batch. The probabilities cancel in summing
    signed leaf masses, so no Bayes normalization uses floating point.
    """

    @lru_cache(None)
    def solve(mask, bits, batches):
        left = 3 - mask.bit_count()
        if left == 0:
            # Predict the terminal sign of the posterior mean on this record.
            signs = TARGET[(SCENE & mask) == bits].sum(axis=0)
            return np.abs(weights @ signs)
        free = [i for i in range(7) if not mask & (1 << i)]
        start = left if batches == 1 else 1
        best = np.zeros(len(weights), dtype=np.int64)
        for width in range(start, left + 1):
            for indices in combinations(free, width):
                add = sum(1 << i for i in indices)
                subtotal = np.zeros_like(best)
                answer = add
                while True:
                    subtotal += solve(mask | add, bits | answer, batches - 1)
                    if answer == 0:
                        break
                    answer = (answer - 1) & add
                np.maximum(best, subtotal, out=best)
        return best

    vals = np.array([solve(0, 0, r) for r in (1, 2, 3)])
    solve.cache_clear()
    return vals


def posterior_formula(weights):
    """Independent closed expressions in the same units as read_values."""
    a = weights.reshape(-1, 2, 2)
    s = weights.max(axis=1)
    m = a.sum(axis=2).max(axis=1)
    ell = np.abs(a[:, :, 0] - a[:, :, 1]).max(axis=1)
    z = weights.sum(axis=1)
    return np.array(
        [
            np.maximum.reduce([48 * z, 64 * m, 32 * (z + ell)]),
            np.maximum(48 * z, 64 * s + 32 * m),
            np.maximum(48 * z, 128 * s),
        ]
    )


def register_formula(refresh, batches, price):
    """Binary memory after two ticks, evaluated in exact fractions."""
    a = Fraction(batches + 1, 8)
    d = Fraction(1, 4) - price
    if price >= a:
        return Fraction(0)
    if batches == 1:
        return d
    c = max(Fraction(0), Fraction(3, 16) - price)
    threshold = price + c
    near = a - threshold
    middle = max(near / 4, Fraction(1, 2) - 2 * threshold)
    last = (refresh * near + (1 - refresh) * middle) / 4
    return max(d, c + last)


def proof_grid():
    # One integer unit at the common denominator. Prices and refresh laws
    # below fit comfortably in signed int64. Zero-mass symbols contribute 0.
    tests = 0
    profiles = 0
    witness = {}
    for r in range(5):
        refresh = Fraction(r, 4)
        rows, per_frame = symbol_counts(refresh)
        assert rows.shape == (65536, 4)
        assert np.all((0 <= rows) & (rows <= per_frame))
        # Deduplicate rows for speed, retain the inverse map for witnesses.
        w, back = np.unique(
            np.vstack([rows, per_frame - rows]), axis=0, return_inverse=True
        )
        a, b = back.reshape(2, -1)
        vals = read_values(w)
        np.testing.assert_array_equal(vals, posterior_formula(w))
        profiles += len(w)
        mass = w.sum(axis=1)
        denom = SCALE * per_frame * STATES
        for batches in (1, 2, 3):
            for tick in range(17):
                price = Fraction(tick, PRICE_DEN)
                net = np.maximum(
                    0, vals[batches - 1] - tick * (SCALE // PRICE_DEN) * mass
                )
                gain = net[a] + net[b]
                answer = Fraction(int(gain.max()), denom)
                if answer != register_formula(refresh, batches, price):
                    raise ArithmeticError((refresh, batches, price, answer))
                tests += 1
                if (
                    refresh == Fraction(3, 4)
                    and batches == 3
                    and price == Fraction(3, 16)
                ):
                    # Bit i of each table stores the symbol for input i.
                    # 0b0011 marks row 0. Index is 4*q + a:
                    # q=0 is old row 1, so accept translations 2,3. q=1
                    # is old row 0, so accept translations 0,1.
                    row_update = 0b00111100
                    plans = {
                        "row": (3, row_update, 3),
                        "exact_with_reset": (1, 0b00010000, 1),
                        "late_refinement": (3, row_update, 1),
                    }
                    for name, table in plans.items():
                        i = np.ravel_multi_index(table, (16, 256, 16))
                        witness[name] = str(Fraction(int(gain[i]), denom))
                        if name == "late_refinement":
                            assert int(gain[i]) == int(gain.max())
                            assert tuple(rows[i]) == (16, 4, 0, 0)
                            assert net[b[i]] == 0
    return {
        "price_contracts": tests,
        "posterior_rows_across_refresh_settings": profiles,
        "tables_per_refresh_setting": 65536,
        "two_tick_gain": witness,
    }


def high_price_expiry():
    """M=3 has two exact labels plus rejection. Equalized retention charge."""
    # K = 3/8 upon use, R = 3, with no refresh and fresh uniform commands.
    # Include a separate per-trial fee of 1/64 for reserving memory.
    out = []
    count = np.array([1, 0, 0, 0], dtype=np.int64)
    for age in range(7):
        exact = Fraction(int(count.sum()), 4**age)
        earned = exact * Fraction(1, 8)
        net = earned - Fraction(1, 64)
        out.append({"age": age, "survival": str(exact), "after_reservation": str(net)})
        # A command to a non-marked frame permanently removes this path.
        count = sum(count[FRAMES ^ a] for a in FRAMES)
        count[2:] = 0
    return out


if __name__ == "__main__":
    print(
        json.dumps({"grid": proof_grid(), "high_price": high_price_expiry()}, indent=2)
    )
