"""Predictable policy contrasts with stratified delayed probes."""

import math
import numbers
import numpy as np
import torch
from torch.nn import functional as F
from time import perf_counter as clock

from .model import CliprBoard
from .decision import action, advantage, proposal, recover
from .world import B, X, n, block, world

ETA = 0.25
STYLES = ("mlp", "cnn", "full")
MODES = ("direct", "cv", "adjust")


def boundary(mass, m=n, lam=16.0, alpha=0.05):
    """Two-sided time-uniform radius on a sum, one fixed lambda per trial."""
    if not (
        math.isfinite(mass)
        and mass >= 0
        and isinstance(m, int)
        and m >= 1
        and 0 < lam < 3 * m
        and 0 < alpha < 1
    ):
        raise ValueError("Invalid cumulative mass or test parameters")
    return (
        0.0
        if mass == 0
        else math.log(2 / alpha) / lam + lam * mass / (8 * m * (1 - lam / (3 * m)))
    )


def fit(x, y, grid, style, key, steps, deadline):
    torch.manual_seed(key)
    net = CliprBoard(1, 2, 3, 4, style)
    opt = torch.optim.Adam(net.parameters(), lr=0.012, foreach=True)
    idx = torch.from_numpy(x.copy())
    label = torch.from_numpy(y.astype("float32"))
    start = clock()
    k = 0
    while (
        k < steps if steps else (k == 0 or clock() + (clock() - start) / k < deadline)
    ):
        logits, d = net(grid, details=True)
        loss = F.binary_cross_entropy_with_logits(logits.T.gather(1, idx), label)
        if "prediction" in d:
            loss = loss + 0.25 * F.binary_cross_entropy_with_logits(
                d["base"].T.gather(1, idx), label
            )
            loss = loss + 0.10 * F.mse_loss(
                d["prediction"], grid.flatten(2).transpose(1, 2)
            )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        k += 1
    with torch.no_grad():
        logits, d = net(grid, details=True)
        scores = logits.sigmoid().T.numpy()
        base = action(d["base"].sigmoid().T.numpy())
    return scores, base, k


def pair(x, y, grid, style, key, steps, deadline):
    scores, base, k = fit(x, y, grid, style, key, steps, deadline)
    _, mask = proposal(x, y)
    return action(scores), action(recover(scores, mask)), base, k


def run_trial(seed, kind, style, mode, budget=1.5, steps=0):
    """One complete stream. The teacher probabilities are private to block()."""
    if (
        type(seed) is not int
        or seed < 0
        or style not in STYLES
        or mode not in MODES
        or kind not in ("mixed", "mux", "reverse")
        or type(steps) is not int
        or steps < 0
        or not isinstance(budget, numbers.Real)
        or isinstance(budget, bool)
        or not math.isfinite(budget)
        or budget <= 0
    ):
        raise ValueError("unsupported trial design")
    t0 = clock()
    grid = torch.from_numpy(X.reshape(64, 1, 2, 3))
    p, cuts = world(seed, kind)
    d = r = base = np.zeros(64, dtype=int)
    raw = corr = 0.0
    rows = []
    for b in range(B):
        # Commit to both tables, the forecast and adoption before current probes.
        forecast = raw + (corr if mode == "adjust" else 0.0)
        take = bool(b and mode != "direct" and forecast > 0)
        table = r if take else d
        x, y, hits = block(seed, b, table, p, cuts)
        gain, mass = advantage(d, r, x, y)
        if take and mode == "adjust":
            corr += ETA * (gain - forecast)
        rows.append(
            dict(
                b=b,
                take=take,
                raw=raw,
                f=forecast,
                g=gain,
                m=mass,
                hits=hits,
                tables=np.stack([d, r, base]).astype("uint8").tobytes().hex(),
                updates=[],
            )
        )
        if b == B - 1:
            break
        start = clock()
        end = t0 + budget * (b + 1) / (B - 1)
        key = seed * 1000 + 10 * b
        if mode != "direct":
            raw = 0.0
            for j in (0, 1):
                train = slice(j, None, 2)
                test = slice(1 - j, None, 2)
                dd, rr, _, k = pair(
                    x[:, train],
                    y[:, train],
                    grid,
                    style,
                    key + j,
                    steps,
                    start + (end - start) * (j + 1) / 3,
                )
                raw += 0.5 * advantage(dd, rr, x[:, test], y[:, test])[0]
                rows[-1]["updates"].append(k)
            d, r, base, k = pair(x, y, grid, style, key + 2, steps, end)
        else:
            s, base, k = fit(x, y, grid, style, key + 2, steps, end)
            d = r = action(s)
        rows[-1]["updates"].append(k)
    elapsed = clock() - t0
    return dict(
        seed=seed,
        kind=kind,
        style=style,
        mode=mode,
        steps=steps,
        budget=budget if not steps else None,
        elapsed=elapsed,
        rows=rows,
    )
