"""The six-bit stream through the contract-checked driver, with the release default.

:func:`run` plays one stream: one committed action table per block, stratified
probes, delayed single-bit feedback, every read through
:func:`clipr_net.contract.run_stream`. The table of the next block comes from
one fit of the direct network on the released probes of the block just read.

The default is the direct table of the multilayer perceptron, as the
registered release rule decided. Any other policy or network style is a
research feature and needs ``research=True``. So does a policy of the caller,
passed as ``chooser``: any object with ``table(scores, x, y, t)`` that returns
the table of block ``t`` and a dictionary of diagnostics.

If a research policy raises or returns something that is not an action table,
the block gets the direct table instead. If the fit itself fails, the block
gets the default action everywhere. Both are recorded in ``fallbacks``; with
``strict=True`` the error is raised instead.
"""

from __future__ import annotations

from numbers import Integral

import numpy as np

from .contract import ContractError, run_stream
from .decision import ARMS, N, action
from .policies import DEFAULT, DEFAULT_STYLE, SINGLE_FIT, Policy
from .world import B, T, X

__all__ = ["STYLES", "learner", "run"]

STYLES = ("mlp", "cnn", "full")
KINDS = ("mixed", "mux", "reverse")
CHARGE = 0.25  # points subtracted for the probes, as in the archived score
# Largest seed whose fit keys seed * 1000 + 10 * b + 2 (b < B) all fit torch.manual_seed: 18446744073709551.
MAX_SEED = (2**64 - 1 - 10 * B - 2) // 1000


def _check(policy, style, research, custom=False):
    if policy not in SINGLE_FIT and not custom:
        raise ContractError(f"unknown policy {policy!r}; choose from {SINGLE_FIT}")
    if style not in STYLES:
        raise ContractError(f"unknown style {style!r}; choose from {STYLES}")
    if (custom or policy != DEFAULT or style != DEFAULT_STYLE) and not research:
        raise ContractError(
            f"policy {policy!r} with style {style!r} is a research feature: the registered comparison did not show it "
            f"ahead of {DEFAULT!r} with {DEFAULT_STYLE!r}. Pass research=True to run it."
        )


def learner(policy=DEFAULT, style=DEFAULT_STYLE, *, seed=0, steps=12, research=False, strict=False, chooser=None):
    """A learner for :class:`clipr_net.sixbit.BlockTableController`.

    Returns ``(learn, fallbacks)``. ``learn(x, y)`` maps the released probes of
    the finished block to the table of the next one. ``fallbacks`` is the list
    that collects every block where the safe path was taken. ``seed`` is an
    integer in ``0 .. MAX_SEED`` (18446744073709551), so that every fit key fits
    the generator seed.
    """
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed <= MAX_SEED:
        raise ContractError(f"seed must be a nonnegative integer at most {MAX_SEED}")
    seed = int(seed)  # exact key arithmetic, also for NumPy integers
    import torch

    from . import locked

    _check(policy, style, research, chooser is not None)
    if isinstance(steps, bool) or not (isinstance(steps, int) and steps >= 1):
        raise ContractError("steps must be a positive integer")
    plain = chooser is None and policy == DEFAULT
    chooser = Policy(policy, seed) if chooser is None else chooser
    grid = torch.from_numpy(X.reshape(N, 1, 2, 3))
    fallbacks, finished = [], [0]

    def learn(x, y):
        b = finished[0]
        finished[0] += 1
        try:
            scores, _, _ = locked.fit(x, y, grid, style, seed * 1000 + 10 * b + 2, steps, 0)
            if not np.isfinite(scores).all():
                raise ArithmeticError("the fit produced a non-finite score")
            direct = action(scores)
        except Exception as error:  # nothing to rank with: the default action is the only safe table
            if strict:
                raise
            fallbacks.append(dict(block=b + 1, stage="fit", table="default action", error=repr(error)[:200]))
            return np.zeros(N, dtype=np.int64)
        if plain:
            return direct
        try:
            table = np.asarray(chooser.table(scores, x, y, b + 1)[0])
            if table.shape != (N,) or table.dtype.kind not in "iu" or table.min() < 0 or table.max() > ARMS:
                raise ContractError("the policy did not return an action table")
        except Exception as error:  # an optional feature failed: go back to the direct table and say so
            if strict:
                raise
            fallbacks.append(dict(block=b + 1, stage="policy", table="direct", error=repr(error)[:200]))
            return direct
        return table.astype(np.int64)

    return learn, fallbacks


def run(seed, kind="mixed", *, policy=DEFAULT, style=DEFAULT_STYLE, steps=12, blocks=B, research=False, strict=False,
        chooser=None):
    """Play one six-bit stream and return its record.

    ``score`` is ``100 * hits / reads - 0.25``, the realized net score of the
    archived studies. ``decisions`` is the hash of every committed action,
    propensity and population, so two runs can be compared without their logs.
    ``seed`` is an integer in ``0 .. MAX_SEED`` (18446744073709551).
    """
    from . import sixbit

    if not isinstance(kind, str) or kind not in KINDS:
        raise ContractError(f"unknown stream kind {kind!r}, choose from {KINDS}")
    if isinstance(blocks, bool) or not (isinstance(blocks, int) and 1 <= blocks <= B):
        raise ContractError(f"blocks must be between 1 and {B}")
    if chooser is not None:
        policy = "custom"
    learn, fallbacks = learner(policy, style, seed=seed, steps=steps, research=research, strict=strict, chooser=chooser)
    env, slots = sixbit.environment(seed, kind, blocks)
    controller = sixbit.BlockTableController(learn, slots)
    log = run_stream(env, controller, blocks * T)
    per_block = [int(v) for v in log.bit.reshape(blocks, T).sum(1)]
    return dict(
        seed=seed, kind=kind, policy=policy, style=style, steps=steps, blocks=blocks,
        research=chooser is not None or policy != DEFAULT or style != DEFAULT_STYLE,
        hits=log.hits(), score=100 * log.hits() / (blocks * T) - CHARGE, block_hits=per_block,
        tables=[t.astype(np.uint8).tobytes().hex() for t in controller.tables],
        fallbacks=fallbacks, decisions=log.decision_hash(),
    )
