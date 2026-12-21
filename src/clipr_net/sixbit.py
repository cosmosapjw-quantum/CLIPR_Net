"""The archived six-bit simulator expressed on the general tick contract.

``world.block`` evaluates one block in vector form. This module lays the same
exogenous tapes out tick by tick so that the information boundary of
:mod:`clipr_net.contract` applies to them, and provides the block protocol
(one committed table per block, stratified probes) as a tick controller.
"""

from __future__ import annotations

import hashlib

import numpy as np

from .contract import Choice, ContractError, StreamContract, TapeEnvironment
from .decision import ARMS, BASE, N
from .world import B, D, T, X, n, schedule, world

CONTRACT = StreamContract(
    actions=ARMS + 1,
    delay=D,
    input_shape=(6,),
    input_dtype="float32",
    input_low=-1.0,
    input_high=1.0,
    default_action=0,
    default_mean=BASE,
)
_WEIGHTS = 1 << np.arange(6)


def decode(context):
    """Context vector in {-1, +1}^6 to its index in 0..63."""
    return int(((np.asarray(context) > 0) * _WEIGHTS).sum())


def tapes(seed, kind, blocks=B):
    """Exogenous tapes of the archived simulator for ``blocks`` blocks.

    Returns contexts (ticks x 6), uniforms, probability (ticks x 5) and the probe
    slots per block (blocks x 4 x 128, positions inside the block).
    """
    if not isinstance(kind, str) or kind not in ("mixed", "mux", "reverse", "fixed", "null", "indep"):
        raise ContractError(f"unknown simulator kind {kind!r}")
    p, cuts = world(seed, kind)
    xs, us, slots = [], [], []
    for b in range(blocks):
        x, u, s = schedule(seed, n, b)
        xs.append(x)
        us.append(u)
        slots.append(s)
    x = np.concatenate(xs)
    phase = np.searchsorted(cuts, np.arange(blocks * T), side="right")
    probability = p[phase, :, x]
    return X[x], np.concatenate(us), probability, np.stack(slots)


def environment(seed, kind, blocks=B):
    contexts, uniform, probability, slots = tapes(seed, kind, blocks)
    return TapeEnvironment(CONTRACT, contexts, uniform, probability), slots


class BlockTableController:
    """One committed action table per block and stratified randomized probes.

    ``learner(x, y)`` maps the released probes of the finished block (arms x n
    context indices and bits, in slot order) to the next table. The probe slots
    are an exogenous design fixed before the stream. A probe slot forces its
    arm; its propensity is the design probability n / (T - D) of that position
    probing that arm.
    """

    def __init__(self, learner, slots, block_ticks=T):
        slots = np.asarray(slots)
        self._learner = learner
        self._ticks = block_ticks
        self._per_arm = slots.shape[2]
        self._arm_at = np.zeros((slots.shape[0], block_ticks), dtype=np.int64)
        self._rank = np.zeros((slots.shape[0], block_ticks), dtype=np.int64)
        for b, block in enumerate(slots):
            for a, row in enumerate(block):
                self._arm_at[b, row] = a + 1
                self._rank[b, row] = np.arange(len(row))
        self._propensity = self._per_arm / (block_ticks - CONTRACT.delay)
        self.table = np.zeros(N, dtype=np.int64)
        self.tables = [self.table.copy()]
        self._x = np.zeros(slots.shape[1:], dtype=np.int64)
        self._y = np.zeros(slots.shape[1:], dtype=np.int64)
        self._seen = 0

    def act(self, tick, context, legal):
        b, pos = divmod(tick, self._ticks)
        if pos == 0 and b > 0:
            if self._seen != self._x.size:
                raise RuntimeError("a probe of the finished block is still pending")
            self.table = np.asarray(self._learner(self._x.copy(), self._y.copy()))
            self.tables.append(self.table.copy())
            self._seen = 0
        code = decode(context)
        arm = int(self._arm_at[b, pos])
        if arm:
            key = f"{arm - 1}:{int(self._rank[b, pos])}:{code}"
            return Choice(arm, self._propensity, "probe", key)
        return Choice(int(self.table[code]))

    def observe(self, feedback):
        if feedback.population != "probe":
            return
        arm, rank, code = (int(v) for v in feedback.key.split(":"))
        self._x[arm, rank] = code
        self._y[arm, rank] = feedback.bit
        self._seen += 1

    def digest(self):
        h = hashlib.sha256()
        h.update(self.table.astype(np.int64).tobytes())
        h.update(self._x.tobytes())
        h.update(self._y.tobytes())
        h.update(str(self._seen).encode())
        return h.hexdigest()
