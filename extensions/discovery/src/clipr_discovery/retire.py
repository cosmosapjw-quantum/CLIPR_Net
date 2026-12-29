"""A delayed, one-answer switch for independent binary streams."""
from math import log
from operator import index

import numpy as np


class Gate:
    """Decide before inspecting current inputs and commit once per tick.

    Every row is one independent stream. choose releases the correctness
    bit for step t-2. Evaluate the reader only on returned True rows and emit
    its sign there. Else emit the cheap sign. Call commit on these emitted
    and cheap vectors. The active vector excludes occasional rechecks.
    The binary outcome must be independent of the choice of predictor.
    """
    def __init__(self, n, seed=0, mode="adaptive", probe=.25):
        n = index(n)
        if n < 1 or not 0 <= probe <= 1:
            raise ValueError("Require positive size and a probability")
        if mode not in ("adaptive", "recent", "always", "never", "blind"):
            raise ValueError("Unknown mode")
        self.mode, self.probe = mode, probe
        self._rng = np.random.default_rng(seed)
        self.active = np.full(n, mode != "never")
        self._pending = np.zeros((2, n), dtype=bool)
        self._score = np.zeros(n)
        self._count = np.zeros(n, dtype=np.int8)
        self._window = np.zeros((8, n), dtype=bool)
        self._use = None
        self._t = 0

    def _step(self, valid, correct):
        if self.mode == "recent":
            self._window[:-1, valid] = self._window[1:, valid]
            self._window[-1, valid] = correct[valid]
            self._count[valid] = np.minimum(8, self._count[valid]+1)
            wins = self._window.sum(axis=0)
            switch = (self._count == 8) & np.where(self.active, wins <= 3, wins >= 5)
            self._count[switch] = 0  # replace all eight before using again
        else:
            score = np.where(correct, log(.7/.4), log(.3/.6))
            increment = np.where(self.active, -score, score)
            self._score = np.maximum(0., self._score + valid*increment)
            switch = self._score >= np.where(self.active, log(256/.05), log(16))
            self._score[switch] = 0.
        self.active ^= switch
        self._pending[:, switch] = False

    def choose(self, feedback):
        """Return paid mask. Pass None at t=0,1 then a bool vector at t−2."""
        if self._use is not None:
            raise RuntimeError("A decision is still open")
        if self._t < 2:
            if feedback is not None:
                raise ValueError("Feedback cannot precede its release tick")
        else:
            c = np.asarray(feedback)
            if c.shape != self.active.shape or c.dtype != np.bool_:
                raise ValueError("One boolean per stream due")
            if self.mode in ("adaptive", "recent"):
                self._step(self._pending[self._t % 2], c)
        use = self.active.copy()
        if self.mode in ("adaptive", "recent"):
            use |= self._rng.random(len(use)) < self.probe
        self._use = use.copy()
        return use

    def commit(self, pred, r):
        """Commit the executed and fallback signs. No target enters here."""
        if self._use is None:
            raise RuntimeError("Expected choose first")
        pred, r = np.asarray(pred), np.asarray(r)
        for x in (pred, r):
            if (x.shape != self.active.shape or x.dtype.kind not in 'if'
                    or not ((x == 1) | (x == -1)).all()):
                raise ValueError("Expected one signed ±1 per stream")
        if np.any((~self._use) & (pred != r)):
            raise ValueError("Skipped rows must emit the cheap answer")
        self._pending[self._t % 2] = self._use & (pred != r)
        self._t += 1
        self._use = None
