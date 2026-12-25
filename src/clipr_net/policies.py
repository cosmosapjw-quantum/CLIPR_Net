"""Block policies on the six-bit stream, and the default that the release rule chose.

Every policy maps the direct network's scores and the released probes of the
finished block to the action table of the next block. The seven policies of
the archived study are executed by the archived code. Four are new.

``DEFAULT`` is the direct table. The registered comparison
(``studies/production/PROTOCOL.md``, seeds 9001 to 9128) did not show the
gate ahead of the strongest simple control on the primary task, and showed it
behind the direct table on the second task. Every other policy is a research
feature: it is available, it is never chosen for the caller, and
:func:`clipr_net.stream.run` asks for ``research=True`` before it runs one.

forever   keep every paid answer for the rest of the stream
random    pay for as many contexts as the gate asked for, drawn at random
          among the contexts that have a candidate arm
licensed  estimated lifetime, but an answer crosses a refit only under a
          licence earned from audits of such hits (clipr_net.cache)
guard     the archived reuse policy, withdrawn to the direct table once the
          delayed probe contrast shows a loss against it

No policy reads a probability, a change time or an unselected outcome.
"""

from __future__ import annotations

import numpy as np

from .cache import TransferReuse
from .contract import ContractError
from .decision import BASE, action, advantage, proposal, recover
from .gate import MismatchMonitor
from .locked import boundary
from .reuse import Bank, conditional

__all__ = ["ALPHA", "ARCHIVED", "AUDIT_RATE", "DEFAULT", "DEFAULT_STYLE", "NEW", "RESEARCH", "SINGLE_FIT", "TOLERANCE",
           "Policy", "requests"]

ARCHIVED = ("direct", "always", "proxy", "fresh", "ttl", "reuse")
NEW = ("forever", "random", "licensed", "guard")
SINGLE_FIT = ARCHIVED + NEW
TOLERANCE, AUDIT_RATE, ALPHA = 0.10, 0.25, 0.05  # licence parameters, fixed in PROTOCOL.md
DEFAULT, DEFAULT_STYLE = "direct", "mlp"  # outcome of the registered release rule
RESEARCH = tuple(name for name in SINGLE_FIT if name != DEFAULT)


def requests(candidate, ask, now):
    """Distinct requested keys in the archived order: arm, signed mask, masked value, rows."""
    for arm in range(4):
        loc = np.flatnonzero(ask & (candidate == arm + 1))
        if not loc.size:
            continue
        mask = abs(int(now[arm]))
        keys = loc & mask
        for value in np.unique(keys):
            yield arm, int(now[arm]), int(value), loc[keys == value]


class Policy:
    """One instance per stream. ``table(scores, x, y, t)`` commits the table of block ``t``."""

    def __init__(self, name, seed=0):
        if name not in SINGLE_FIT:
            raise ValueError(name)
        self.name, self.bank = name, Bank()
        self.rng = np.random.default_rng([seed, 733])  # design randomness, never data
        self.memory = {}
        self.store = None
        if name == "licensed":
            self.store = TransferReuse(MismatchMonitor(TOLERANCE, ALPHA), consent=True,
                                       audit_rate=AUDIT_RATE, seed=seed)
        self.total = self.mass = 0.0
        self.withdrawn = False
        self.previous = None  # (direct table, deployed table) of the block just read
        self.guard_scope = "initial"
        self._scopes = {self.guard_scope}

    def reset_guard(self, *, scope):
        """Explicitly start a fresh guard epoch after withdrawal.

        The caller declares a new evidence scope and supplies fresh blocks
        only. No previous table, lease, or score crosses the boundary. The
        statistical guarantee is per epoch, not simultaneous over restarts.
        """
        if self.name != "guard" or not self.withdrawn:
            raise ContractError("only a withdrawn guard may restart")
        if not isinstance(scope, str) or not scope.strip() or scope.strip() in self._scopes:
            raise ContractError("a fresh nonempty guard scope is required")
        self.guard_scope = scope.strip()
        self._scopes.add(self.guard_scope)
        self.bank = Bank()
        self.total = self.mass = 0.0
        self.previous = None
        self.withdrawn = False

    def table(self, scores, x, y, t):
        name = self.name
        d = action(scores)
        if name == "direct":
            return d, {}
        if name == "always":
            return action(recover(scores, proposal(x, y)[1])), {}
        if name in ("proxy", "fresh", "ttl", "reuse"):
            chosen, meta, _ = self.bank.apply(scores, x, y, t, name)
            return chosen, meta
        if name == "guard":
            return self._guard(scores, x, y, t, d)
        candidate, ask, now, horizon, rho = self.bank.screen(x, y, d)
        if name == "random":
            # One permutation per block whatever the data; the same number of
            # contexts as the gate requested, among those with a candidate arm.
            order = self.rng.permutation(64)
            picked = [i for i in order if candidate[i] > 0][: int(ask.sum())]
            ask = np.zeros(64, dtype=bool)
            ask[picked] = True
        chosen = d.copy()
        calls = hits = unique = audits = 0
        for arm, signed, value, rows in requests(candidate, ask, now):
            unique += 1
            key = (arm, signed, value)
            mask = abs(signed)

            def paid():
                return bool(conditional(scores[arm], mask, value) > BASE)

            if name == "licensed":
                accept, how = self.store.decide(key, t, f"b{t}", paid, int(horizon[arm]))
                calls += how in ("paid", "audit")
                hits += how in ("same", "transfer")
                audits += how == "audit"
            elif name == "forever" and key in self.memory:
                accept = self.memory[key]
                hits += 1
            else:
                accept = paid()
                calls += 1
                if name == "forever":
                    self.memory[key] = accept
            if accept:
                chosen[rows] = arm + 1
        meta = dict(active=int(ask.sum()), requests=unique, calls=calls, hits=hits, rho=rho)
        if name == "licensed":
            self.store.sweep(t)
            meta.update(audits=audits, state=self.store.monitor.state)
        return chosen, meta

    def _guard(self, scores, x, y, t, d):
        # The probes in hand come from the block in which self.previous was
        # deployed, and both of its tables were committed before those probes.
        # boundary() is a time-uniform radius on the running sum of the errors
        # of the per-block contrasts, so crossing it means a cumulative loss.
        pending = False
        total = self.total
        cumulative = self.mass
        if self.previous is not None and not self.withdrawn:
            gain, mass = advantage(self.previous[0], self.previous[1], x, y)
            total = self.total + gain
            cumulative = self.mass + mass
            try:
                radius = boundary(cumulative, x.shape[1])
            except ValueError as exc:
                raise ContractError(f"guard probe block: {exc}") from exc
            if total < -radius:
                self.total, self.mass = total, cumulative
                self.withdrawn = True
                self.bank = Bank()
                self.previous = None
            else:
                pending = True
        if self.withdrawn:
            return d, dict(active=0, requests=0, calls=0, hits=0, age=0, h=0, arms=0,
                           rho=None, storage=0, withdrawn=True, contrast=self.total,
                           scope=self.guard_scope)
        chosen, meta, _ = self.bank.apply(scores, x, y, t, "reuse")
        if pending:
            self.total, self.mass = total, cumulative
        meta = dict(meta, withdrawn=False, contrast=self.total, scope=self.guard_scope)
        self.previous = (d.copy(), chosen.copy())
        return chosen, meta
