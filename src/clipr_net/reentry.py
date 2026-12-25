"""Opt-in randomized audits of a withdrawn six-bit guard.

Use one long-lived owner and an honest monotone stream clock. Freeze the two
table decisions before each private fair coin. The environment reads only the
returned action, then supplies its bit at the declared delayed tick. For
differing actions the signed statistic (2*T-1)*(2*bit-1) is in [-1, 1].
Conditional on pre-coin history its mean is challenger minus direct reward
if assignment is independent of both potential rewards. Equal actions score
zero. A union bound over epochs e and issued prefixes n spends
alpha/[e(e+1)n(n+1)] on each one-sided Hoeffding bound. Use the longest
complete issuance prefix, never the available-case mean.

Coverage concerns average gain on audited past contexts. A restart is a
fresh trial, not a certificate of future performance. The caller must bind
the actual clock, decision functions and reward-equivalent cost schedule,
maintain this owner across epochs, and keep its design RNG independent of
the environment. There is no persistence or multi-writer guarantee.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from .contract import ContractError
from .decision import ARMS

__all__ = ["GuardReentry", "Trial"]


def _index(x, maximum=None):
    return (isinstance(x, Integral) and not isinstance(x, bool) and x >= 0
            and (maximum is None or x <= maximum))


@dataclass(frozen=True)
class Trial:
    scope: str
    epoch: int
    tick: int
    due: int
    direct: int
    challenger: int
    treatment: int
    action: int
    treatment_probability: float = 0.5

    @property
    def action_probability(self):
        return 1.0 if self.direct == self.challenger else self.treatment_probability


class GuardReentry:
    """Audit contiguous future ticks. Audit calls are outside ordinary Bank calls."""

    def __init__(self, policy, *, seed, alpha=0.05):
        if policy.name != "guard" or not 0 < alpha < 1:
            raise ContractError("need a guard and alpha in (0,1)")
        if getattr(policy, "_audit_owner", None) is not None:
            raise ContractError("retain the original audit owner and its alpha spending")
        self._rng = np.random.default_rng(seed)
        self._policy, self._alpha = policy, float(alpha)
        self._epoch = self._reads = self._calls = 0
        self._charged = 0.0
        self._clock = self._reserved = -1
        self._history = []
        self._open = False
        policy._audit_owner = self

    def begin(self, *, now, start, size, delay, cost, audit_cost=0.0):
        """Reserve the entire interval while withdrawn, including the delay tail.

        cost is incremental future cost per decision. audit_cost is extra cost
        per probe. Both are predeclared in units of a correct answer. The
        conservative restart test deducts both per tick, giving no implicit
        credit for speculative future reuse.
        """
        if self._open or not self._policy.withdrawn:
            raise ContractError("begin only while withdrawn with no open audit")
        if (not all(_index(x) for x in (now, start, size, delay)) or not size or not delay
                or now < self._clock or start <= max(now, self._reserved)):
            raise ContractError("need fresh future ticks, positive size and positive delay")
        if any(not math.isfinite(c) or c < 0 for c in (cost, audit_cost)):
            raise ContractError("costs must be finite and nonnegative")
        self._clock, self._start, self._size, self._delay = map(int, (now, start, size, delay))
        self._reserved = self._start + self._size - 1 + self._delay
        self._cost, self._audit_cost = float(cost), float(audit_cost)
        self._epoch += 1
        self._scope = self._policy.guard_scope
        self._issued, self._bits = [], {}
        self._prefix = self._sum = 0
        self._open = True

    def _check(self):
        if not self._open or not self._policy.withdrawn or self._policy.guard_scope != self._scope:
            raise ContractError("closed or stale audit")

    def issue(self, tick, direct, challenger):
        """Commit both arm choices, then randomize. Return the single arm to read."""
        self._check()
        if (not _index(tick) or tick != self._start + len(self._issued)
                or tick < self._clock or len(self._issued) >= self._size):
            raise ContractError("one issue per reserved tick, in order")
        if not (_index(direct, ARMS) and _index(challenger, ARMS)):
            raise ContractError("invalid arm")
        self._clock, direct, challenger = int(tick), int(direct), int(challenger)
        treatment = int(self._rng.integers(2))
        action = challenger if treatment else direct
        trial = Trial(self._scope, self._epoch, self._clock, self._clock + self._delay,
                      direct, challenger, treatment, action)
        self._issued.append(trial)
        self._calls += 1
        self._reads += 1
        self._charged += self._audit_cost
        return trial

    def observe(self, ticket, tick, bit):
        """Accept one delayed bit for the original issuance, exactly when due."""
        self._check()
        if (not isinstance(ticket, Trial) or not _index(tick)
                or tick < self._clock or tick != ticket.due or not _index(bit, 1)):
            raise ContractError("invalid or mistimed response")
        i = ticket.tick - self._start
        if not 0 <= i < len(self._issued) or ticket is not self._issued[i] or i in self._bits:
            raise ContractError("stale, foreign or duplicate response")
        self._clock = int(tick)
        self._bits[i] = int(bit)
        while self._prefix in self._bits:
            t = self._issued[self._prefix]
            if t.direct != t.challenger:
                self._sum += (2 * t.treatment - 1) * (2 * self._bits[self._prefix] - 1)
            self._prefix += 1

    def evidence(self):
        """Running lower confidence bound. Only finish can authorize a reset."""
        self._check()
        n, e = self._prefix, self._epoch
        spend = self._alpha / (e * (e + 1))
        gain = self._sum / n if n else None
        radius = math.sqrt(2 * math.log(n * (n + 1) / spend) / n) if n else None
        lower = gain - radius - self._cost - self._audit_cost if n else None
        return dict(scope=self._scope, epoch=e, epoch_alpha=spend, start=self._start,
                    size=self._size, delay=self._delay, cost=self._cost, audit_cost=self._audit_cost,
                    issued=len(self._issued), responses=len(self._bits), prefix=n,
                    gain=gain, radius=radius, lower_net=lower)

    def finish(self):
        """Close all prespecified ticks or refuse. No early successful stopping.

        A complete epoch with a positive net lower bound opens the first unused
        scope audit-{epoch}-{start}[.k]; a refused reset is recorded under
        `refused`.
        """
        result = self.evidence()
        if self._prefix != self._size:
            raise ContractError("incomplete interval, wait for all bits or abort")
        result["reset"] = result["lower_net"] > 0
        result["next_scope"] = None
        result["refused"] = None
        if result["reset"]:
            base = f"audit-{self._epoch}-{self._start}"
            name = base
            suffix = 1
            while name in self._policy._scopes:
                name = f"{base}.{suffix}"
                suffix += 1
            try:
                self._policy.reset_guard(scope=name)
            except ContractError as exc:
                result["reset"] = False
                result["refused"] = str(exc)
            else:
                result["next_scope"] = name
        return self._close(result)

    def abort(self):
        """Censor without a restart. Both the interval and epoch alpha remain spent."""
        if not self._open:
            raise ContractError("no open audit")
        return self._close(dict(scope=self._scope, epoch=self._epoch, start=self._start,
                                size=self._size, delay=self._delay, cost=self._cost,
                                audit_cost=self._audit_cost, reset=False, aborted=True,
                                epoch_alpha=self._alpha / (self._epoch * (self._epoch + 1))))

    def _close(self, result):
        log = tuple((t, self._bits.get(i)) for i, t in enumerate(self._issued))
        self._history.append((result.copy(), log))
        self._open = False
        return result

    @property
    def history(self):
        return tuple((result.copy(), log) for result, log in self._history)

    @property
    def counters(self):
        return dict(audit_challenger_calls=self._calls, audit_reads_issued=self._reads,
                    audit_cost=self._charged, alpha_spent=self._alpha * self._epoch / (self._epoch + 1))
