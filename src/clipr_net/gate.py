"""Decisions taken before a paid computation, and the evidence that licenses them.

Nothing here reads the outcome of an action that was not taken.

pregate, information_value
    Value of deciding from a cheap record Z instead of the detailed record X.
plan
    Choice among direct, stored and recomputed answers from prior intervals.
call_probability
    Randomized call rule and its hard limits in temperature and price.
backward, transport_radius, transport_verdict
    Finite-horizon comparison of a reference transition model with the truth.
hoeffding_radius, safe_horizon
    Simultaneous radius over predeclared statistics, and the horizon it
    supports under a stated drift bound.
MismatchMonitor
    Licence and withdrawal for reusing earlier decisions, from audits drawn
    on the selected population.
"""

from __future__ import annotations

import math
import numbers
from collections import deque
from fractions import Fraction

from .contract import ContractError

_ROW_SUM_TOL = 1e-12

__all__ = [
    "MismatchMonitor",
    "backward",
    "call_probability",
    "hoeffding_radius",
    "information_value",
    "plan",
    "pregate",
    "safe_horizon",
    "transport_radius",
    "transport_verdict",
]


def _groups(labels):
    index = {}
    for i, key in enumerate(labels):
        index.setdefault(key, []).append(i)
    return index


def _mass(delta, weight, *observations):
    n = len(delta)
    if not n or any(len(obs) != n for obs in observations):
        raise ContractError("one observation per gain and at least one record required")
    if any(not math.isfinite(d) for d in delta):
        raise ContractError("gains must be finite")
    for obs in observations:
        if any(not (label == label) for label in obs):
            raise ContractError("observation labels must compare equal to themselves")
    if weight is None:
        return [Fraction(1, n)] * n
    mass = list(weight)
    if len(mass) != n or any(not math.isfinite(v) or v < 0 for v in mass):
        raise ContractError("one finite nonnegative weight per record required")
    total = sum(mass)
    if not math.isfinite(total) or total <= 0:
        raise ContractError("total mass must be finite and positive")
    return mass


def pregate(delta, z, weight=None):
    """Exact comparison of the detailed and the cheap call rule.

    ``delta[i]`` is the gain of calling on record ``i`` net of its price,
    ``z[i]`` the cheap observation of that record and ``weight[i]`` its mass
    (uniform if omitted). Entries may be ``Fraction``. Returns

    detailed  E[delta+], the value of deciding from the full record
    cheap     E[(E[delta | Z])+], the value of the best rule that reads Z
    regret    their difference
    half      (E|delta| - E|E[delta | Z]|) / 2
    mixed     E min(E[delta+ | Z], E[(-delta)+ | Z])

    The last three are equal: regret arises only where one value of Z holds
    records of strictly opposite sign.
    """
    delta, z = list(delta), list(z)
    w = _mass(delta, weight, z)
    total = sum(w)
    detailed = sum(wi * max(d, 0) for wi, d in zip(w, delta))
    absolute = sum(wi * abs(d) for wi, d in zip(w, delta))
    cheap = folded = mixed = 0
    for rows in _groups(z).values():
        net = sum(w[i] * delta[i] for i in rows)
        pos = sum(w[i] * max(delta[i], 0) for i in rows)
        cheap += max(net, 0)
        folded += abs(net)
        mixed += min(pos, pos - net)
    return dict(
        detailed=detailed / total,
        cheap=cheap / total,
        regret=(detailed - cheap) / total,
        half=(absolute - folded) / (2 * total),
        mixed=mixed / total,
    )


def information_value(delta, z, w, weight=None):
    """V(W | Z) = (E|E[delta | Z, W]| - E|E[delta | Z]|) / 2, the most a reader
    of Z should pay, on average, to also read W before deciding."""
    delta, z, w = list(delta), list(z), list(w)
    mass = _mass(delta, weight, z, w)

    def folded(labels):
        return sum(abs(sum(mass[i] * delta[i] for i in rows)) for rows in _groups(labels).values())

    return (folded(list(zip(z, w))) - folded(z)) / (2 * sum(mass))


def plan(intervals):
    """Choose among plans from intervals on their value net of cost.

    ``intervals`` maps a name to ``(low, high)``, obtained before any of the
    plans is executed. Returns ``(choice, regret)``. ``choice`` is the plan
    whose low end strictly exceeds every other high end, or ``None`` when the
    evidence does not separate them. ``regret[name]`` bounds the loss of
    committing to ``name``.
    """
    if len(intervals) < 2 or any(lo > hi for lo, hi in intervals.values()):
        raise ContractError("need at least two plans with low <= high")
    regret, choice = {}, None
    for name, (lo, _) in intervals.items():
        rival = max(hi for other, (_, hi) in intervals.items() if other != name)
        regret[name] = max(rival - lo, 0)
        if lo > rival:
            choice = name
    return choice, regret


def call_probability(gain, price, temperature):
    """Logistic call rule ``sigmoid((gain - price) / temperature)``.

    Temperature 0 is the hard rule ``gain > price`` (a tie does not call).
    Infinite temperature ignores the evidence and calls with probability 1/2.
    An infinite price never calls; a price of minus infinity always calls.
    """
    try:
        if math.isnan(gain) or math.isnan(price) or not temperature >= 0:
            raise ContractError("gain and price must be numbers and temperature nonnegative")
        margin = gain - price
        if math.isnan(margin):
            raise ContractError("gain and price are both infinite")
        if math.isinf(margin):
            return 1.0 if margin > 0 else 0.0
        if temperature == 0:
            return 1.0 if margin > 0 else 0.0
        if math.isinf(temperature):
            return 0.5
        t = margin / temperature
        return 1 / (1 + math.exp(-t)) if t >= 0 else math.exp(t) / (1 + math.exp(t))
    except OverflowError as exc:
        raise ContractError("gain, price or temperature overflowed float range") from exc


def _check_real(value, what):
    if not isinstance(value, numbers.Real):
        raise ContractError(f"{what} entries must be real numbers (Decimal rejected)")
    if not isinstance(value, numbers.Rational):
        try:
            finite = math.isfinite(value)
        except OverflowError as exc:
            raise ContractError(f"{what} entry overflowed float range") from exc
        if not finite:
            raise ContractError(f"{what} entries must be finite")


def backward(kernels, payoff):
    """Values ``v_h = payoff`` and ``v_{j-1} = K_j v_j`` for reference kernels
    ``K_1 .. K_h`` given as row-stochastic lists. Returns ``[v_0, .., v_h]``.

    Payoff and kernels must be non-empty with real entries (Decimal rejected)
    and finite inexact values. Each row must match the value vector length, be
    nonnegative, and sum to 1 (exact for all-Rational rows; within ``1e-12``
    via ``math.fsum`` otherwise)."""
    payoff_list = list(payoff)
    if not payoff_list:
        raise ContractError("payoff must have at least one entry")
    for entry in payoff_list:
        _check_real(entry, "payoff")
    values = [payoff_list]
    for kernel in reversed(list(kernels)):
        v = values[0]
        rows = list(kernel)
        if not rows:
            raise ContractError("kernel must have at least one row")
        next_values = []
        for row in rows:
            r = list(row)
            if len(r) != len(v):
                raise ContractError("kernel row length must match value vector")
            for entry in r:
                _check_real(entry, "kernel")
                if entry < 0:
                    raise ContractError("kernel entries must be nonnegative")
            if all(isinstance(entry, numbers.Rational) for entry in r):
                exact_sum = sum(int(entry) if isinstance(entry, numbers.Integral) else entry for entry in r)
                if exact_sum != 1:
                    raise ContractError("rational kernel row must sum to 1")
            else:
                try:
                    total = math.fsum(r)
                except OverflowError as exc:
                    raise ContractError("kernel row sum overflowed float range") from exc
                if not abs(total - 1) <= _ROW_SUM_TOL:
                    raise ContractError("kernel row must sum to 1 within tolerance")
            next_values.append(sum(k * x for k, x in zip(r, v)))
        values.insert(0, next_values)
    return values


def transport_radius(eps, values):
    """``R_h = sum_j eps_j * osc(v_j)`` for ``j = 0 .. h``.

    ``eps[0]`` bounds the total variation between the true and the reference
    initial law, ``eps[j]`` the total variation of every reachable row of step
    ``j``. The true gain differs from the reference gain by at most ``R_h``.
    """
    if len(eps) != len(values) or any(not 0 <= e <= 1 for e in eps):
        raise ContractError("one total-variation bound in [0, 1] per value vector")
    return sum(e * (max(v) - min(v)) for e, v in zip(eps, values))


def transport_verdict(estimate, radius):
    """``reuse`` if the reference gain exceeds the radius, ``direct`` if even the
    upper end is not positive, ``undetermined`` otherwise."""
    if radius < 0:
        raise ContractError("negative radius")
    if estimate > radius:
        return "reuse"
    if estimate + radius <= 0:
        return "direct"
    return "undetermined"


def hoeffding_radius(n, tests, alpha=0.05, pending=0):
    """Two-sided radius valid at once for ``tests`` predeclared means of ``n``
    terms of range 1, plus the worst case of ``pending`` unreleased terms."""
    try:
        finite = math.isfinite(n) and math.isfinite(tests)
    except OverflowError as exc:
        raise ContractError("sample size and test count must fit in float range") from exc
    if not finite or n < 1 or tests < 1 or not 0 < alpha < 1 or not 0 <= pending <= n:
        raise ContractError("invalid sample size, test count, level or pending count")
    try:
        return math.sqrt(math.log(2 * tests / alpha) / (2 * n)) + pending / (2 * n)
    except OverflowError as exc:
        raise ContractError("sample size and test count must fit in float range") from exc


def safe_horizon(net, drift, mass, cap=64):
    """Largest count of future steps ``h <= cap`` with ``net > mass * drift * h``.

    ``net`` is a lower bound on the current gain after radius, fee and the
    drift already accrued. The result is a guarantee only under the stated
    drift bound; a larger change voids it.
    """
    if drift < 0 or mass < 0 or cap < 0:
        raise ContractError("drift, mass and cap must be nonnegative")
    return sum(net > mass * drift * h for h in range(1, cap + 1))


class MismatchMonitor:
    """Licence to reuse earlier decisions, from audits on the selected population.

    An audit compares a stored decision with a fresh one on a request that the
    reuse rule selected. Granting the licence is the risky act. It needs the
    time-uniform upper bound on the mean mismatch rate of the audits of this
    epoch to be at most ``tolerance``. Withdrawal is the safe act and comes
    early: by that bound after a licence, or by ``alarm`` mismatches among the
    last ``window`` audits. A withdrawn monitor stays withdrawn until ``reset``.

    For indicators X_i with conditional means m_i and fixed ``lam``,
    P(exists n: sum(m_i - X_i) >= log(1/alpha)/lam + lam n / 8) <= alpha,
    so ``upper`` holds at every audit count at once. It describes the audited
    past. It does not bound a later change.
    """

    def __init__(self, tolerance, alpha=0.05, lam=None, window=32, alarm=None):
        if not (0 < tolerance < 1 and 0 < alpha < 1 and window >= 1):
            raise ContractError("tolerance and alpha in (0, 1), window positive")
        self.tolerance, self.alpha, self.window = tolerance, alpha, int(window)
        self.lam = min(1.0, 4 * tolerance) if lam is None else float(lam)
        if not 0 < self.lam <= 8:
            raise ContractError("lam must lie in (0, 8]")
        if alarm is None:
            # Smallest c in 1..w+1 with P(Bin(w, tol) >= c) <= alpha, evaluated exactly
            # in integers. A Fraction is kept as is; other numbers are read as their
            # shortest decimal via repr(float(x)). Requires w * q.bit_length() <= 131072
            # and alpha denominator bit_length <= 131072; otherwise pass alarm explicitly.
            alarm_size_limit = 1 << 17
            if not isinstance(window, numbers.Integral) or isinstance(window, bool):
                raise ContractError("window must be an integer when alarm is not given")
            w = int(window)
            tol = tolerance if isinstance(tolerance, Fraction) else Fraction(repr(float(tolerance)))
            alp = alpha if isinstance(alpha, Fraction) else Fraction(repr(float(alpha)))
            if not (0 < tol < 1 and 0 < alp < 1):
                raise ContractError("tolerance and alpha in (0, 1), window positive")
            p, q = tol.numerator, tol.denominator
            r = q - p
            num, den = alp.numerator, alp.denominator
            d = q.bit_length()
            if w * d > alarm_size_limit or den.bit_length() > alarm_size_limit:
                raise ContractError(
                    f"alarm must be given explicitly when size exceeds {alarm_size_limit}"
                )
            threshold = (num * pow(q, w)) // den
            term = pow(p, w)
            tail = term
            alarm = w + 1
            k = w
            while tail <= threshold:
                alarm = k
                term = term * k * r // ((w - k + 1) * p)
                tail += term
                k -= 1
        self.alarm = int(alarm)
        self.epoch = -1
        self.reset()

    def reset(self):
        self.n = self.mismatches = 0
        self.recent = deque(maxlen=self.window)
        self.state = "probation"
        self.epoch += 1

    def upper(self):
        if self.n == 0:
            return 1.0
        slack = math.log(1 / self.alpha) / (self.lam * self.n) + self.lam / 8
        return min(1.0, self.mismatches / self.n + slack)

    def add(self, mismatch):
        mismatch = bool(mismatch)
        self.n += 1
        self.mismatches += mismatch
        self.recent.append(mismatch)
        if self.state == "withdrawn":
            return self.state
        if sum(self.recent) >= self.alarm:
            self.state = "withdrawn"
        elif self.upper() <= self.tolerance:
            self.state = "licensed"
        elif self.state == "licensed":
            self.state = "withdrawn"
        return self.state

    @property
    def licensed(self):
        return self.state == "licensed"
