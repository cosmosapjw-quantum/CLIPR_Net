"""Regression tests for R04 repairs (D3-03, D6-02, D6-03) and guard invariants.

Tests for D3-03, D6-02, and D6-03 fail against pre-fix HEAD
(23aae741c1e8eb08961a4e5f35cf77d31cdd9625) and pass after the R04 repairs.
The invariance digest test and coordination checks pass both before and after.
"""

from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

from clipr_net import decision, policies
from clipr_net.cache import TransferReuse
from clipr_net.contract import ContractError
from clipr_net.decision import CUBE, action
from clipr_net.gate import MismatchMonitor
from clipr_net.policies import Bank, Policy
from clipr_net.reentry import GuardReentry

ALARM_SIZE_LIMIT = 1 << 17
INVARIANCE_DIGEST = "9785db7d752716a1610ac8e4c307b645478e59bd2447008f49988ad7d0556668"


def _oracle_alarm_lower(tolerance, alpha, window):
    """Independent lower-scan exact oracle for min{c >= 1 : P(Bin(w, tol) >= c) <= alpha}."""
    tol = tolerance if isinstance(tolerance, Fraction) else Fraction(repr(float(tolerance)))
    alp = alpha if isinstance(alpha, Fraction) else Fraction(repr(float(alpha)))
    p, q = tol.numerator, tol.denominator
    r = q - p
    w = int(window)
    total = pow(q, w)
    target = (alp.numerator * total) // alp.denominator
    term = pow(r, w)
    tail = total
    for c in range(0, w + 1):
        if tail <= target:
            return c
        tail -= term
        if c < w:
            term = term * (w - c) * p // ((c + 1) * r)
    return w + 1


def _withdrawn_guard(seed=0):
    p = Policy("guard", seed=seed)
    scores = np.full((4, 64), 0.2)
    x = np.tile(CUBE, (4, 2))
    p.previous = (action(scores), np.ones(64, dtype=int))
    p.table(scores, x, np.zeros_like(x), 1)
    assert p.withdrawn
    return p


def _pending_guard(seed=0):
    """Guard with an uncommitted previous table (direct=0, deployed=1)."""
    p = Policy("guard", seed=seed)
    scores = np.full((4, 64), 0.5)
    p.previous = (np.zeros(64, dtype=int), np.ones(64, dtype=int))
    assert not p.withdrawn and p.total == 0.0 and p.mass == 0.0
    return p, scores


def _run_positive_epoch(policy, owner, *, start, size=40, delay=2, cost=0.05, audit_cost=0.02):
    owner.begin(now=start - 1, start=start, size=size, delay=delay, cost=cost, audit_cost=audit_cost)
    tickets = []
    for offset in range(size + delay):
        tick = start + offset
        if offset >= delay:
            t = tickets[offset - delay]
            owner.observe(t, tick, int(t.action == t.challenger))
        if offset < size:
            tickets.append(owner.issue(tick, 0, 1))
    return owner.evidence()


# --------------------------------------------------------------------------- D3-03
@pytest.mark.parametrize(
    ("tolerance", "alpha", "window", "expected"),
    [
        (0.05, 0.05, 1, 1),
        (0.1, 1e-16, 32, 24),
        (0.01, 1e-15, 100, 17),
        (0.5, 1e-300, 100, 101),
        (0.1, 0.01, 2, 2),
        (0.01, 1e-16, 32, 13),
        (0.01, 1e-16, 8, 8),
        (0.1, 0.05, 4096, 442),
        (0.3, 0.05, 4097, 1278),
        (0.10, 0.05, 32, 7),
    ],
)
def test_d3_03_exact_default_alarm(tolerance, alpha, window, expected):
    assert _oracle_alarm_lower(tolerance, alpha, window) == expected
    monitor = MismatchMonitor(tolerance, alpha, window=window)
    assert type(monitor.alarm) is int
    assert monitor.alarm == expected


def test_d3_03_size_rule_boundary_and_explicit_alarm():
    # tolerance 0.1 -> q = 10, d = 4 -> max admitted window = 131072 // 4 = 32768
    m_ok = MismatchMonitor(0.1, 0.05, window=32768)
    assert m_ok.alarm == _oracle_alarm_lower(0.1, 0.05, 32768)

    with pytest.raises(ContractError) as exc_info:
        MismatchMonitor(0.1, 0.05, window=32769)
    msg = str(exc_info.value)
    assert msg.startswith("alarm must be given explicitly") and "131072" in msg

    m_explicit = MismatchMonitor(0.1, 0.05, window=32769, alarm=100)
    assert m_explicit.alarm == 100

    # Stated narrowing for small tolerances relative to decimal length
    with pytest.raises(ContractError) as exc_narrow:
        MismatchMonitor(0.001, 0.05, window=20000)
    assert str(exc_narrow.value).startswith("alarm must be given explicitly")
    assert MismatchMonitor(0.001, 0.05, window=20000, alarm=29).alarm == 29


def test_d3_03_alpha_denominator_limit():
    admitted = Fraction(1, (1 << (ALARM_SIZE_LIMIT - 1)) + 1)
    assert admitted.denominator.bit_length() == ALARM_SIZE_LIMIT
    assert MismatchMonitor(0.5, admitted, window=1).alarm == 2

    refused = Fraction(1, 1 << ALARM_SIZE_LIMIT)
    assert refused.denominator.bit_length() == ALARM_SIZE_LIMIT + 1
    with pytest.raises(ContractError) as exc_info:
        MismatchMonitor(0.5, refused, window=1)
    msg = str(exc_info.value)
    assert msg.startswith("alarm must be given explicitly") and "131072" in msg
    assert MismatchMonitor(0.5, refused, window=1, alarm=2).alarm == 2


@pytest.mark.parametrize("bad_window", [True, np.bool_(True), 1.5, 32.0])
def test_d3_03_non_integer_and_bool_window_refused(bad_window):
    with pytest.raises(ContractError, match="window must be an integer when alarm is not given"):
        MismatchMonitor(0.1, 0.05, window=bad_window)


def test_d3_03_numpy_integer_window_no_wrap():
    assert MismatchMonitor(0.1, 0.05, window=np.int64(32)).alarm == 7
    with pytest.raises(ContractError) as exc_info:
        MismatchMonitor(0.1, 0.05, window=np.int64(2**62))
    assert str(exc_info.value).startswith("alarm must be given explicitly")


def test_d3_03_underflow_decimal_refused():
    with pytest.raises(ContractError, match=r"tolerance and alpha in \(0, 1\)"):
        MismatchMonitor(0.1, Decimal("1e-400"), window=32)
    with pytest.raises(ContractError, match=r"tolerance and alpha in \(0, 1\)"):
        MismatchMonitor(Decimal("1e-400"), 0.05, window=32)


# --------------------------------------------------------------------------- D6-02
@pytest.mark.parametrize("bit_value", [0, 1])
def test_d6_02_boundary_refusal_is_atomic_and_contract_error(bit_value):
    p, scores = _pending_guard()
    x = np.tile(np.arange(5, dtype=np.int64), (4, 1))
    y = np.full((4, 5), bit_value, dtype=np.int64)
    snapshot = (p.total, p.mass, p.withdrawn, p.previous, p.guard_scope)

    for _ in range(2):
        with pytest.raises(ContractError, match=r"^guard probe block: ") as exc_info:
            p.table(scores, x, y, 1)
        assert isinstance(exc_info.value.__cause__, ValueError)
        assert (p.total, p.mass, p.withdrawn, p.previous, p.guard_scope) == snapshot


def test_d6_02_bank_apply_failure_is_atomic(monkeypatch):
    p, scores = _pending_guard()
    x = np.tile(CUBE, (4, 2))
    y = np.ones((4, 128), dtype=np.int64)
    snapshot = (p.total, p.mass, p.withdrawn, p.previous, p.guard_scope)

    def boom(*args, **kwargs):
        raise RuntimeError("injected bank failure")

    orig = Bank.apply
    monkeypatch.setattr(Bank, "apply", boom)
    with pytest.raises(RuntimeError, match="injected bank failure"):
        p.table(scores, x, y, 1)
    assert (p.total, p.mass, p.withdrawn, p.previous, p.guard_scope) == snapshot

    monkeypatch.setattr(Bank, "apply", orig)
    p.table(scores, x, y, 1)
    assert p.total == pytest.approx(0.4)
    assert p.mass == pytest.approx(1.0)


# --------------------------------------------------------------------------- D6-03
def test_d6_03_taken_auto_scope_picks_first_unused_suffix():
    p = _withdrawn_guard()
    p.reset_guard(scope="audit-1-2")
    p.previous = (np.zeros(64, dtype=int), np.ones(64, dtype=int))
    x = np.tile(CUBE, (4, 2))
    p.table(np.full((4, 64), 0.2), x, np.zeros_like(x), 1)
    assert p.withdrawn

    owner = GuardReentry(p, seed=101, alpha=0.05)
    ev = _run_positive_epoch(p, owner, start=2, size=40)
    assert ev["lower_net"] > 0

    res = owner.finish()
    assert res["reset"] is True
    assert res["next_scope"] == "audit-1-2.1"
    assert res["refused"] is None
    assert p.guard_scope == "audit-1-2.1"
    assert not p.withdrawn
    assert len(owner.history) == 1

    with pytest.raises(ContractError):
        owner.finish()


def test_d6_03_multiple_taken_suffixes():
    p = _withdrawn_guard()
    for taken in ("audit-1-2", "audit-1-2.1"):
        p.reset_guard(scope=taken)
        p.previous = (np.zeros(64, dtype=int), np.ones(64, dtype=int))
        x = np.tile(CUBE, (4, 2))
        p.table(np.full((4, 64), 0.2), x, np.zeros_like(x), 1)
        assert p.withdrawn

    owner = GuardReentry(p, seed=101, alpha=0.05)
    _run_positive_epoch(p, owner, start=2, size=40)
    res = owner.finish()
    assert res["reset"] is True
    assert res["next_scope"] == "audit-1-2.2"
    assert res["refused"] is None
    assert len(owner.history) == 1


def test_d6_03_refused_reset_closes_epoch_once(monkeypatch):
    p = _withdrawn_guard()
    owner = GuardReentry(p, seed=101, alpha=0.05)
    ev = _run_positive_epoch(p, owner, start=2, size=40)
    assert ev["lower_net"] > 0

    def refuse(*args, **kwargs):
        raise ContractError("policy refused reset")

    monkeypatch.setattr(p, "reset_guard", refuse)
    res = owner.finish()
    assert res["reset"] is False
    assert res["next_scope"] is None
    assert res["refused"] == "policy refused reset"
    assert p.withdrawn is True
    assert len(owner.history) == 1

    with pytest.raises(ContractError):
        owner.finish()


def test_d6_03_non_positive_complete_epoch_has_new_keys():
    p = _withdrawn_guard()
    owner = GuardReentry(p, seed=101, alpha=0.05)
    owner.begin(now=1, start=2, size=4, delay=1, cost=0.05, audit_cost=0.02)
    for i in range(4):
        t = owner.issue(2 + i, 0, 1)
        owner.observe(t, 3 + i, int(t.action == t.direct))
    res = owner.finish()
    assert res["reset"] is False
    assert res["next_scope"] is None
    assert res["refused"] is None
    assert len(owner.history) == 1


# --------------------------------------------------------------------------- Invariants & R03 coordination
def test_guard_invariance_digest():
    """Pinned SHA-256 over a seeded sequence of guard blocks (m = 128).

    Any later node that intentionally changes ``reuse``, ``decision``,
    ``locked``, or ``policies`` must re-pin ``INVARIANCE_DIGEST`` from its own
    pre-change source, just as it must regenerate
    ``production/evidence/R04/audit_epochs.json``.
    """
    deviated = (4, 12, 14, 16, 18, 22, 30, 32, 36, 38, 40, 48, 50, 54, 56, 60)
    honest = [c for c in range(0, 64, 2) if c not in deviated]
    rng = np.random.default_rng(20261225)
    p = Policy("guard", seed=7)
    digest = hashlib.sha256()
    for t in range(1, 17):
        x = np.tile(CUBE, (4, 2))
        if t <= 6:
            scores = np.clip(rng.normal(0.58, 0.12, size=(4, 64)), 0.05, 0.95)
            y = rng.integers(0, 2, size=(4, 128), dtype=np.int64)
        else:
            scores = np.full((4, 64), 0.5, dtype=np.float64)
            scores[0, honest] = 0.9
            y = np.zeros((4, 128), dtype=np.int64)
            y[0] = np.isin(x[0], honest).astype(np.int64)
            y[1:, :64] = 1
        chosen, diag = p.table(scores, x, y, t)
        digest.update(np.ascontiguousarray(chosen).tobytes())
        digest.update(json.dumps(diag, sort_keys=True).encode("ascii"))
        digest.update(repr((float(p.total), float(p.mass), bool(p.withdrawn))).encode("ascii"))
    assert digest.hexdigest() == INVARIANCE_DIGEST


def test_defaults_and_licence_bound_unchanged():
    assert policies.DEFAULT == "direct"
    assert policies.DEFAULT_STYLE == "mlp"
    m = MismatchMonitor(policies.TOLERANCE, policies.ALPHA)
    assert m.alarm == 7
    for _ in range(149):
        assert m.add(False) == "probation"
    assert m.add(False) == "licensed"


def test_d8a03_transfer_reuse_relicense_preserves_monitor_on_error():
    """CPU coordination check for R03-exec D8a-03: failed relicense keeps monitor state."""
    monitor = MismatchMonitor(policies.TOLERANCE, policies.ALPHA)
    store = TransferReuse(monitor=monitor, consent=True, audit_rate=1.0, relicense="version")
    val, how = store.decide(b"k", 0, "v1", lambda: np.array([1.0], dtype=np.float32), 10)
    assert how == "paid" and val.dtype == np.float32
    monitor.add(False)
    epoch_before, n_before, state_before = monitor.epoch, monitor.n, monitor.state

    def fail_compute():
        raise RuntimeError("relicense compute failed")

    with pytest.raises(RuntimeError, match="relicense compute failed"):
        store.decide(b"k", 1, "v2", fail_compute, 10)
    assert (monitor.epoch, monitor.n, monitor.state) == (epoch_before, n_before, state_before)

    # Cross-dtype comparison succeeds without RuntimeError and records 1 audit in the new epoch.
    val2, how2 = store.decide(b"k", 2, "v2", lambda: np.array([1.0], dtype=np.float64), 10)
    assert how2 == "audit" and val2.dtype == np.float64
    assert monitor.epoch == epoch_before + 1
    assert monitor.n == 1
    assert monitor.mismatches == 1


def test_d8a09_decision_action_float64_tie_contract():
    """Coordination check for R03-exec D8a-09: ties against BASE=0.60 use float64."""
    assert int(decision.action(np.full(64, 0.6, dtype=np.float32))[0]) == 1
    assert int(decision.action(np.full(64, 0.6, dtype=np.float64))[0]) == 0
