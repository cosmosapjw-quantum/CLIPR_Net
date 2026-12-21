"""The bank stays asleep throughout an independently charged re-entry audit."""

from dataclasses import replace

import numpy as np
import pytest

from clipr_net.contract import ContractError
from clipr_net.decision import CUBE, action
from clipr_net.policies import Bank, Policy
from clipr_net.reentry import GuardReentry


def withdrawn():
    p = Policy("guard")
    scores = np.full((4, 64), 0.2)
    x = np.tile(CUBE, (4, 2))
    p.previous = (action(scores), np.ones(64, dtype=int))
    p.table(scores, x, np.zeros_like(x), 1)
    assert p.withdrawn
    return p


def interval(audit, start, winner, fee=0.05):
    audit.begin(now=start - 1, start=start, size=128, delay=2, cost=fee, audit_cost=0.02)
    tickets = []
    for i in range(130):
        if i >= 2:
            ticket = tickets[i - 2]
            audit.observe(ticket, start + i, int(ticket.action == winner))
        if i < 128:
            tickets.append(audit.issue(start + i, 0, 1))
    return audit.finish()


def test_reversal_cost_spending_and_no_ordinary_paid_calls(monkeypatch):
    monkeypatch.setattr(Bank, "apply", lambda *args: pytest.fail("ordinary bank woke early"))
    p = withdrawn()
    audit = GuardReentry(p, seed=3)
    with pytest.raises(ContractError):
        GuardReentry(p, seed=4)
    loss = interval(audit, 2, winner=0)
    assert not loss["reset"] and loss["gain"] == -1 and p.withdrawn
    high_fee = interval(audit, 132, winner=1, fee=0.9)
    assert high_fee["gain"] == 1 and high_fee["lower_net"] < 0 and p.withdrawn
    win = interval(audit, 262, winner=1)
    assert win["reset"] and win["lower_net"] > 0 and not p.withdrawn
    assert p.mass == p.total == 0 and not p.bank.memory and p.previous is None
    assert sum(r["epoch_alpha"] for r, _ in audit.history) == pytest.approx(0.05 * 3 / 4)
    assert audit.counters["audit_cost"] == pytest.approx(384 * 0.02)
    assert audit.counters["audit_challenger_calls"] == audit.counters["audit_reads_issued"] == 384
    _, log = audit.history[-1]
    assert {t.treatment for t, _ in log} == {0, 1}
    assert all(t.treatment_probability == 0.5 and t.action == bit for t, bit in log)
    with pytest.raises(ContractError):
        audit.finish()


def test_no_gaps_early_release_duplicate_forgery_or_cherry_picking():
    p = withdrawn()
    a = GuardReentry(p, seed=77)
    with pytest.raises(ContractError):
        a.begin(now=1, start=1, size=3, delay=1, cost=0)
    a.begin(now=1, start=2, size=3, delay=1, cost=0)
    with pytest.raises(ContractError):
        a.issue(3, 0, 1)
    t = a.issue(2, 0, 1)
    with pytest.raises(ContractError):
        a.observe(t, 2, 1)
    with pytest.raises(ContractError):
        a.observe(replace(t, action=4), 3, 1)
    a.observe(t, 3, t.action)
    with pytest.raises(ContractError):
        a.observe(t, 3, 0)
    a.issue(3, 0, 1)
    last = a.issue(4, 0, 1)
    a.observe(last, 5, last.action)
    assert a.evidence()["prefix"] == 1 and a.evidence()["responses"] == 2
    with pytest.raises(ContractError):
        a.finish()
    assert not a.abort()["reset"] and p.withdrawn
    with pytest.raises(ContractError):
        a.begin(now=5, start=5, size=1, delay=1, cost=0)
    a.begin(now=5, start=6, size=1, delay=1, cost=0)
    t2 = a.issue(6, 2, 2)
    assert t2.action_probability == 1
    with pytest.raises(ContractError):
        a.observe(t, 7, 1)
    a.observe(t2, 7, 1)
    assert a.finish()["gain"] == 0 and p.withdrawn
    assert a.counters["alpha_spent"] == pytest.approx(0.05 * 2 / 3)


def test_new_guard_scope_invalidates_pending_evidence():
    p = withdrawn()
    a = GuardReentry(p, seed=8)
    a.begin(now=1, start=2, size=1, delay=1, cost=0)
    t = a.issue(2, 0, 1)
    p.reset_guard(scope="operator")
    with pytest.raises(ContractError):
        a.observe(t, 3, 1)
    with pytest.raises(ContractError):
        a.finish()
    assert a.abort()["aborted"]
