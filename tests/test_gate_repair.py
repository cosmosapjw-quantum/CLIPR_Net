"""Regression cases for exact recall, pre-call evidence, withdrawal and charging."""

from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from clipr_net import cost, gate
from clipr_net.cache import ExactMemo, TransferReuse, state_key
from clipr_net.contract import ContractError


def test_key_preserves_rank_and_primitive_dtype_and_rejects_ambiguous_layouts():
    values = [np.array(1, dtype="i4"), np.array([1], dtype="i4"), np.array([1], dtype="u4")]
    keys = [state_key(a) for a in values]
    got = ExactMemo().evaluate("v", keys, lambda rows: [values[i].ndim for i in rows])
    assert len(set(keys)) == 3 and got == [0, 1, 1]
    a = np.arange(12).reshape(3, 4).T
    assert state_key(a) == state_key(a.copy())
    for dt in (object, [("a", "i4")], [("b", "i4")], np.dtype("i4", metadata={"unit": "s"})):
        with pytest.raises(ContractError):
            state_key(np.empty(1, dtype=dt))


def test_cache_owns_nested_outputs_even_after_write_flags_change():
    memo = ExactMemo()
    src = {"x": [np.array([1, 2])]}
    one, two = memo.evaluate("v", [b"k", b"k"], lambda rows: [src])
    src["x"][0][:] = 4
    one["x"][0][:] = 3
    assert two["x"][0].tolist() == [1, 2]
    assert memo.evaluate("v", [b"k"], None)[0]["x"][0].tolist() == [1, 2]
    arr = memo.evaluate("v", [b"a"], lambda rows: [np.array([5])])[0]
    assert not arr.flags.writeable
    arr.setflags(write=True)
    arr[:] = 0
    assert memo.evaluate("v", [b"a"], None)[0].item() == 5
    store = TransferReuse()
    out, _ = store.decide("k", 1, "v", lambda: [3], 5)
    out[0] = -1
    stored, how = store.decide("k", 2, "v", None, 5)
    assert how == "same" and stored == [3]
    stored[0] = -2
    assert store.decide("k", 3, "v", None, 5)[0] == [3]


def test_information_requires_a_common_support():
    d, z, w = [1, -1], [0, 0], [1, 2]
    assert gate.information_value(d, iter(z), iter(w)) == Fraction(1, 2)
    for labels in ([0], [0, 1, 2]):
        with pytest.raises(ContractError):
            gate.pregate(d, labels)
        with pytest.raises(ContractError):
            gate.information_value(d, z, labels)
        with pytest.raises(ContractError):
            gate.information_value(d, labels, w)
    for mass in ([1], [1, 1, 1], [0, 0], [-1, 2], [1, np.nan], [1, np.inf]):
        with pytest.raises(ContractError):
            gate.information_value(d, z, w, mass)
        with pytest.raises(ContractError):
            gate.pregate(d, z, mass)
    with pytest.raises(ContractError):
        gate.information_value([], [], [])
    with pytest.raises(ContractError):
        gate.pregate([np.nan], [0])


def test_meter_full_totals_prefix_quantiles_and_preregistered_overruns():
    meter = cost.Meter(keep=2, deadline_ms=2)
    for k in range(1, 6):
        meter._add("work", k * 10**6, 2 * 10**6, 3)
    rec = meter.summary()["work"]
    assert rec["calls"] == 5 and rec["rows"] == 15 and rec["wall_ms"] == 15
    assert rec["rows_per_s"] == 1000 and rec["cpu_ms"] == 10 and rec["max_ms"] == 5
    assert rec["retained"] == 2 and rec["truncated"] and rec["p99_ms"] == 2
    assert rec["over"] == 3 and rec["retained_over"] == 0
    assert meter.summary(1)["work"]["over"] is None
    meter.reset()
    meter._add("work", 3 * 10**6, 100, 1)
    assert meter.summary()["work"]["over"] == 1
    with pytest.raises(ValueError):
        cost.Meter(keep=0)


def test_exclusive_phase_charges_include_each_sync_once(monkeypatch):
    import torch

    now = [0]

    def spend(ms):
        now[0] += ms * 10**6

    monkeypatch.setattr(cost, "time", SimpleNamespace(
        perf_counter_ns=lambda: now[0], process_time_ns=lambda: now[0] // 2))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: spend(1))
    meter = cost.Meter("cuda")
    with meter.phase("memo"):
        spend(3)
        with meter.phase("network"):
            spend(4)
    s = meter.summary()
    assert s["memo"]["wall_ms"] == 10 and s["network"]["wall_ms"] == 5
    assert s["sync"]["calls"] == 4 and s["sync"]["cpu_ms"] == 2
    assert s["memo"]["exclusive_wall_ms"] == 3 and s["network"]["exclusive_wall_ms"] == 4
    assert sum(r["exclusive_wall_ms"] for r in s.values()) == 11
    assert sum(r["exclusive_cpu_ms"] for r in s.values()) == 5.5


def test_withdrawal_stops_the_bank_on_crossing_and_reset_forgets_evidence(monkeypatch):
    from clipr_net.decision import CUBE, action
    from clipr_net.policies import Bank, Policy

    guard = Policy("guard")
    scores = np.full((4, 64), 0.2)
    x = np.tile(CUBE, (4, 2))
    y = np.zeros_like(x)
    y[1] = 1
    d = action(scores)
    guard.previous = (d, np.full(64, 1))
    guard.bank.memory["stale"] = True
    with monkeypatch.context() as patch:
        patch.setattr(Bank, "apply", lambda *args: pytest.fail("withdrawn path still ran"))
        for tick in (2, 3):
            table, meta = guard.table(scores, x, y, tick)
            assert np.array_equal(table, d) and meta["withdrawn"]
            assert meta["requests"] == meta["calls"] == meta["hits"] == meta["storage"] == 0
            assert not guard.bank.memory and guard.previous is None
    for invalid in ("initial", " ", None):
        with pytest.raises(ContractError):
            guard.reset_guard(scope=invalid)
    guard.reset_guard(scope="new")
    assert guard.mass == guard.total == 0 and guard.previous is None
    table, meta = guard.table(scores, x, y, 4)
    assert not meta["withdrawn"] and meta["scope"] == "new"
    table[:] = 4
    assert not np.array_equal(table, guard.previous[1])
    with pytest.raises(ContractError):
        guard.reset_guard(scope="unnecessary")
