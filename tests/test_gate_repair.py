"""Regression cases for exact recall, pre-call evidence, withdrawal and charging."""

from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
import torch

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


def test_backward_validates_payoff_kernels_and_decimal():
    from decimal import Decimal

    # Valid exact rational and near-1 float rows (within 1e-12 tolerance).
    vals = gate.backward(iter([iter([[Fraction(1, 3), Fraction(2, 3)], [True, False]])]), iter([0, Fraction(3, 2)]))
    assert vals[0] == [Fraction(1, 1), Fraction(0, 1)]
    assert gate.transport_radius([Fraction(1, 4), Fraction(1, 2)], vals) == Fraction(1, 1)
    ok_float = gate.backward([[[0.5 + 1e-13, 0.5], [1.0, 0.0]]], [0.0, 2.0])
    assert abs(ok_float[0][0] - (1.0)) <= 1e-12

    bad_cases = [
        ([[[1.0]]], []),                                      # empty payoff
        ([], [1.0]),                                          # empty kernels OK (just payoff)
        ([[]], [1.0]),                                        # empty kernel
        ([[[1.0]]], [1.0, 2.0]),                              # short row (would zip-truncate)
        ([[[0.5, 0.5, 0.0]]], [1.0, 2.0]),                    # long row
        ([[[1.2, -0.2]]], [1.0, 2.0]),                        # negative entry
        ([[[float("nan"), 1.0]]], [1.0, 2.0]),                # NaN kernel entry
        ([[[float("inf"), 0.0]]], [1.0, 2.0]),                # inf kernel entry
        ([[[15, 0], [1, 2]]], [1, 2]),                        # non-stochastic integer row
        ([[[Fraction(99, 100), Fraction(0, 1)]]], [1, 2]),    # exact sum != 1
        ([[[0.5 + 1e-10, 0.5]]], [0.0, 1.0]),                 # float sum outside 1e-12
        ([[[np.int64(2**62), np.int64(2**62)]]], [1, 2]),     # numpy int64 overflow sum
        ([[[Decimal("0.5"), Decimal("0.5")]]], [Decimal("1"), Decimal("2")]),  # Decimal rejected
        ([[[1.0, 0.0]]], [Decimal("1"), Decimal("2")]),       # Decimal payoff rejected
        ([[[1 + 0j, 0 + 0j]]], [1.0, 2.0]),                   # complex rejected
        ([[[1.0, 0.0]]], [float("nan"), 2.0]),                # NaN payoff
        ([[[1.0, 0.0]]], [float("inf"), 2.0]),                # inf payoff
        ([[[1.0, 0.0]]], ["1", 2.0]),                         # str payoff
        ([[[None, 1.0]]], [1.0, 2.0]),                        # None kernel entry
    ]
    for kernels, payoff in bad_cases:
        if not kernels:
            assert gate.backward(kernels, payoff) == [payoff]
            continue
        with pytest.raises(ContractError):
            gate.backward(kernels, payoff)


def test_gate_edge_inputs_nan_and_overflow():
    from decimal import Decimal
    from clipr_net import decision

    # Repeated identical NaN object must still be rejected in pregate / information_value.
    for nan in (float("nan"), np.nan, Decimal("NaN")):
        with pytest.raises(ContractError):
            gate.pregate([1, -1], [nan, nan])
        with pytest.raises(ContractError):
            gate.information_value([1, -1], [nan, nan], [0, 1])
        with pytest.raises(ContractError):
            gate.information_value([1, -1], [0, 0], [nan, nan])

    for bad_n in (float("nan"), float("inf"), 10**400):
        with pytest.raises(ContractError):
            gate.hoeffding_radius(bad_n, 1)
    for bad_t in (float("nan"), float("inf"), 10**400, 10**308):
        with pytest.raises(ContractError):
            gate.hoeffding_radius(10, bad_t, alpha=0.05)

    for g, p, temp in ((10**400, 0, 1.0), (10**400, 10**400, 1.0)):
        with pytest.raises(ContractError):
            gate.call_probability(g, p, temp)

    for bad_n in (float("nan"), float("inf")):
        with pytest.raises(ValueError):
            decision.radius(0.5, bad_n)


def test_exact_memo_nan_and_complex_partwise_equality():
    import torch
    from clipr_net.cache import CacheCorrupt

    assert "version" in ExactMemo.__doc__ and "drop" in ExactMemo.__doc__
    assert "verification" in ExactMemo.evaluate.__doc__

    positive = [
        float("nan"),
        np.float64("nan"),
        np.array([np.nan, 1.0]),
        torch.tensor([float("nan"), 1.0]),
        complex(float("nan"), 1.0),
        np.complex128(complex(float("nan"), 1.0)),
        np.array([complex(np.nan, 1.0)], dtype=np.complex64),
        np.array([complex(np.nan, 1.0)], dtype=np.complex128),
        torch.tensor([complex(float("nan"), 1.0)], dtype=torch.complex64),
        torch.tensor([complex(float("nan"), 1.0)], dtype=torch.complex128),
        torch.tensor([complex(float("nan"), 1.0)], dtype=torch.complex64).conj(),
    ]
    for idx, val in enumerate(positive):
        memo = ExactMemo(verify=1.0)
        key = f"k{idx}".encode()
        memo.evaluate("v", [key], lambda rows, v=val: [v])
        out = memo.evaluate("v", [key], lambda rows, v=val: [v])
        assert len(out) == 1 and memo.stats["verified"] == 1

    # Complex NaN must match part by part: real-NaN != imag-NaN.
    negative = [
        (complex(float("nan"), 1.0), complex(1.0, float("nan"))),
        (np.complex128(complex(float("nan"), 1.0)), np.complex128(complex(1.0, float("nan")))),
        (np.array([complex(np.nan, 1.0)], dtype=np.complex64), np.array([complex(1.0, np.nan)], dtype=np.complex64)),
        (np.array([complex(np.nan, 1.0)], dtype=np.complex128), np.array([complex(1.0, np.nan)], dtype=np.complex128)),
        (torch.tensor([complex(float("nan"), 1.0)], dtype=torch.complex64),
         torch.tensor([complex(1.0, float("nan"))], dtype=torch.complex64)),
        (torch.tensor([complex(float("nan"), 1.0)], dtype=torch.complex128),
         torch.tensor([complex(1.0, float("nan"))], dtype=torch.complex128)),
    ]
    for first, second in negative:
        memo = ExactMemo(verify=1.0)
        memo.evaluate("v", [b"k"], lambda rows, v=first: [v])
        with pytest.raises(CacheCorrupt):
            memo.evaluate("v", [b"k"], lambda rows, v=second: [v])
        assert len(memo) == 0


def test_state_key_wraps_conversion_and_encoding_errors():
    import torch

    class _BrokenDetach:
        def detach(self):
            raise RuntimeError("detach failed")

    bad_inputs = [
        torch.zeros(2, dtype=torch.bfloat16),
        torch.tensor([1 + 2j], dtype=torch.complex64).conj(),
        torch.sparse_coo_tensor([[0]], [1.0], (2,)),
        torch.zeros(2, device="meta"),
        _BrokenDetach(),
        "\ud800",
    ]
    for item in bad_inputs:
        with pytest.raises(ContractError) as exc:
            state_key(item)
        assert exc.value.__cause__ is not None

    # Existing valid encoding stays byte-identical.
    arr = np.arange(3, dtype=np.int8)
    expected = state_key(arr)
    assert state_key(torch.arange(3, dtype=torch.int8)) == expected


def test_exact_memo_env_normalization_binding_and_slots():
    import torch

    for bad_dev in (True, 0, "", " cpu", "CPU", "CUDA:0", "bogus:9"):
        with pytest.raises(ContractError):
            ExactMemo(device=bad_dev)
    for bad_dt in ("", "   ", True, 123, 1.5):
        with pytest.raises(ContractError):
            ExactMemo(dtype=bad_dt)
    for bad_prec in ("", "   ", True, 123):
        with pytest.raises(ContractError):
            ExactMemo(precision=bad_prec)

    # Unbound mode: untagged uses legacy 2-tuple slot; tagged environments are disjoint.
    memo = ExactMemo()
    memo.evaluate("v1", [b"k"], lambda rows: [1])
    assert ("v1", b"k") in memo._data
    assert memo.evaluate("v1", [b"k"], lambda rows: [2], dtype="float32") == [2]
    assert memo.evaluate("v1", [b"k"], lambda rows: [3], dtype=torch.float64) == [3]
    assert memo.evaluate("v1", [b"k"], lambda rows: [4], precision="conv=ieee|matmul=ieee") == [4]
    assert memo.evaluate("v1", [b"k"], lambda rows: [5], device="cuda") == [5]
    assert memo.evaluate("v1", [b"k"], lambda rows: [6], device="cuda:0") == [5]
    assert len(memo) == 5
    memo.drop("v1")
    assert len(memo) == 0

    # Bound mode: omitted inherits, conflict raises ContractError.
    bound = ExactMemo(device="cpu", dtype=np.dtype("float32"))
    assert bound.evaluate("v1", [b"k"], lambda rows: [torch.zeros(1)])[0].item() == 0
    assert bound.evaluate("v1", [b"k"], lambda rows: pytest.fail("hit"), device="cpu", dtype="float32")[0].item() == 0
    with pytest.raises(ContractError):
        bound.evaluate("v1", [b"k"], lambda rows: [0], device="meta")
    with pytest.raises(ContractError):
        bound.evaluate("v1", [b"k"], lambda rows: [0], dtype="float64")
    with pytest.raises(ContractError):
        bound.evaluate("v1", [b"k"], lambda rows: [0], precision="ieee")
    with pytest.raises(ContractError):
        bound.evaluate("v1", [b"m"], lambda rows: [torch.zeros(1, device="meta")])
    assert ("v1", ("cpu", "float32", None), b"m") not in bound._data

    # CUDA alias canonicalization does not fail on PyTorch 2.11 mixed precision API.
    cuda_bound = ExactMemo(device="cuda")
    assert cuda_bound._env[0] == "cuda:0" and cuda_bound._env[2].startswith("conv=")
    with pytest.raises(ContractError):
        cuda_bound.evaluate("v1", [b"k"], lambda rows: [0], device="cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cache_and_transfer_cross_device_cuda():
    import torch
    from clipr_net.cache import CacheCorrupt, _same
    from clipr_net.gate import MismatchMonitor

    cpu_t = torch.tensor([1.0, 2.0])
    cuda_t = cpu_t.cuda()
    assert _same(cpu_t, cuda_t) is False
    assert _same({"x": [cpu_t]}, {"x": [cuda_t]}) is False

    memo = ExactMemo(verify=1.0)
    memo.evaluate("v1", [b"k"], lambda rows: [cpu_t])
    with pytest.raises(CacheCorrupt):
        memo.evaluate("v1", [b"k"], lambda rows: [cuda_t])
    assert len(memo) == 0

    bound = ExactMemo(device="cpu")
    with pytest.raises(ContractError):
        bound.evaluate("v1", [b"k"], lambda rows: [cuda_t])
    assert len(bound) == 0

    mon = MismatchMonitor(0.1)
    store = TransferReuse(mon, consent=True, relicense="version", audit_rate=1.0)
    assert store.decide("k", 1, "v1", lambda: cpu_t, 5)[1] == "paid"
    _, how = store.decide("k", 2, "v2", lambda: cuda_t, 5)
    assert how == "audit"
    assert store.stats["paid"] == 1 and store.stats["audit"] == 1 and store.stats["mismatch"] == 1
    assert mon.epoch == 1 and mon.n == 1 and mon.mismatches == 1


def test_transfer_reuse_decide_is_transactional():
    from clipr_net.gate import MismatchMonitor

    mon = MismatchMonitor(0.1, window=2, alarm=1)
    store = TransferReuse(mon, consent=True, relicense="version", audit_rate=1.0)
    assert store.decide("k1", 1, "v1", lambda: 10, 10)[1] == "paid"
    assert store.decide("k_exp", 1, "v1", lambda: 20, 0)[1] == "paid"
    # Force withdrawn state under v1.
    assert store.decide("k1", 2, "v0", lambda: 99, 10)[1] == "audit"
    assert mon.state == "withdrawn"
    snap_epoch, snap_n, snap_stats, snap_keys = mon.epoch, mon.n, dict(store.stats), list(store._data.keys())

    # Failing compute() on v2 must leave version, monitor, expired entry, and stats intact.
    with pytest.raises(RuntimeError, match="boom"):
        store.decide("k_exp", 3, "v2", lambda: (_ for _ in ()).throw(RuntimeError("boom")), 10)
    assert store._version == "v0"
    assert mon.state == "withdrawn" and mon.epoch == snap_epoch and mon.n == snap_n
    assert store.stats == snap_stats and list(store._data.keys()) == snap_keys

    # Failing lifetime() on v2 must also roll back nothing (commit never happened).
    with pytest.raises(ContractError):
        store.decide("k1", 3, "v2", lambda: 10, lambda _: -1)
    assert store._version == "v0"
    assert mon.state == "withdrawn" and mon.epoch == snap_epoch and mon.n == snap_n
    assert store.stats == snap_stats and list(store._data.keys()) == snap_keys

    # Succeeding v2 audits under a fresh probation epoch (not blocked by v0 withdrawal).
    _, how = store.decide("k1", 3, "v2", lambda: 99, 10)
    assert how == "audit"
    assert store._version == "v2"
    assert mon.epoch == snap_epoch + 1 and mon.n == 1 and mon.mismatches == 0 and mon.state == "probation"
    assert store.stats["blocked"] == snap_stats["blocked"]
    assert store.stats["audit"] == snap_stats["audit"] + 1


def test_decision_action_float64_tie_rule_and_docs():
    from clipr_net import decision

    assert "float64" in decision.action.__doc__
    assert "unchecked" in decision.recover.__doc__.lower()
    assert not decision.action(np.full((4, 64), 0.6, dtype=np.float64)).any()
    assert decision.action(np.full((4, 64), 0.6, dtype=np.float32)).all()


def test_bank_apply_rejects_future_entry_and_is_atomic(monkeypatch):
    from clipr_net import reuse
    from clipr_net.decision import CUBE

    assert "non-decreasing" in reuse.Bank.apply.__doc__
    x = np.tile(CUBE, (4, 2))
    y0 = np.zeros_like(x)
    y0[0] = x[0] % 2 == 0
    pred = np.full((4, 64), 0.2)
    pred[0, ::2] = 0.86
    pred[0, 0] = 0.3

    # Future entry created at tick 5 with expiry 8 must not serve tick 2.
    bank = reuse.Bank()
    assert bank.apply(pred, x, y0, 5, "reuse")[1]["calls"] == 1
    stat_past = bank.apply(pred, x, y0, 2, "reuse")[1]
    assert stat_past["hits"] == 0 and stat_past["calls"] == 1

    # Atomicity on 2nd paid call (R1 construction: 2 requests, 2 calls).
    # Tick 1 populates arm 0 (and previous); tick 4 triggers 2 misses (arm 0 expired/recomputed, arm 1 new).
    y1 = y0.copy()
    y1[1] = ((x[1] >> 1) & 1) == 1
    pred1 = pred.copy()
    pred1[1] = 0.2
    for mode in ("reuse", "ttl", "fresh"):
        b = reuse.Bank()
        _, s1, _ = b.apply(pred1, x, y0, 1, mode)
        assert s1["calls"] == 1
        prev_before = b.previous.copy()
        seen_before, matches_before, mem_before = b.seen, b.matches, dict(b.memory)

        seen_calls = [0]
        orig_cond = reuse.conditional

        def fail_second(s, mask, value):
            seen_calls[0] += 1
            if seen_calls[0] == 2:
                raise RuntimeError("injected")
            return orig_cond(s, mask, value)

        monkeypatch.setattr(reuse, "conditional", fail_second)
        with pytest.raises(RuntimeError, match="injected"):
            b.apply(pred1, x, y1, 5, mode)
        assert seen_calls[0] == 2
        assert np.array_equal(b.previous, prev_before)
        assert b.seen == seen_before and b.matches == matches_before
        assert b.memory == mem_before
        monkeypatch.setattr(reuse, "conditional", orig_cond)
