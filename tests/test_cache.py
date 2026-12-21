"""P4. Exact memoization versus licensed reuse of earlier decisions."""

import numpy as np
import pytest
import torch

from clipr_net.cache import CacheCorrupt, ExactMemo, TransferReuse, state_key
from clipr_net.contract import ContractError
from clipr_net.gate import MismatchMonitor


def model(version, boards):
    """Deterministic stand-in for a network: output depends on version and input only."""
    scale = sum(version.encode())
    return [np.tanh(b.astype(np.float64) * scale % 7 - 3.5) for b in boards]


def test_memo_changes_no_output_and_pays_only_for_distinct_misses():
    rng = np.random.default_rng(0)
    memo, sizes = ExactMemo(capacity=4096), []
    pool = rng.integers(0, 3, (60, 3, 3)).astype(np.int8)
    for step in range(200):
        version = "m1" if step < 120 else "m2"
        boards = pool[rng.integers(0, 60, int(rng.integers(1, 12)))]

        def compute(rows):
            sizes.append(len(rows))
            return model(version, boards[rows])

        got = memo.evaluate(version, [state_key(b) for b in boards], compute)
        want = model(version, boards)
        assert all(np.array_equal(g, w) for g, w in zip(got, want))
    s = memo.stats
    assert s["computed"] == sum(sizes) == 120 == len(memo)  # 60 boards under two versions
    assert s["requests"] > s["unique"] > s["computed"] and s["hits"] == s["unique"] - s["computed"]
    assert not got[0].flags.writeable
    memo.drop("m1")
    assert len(memo) == 60
    assert memo.evaluate("m2", [state_key(pool[0])], lambda rows: pytest.fail("stored"))[0] is not None


def test_keys_separate_layout_version_and_legal_set():
    a = np.arange(6, dtype=np.int8)
    keys = {state_key(a), state_key(a.reshape(2, 3)), state_key(a.astype(np.int16)),
            state_key(a, np.array([True, False])), state_key(a, np.array([False, True])),
            state_key(a.tobytes()), state_key("x", 1), state_key("x1")}
    assert len(keys) == 8
    assert state_key(torch.arange(6, dtype=torch.int8)) == state_key(a)
    with pytest.raises(ContractError):
        state_key(1.5)
    memo = ExactMemo()
    with pytest.raises(ContractError):
        memo.evaluate("m", ["not bytes"], lambda rows: [0])
    with pytest.raises(ContractError):
        memo.evaluate("", [b"k"], lambda rows: [0])
    with pytest.raises(ContractError):
        memo.evaluate("m", [b"k"], lambda rows: [])


def test_a_digest_collision_is_a_miss_and_never_a_wrong_answer():
    rng = np.random.default_rng(1)
    memo = ExactMemo(digest=lambda key: key[-1:])  # at most 256 slots for thousands of inputs
    for _ in range(300):
        boards = rng.integers(0, 50, (8, 4)).astype(np.int16)
        got = memo.evaluate("m", [state_key(b) for b in boards], lambda rows: model("m", boards[rows]))
        assert all(np.array_equal(g, w) for g, w in zip(got, model("m", boards)))
    assert memo.stats["collisions"] > 1000 and len(memo) <= 256


def test_bounded_size_and_detection_of_a_damaged_entry():
    memo = ExactMemo(capacity=16, verify=1.0)
    boards = np.arange(64, dtype=np.int8).reshape(64, 1)
    for b in boards:
        memo.evaluate("m", [state_key(b)], lambda rows: model("m", [b]))
    assert len(memo) == 16 and memo.stats["evictions"] == 48
    last = state_key(boards[-1])
    assert np.array_equal(memo.evaluate("m", [last], lambda rows: model("m", [boards[-1]]))[0],
                          model("m", [boards[-1]])[0])
    assert memo.stats["verified"] == 1
    slot = next(reversed(memo._data))
    memo._data[slot] = (memo._data[slot][0], np.array([123.0]))  # damage the stored output
    with pytest.raises(CacheCorrupt):
        memo.evaluate("m", [last], lambda rows: model("m", [boards[-1]]))
    assert len(memo) == 0


def reuse(tolerance=0.10, **kw):
    return TransferReuse(MismatchMonitor(tolerance), consent=True, **kw)


def test_without_consent_nothing_crosses_a_model_version():
    store, calls = TransferReuse(), []
    paid = lambda: calls.append(1) or len(calls)
    assert store.decide("k", 1, "m1", paid, 5) == (1, "paid")
    assert store.decide("k", 2, "m1", paid, 5) == (1, "same")
    assert store.decide("k", 3, "m2", paid, 5) == (2, "paid")  # live entry of m1 is not served
    assert store.stats["blocked"] == 1 and store.calls() == 2
    with pytest.raises(ContractError):
        TransferReuse(consent=True)


def test_lease_is_inclusive_is_not_extended_and_a_returning_key_is_recomputed():
    store, n = TransferReuse(), [0]

    def paid():
        n[0] += 1
        return n[0]

    assert store.decide("k", 10, "m", paid, 3) == (1, "paid")
    assert [store.decide("k", t, "m", paid, 3)[1] for t in (11, 12, 13)] == ["same"] * 3
    assert store.decide("k", 14, "m", paid, 3) == (2, "paid")  # issued at 10, usable through 13
    assert store.stats["expired"] == 1
    assert store.decide("k", 40, "m", paid, lambda d: d) == (3, "paid")  # long unobserved
    assert store.decide("k", 43, "m", paid, 0)[1] == "same" and store.decide("k", 44, "m", paid, 0)[1] == "paid"
    assert store.sweep(100) == 1 and len(store) == 0


def test_licence_is_earned_on_hits_used_and_withdrawn_on_a_reversal():
    store = reuse(audit_rate=0.2, seed=3)
    truth = {"sign": 1}
    hows = []
    for t in range(1, 1201):
        if t == 801:
            truth["sign"] = -1  # every stored decision is now the wrong one
        key = f"k{t % 40}"
        decision, how = store.decide(key, t, f"m{t}", lambda: truth["sign"], 10**6)
        hows.append(how)
        assert how != "transfer" or t > 150
        if how != "transfer":
            assert decision == truth["sign"]
    s = store.stats
    # probation audits every hit, a licence transfers most of them, the alarm ends it
    assert hows[:40] == ["paid"] * 40 and set(hows[40:190]) == {"audit"}
    assert hows[190] in ("transfer", "audit") and s["transfer"] > 400
    licensed = hows[190:800]
    assert 0.1 < licensed.count("audit") / len(licensed) < 0.3
    withdrawn = hows.index("paid", 800)
    stale = [h for h in hows[800:withdrawn]]
    assert stale.count("audit") == store.monitor.alarm == 7 and store.monitor.state == "withdrawn"
    assert set(hows[withdrawn:]) == {"paid"} and s["blocked"] == 1200 - withdrawn
    assert s["mismatch"] == 7 and store.calls() == s["paid"] + s["audit"]
    assert store.monitor.n == s["audit"]


def test_measured_mismatch_is_that_of_the_selected_hits():
    rng = np.random.default_rng(5)
    store = reuse(tolerance=0.10, audit_rate=1.0)
    wrong = 0
    for t in range(1, 3001):
        key = f"k{t % 50}"
        flip = rng.random() < 0.12  # a refit changes 12 % of the decisions on requested keys
        before = store._data.get(key)
        fresh = (1 - before[0]) if (before is not None and flip) else (before[0] if before else 0)
        _, how = store.decide(key, t, f"m{t}", lambda: fresh, 10**6)
        wrong += how == "audit" and flip
    m, s = store.monitor, store.stats
    # every audited hit is counted once, and the licence is refused before any transfer
    assert m.mismatches == wrong == s["mismatch"] and m.n == s["audit"]
    assert m.state == "withdrawn" and s["transfer"] == 0
    assert s["audit"] + s["blocked"] == 2950 and s["paid"] == 50 + s["blocked"]
    assert m.mismatches / m.n > 0.10


def test_six_bit_bank_drops_a_relation_at_a_low_information_change_and_on_return():
    from clipr_net import reuse as six
    from clipr_net.decision import CUBE, action

    x = np.tile(CUBE, (4, 2))
    y = np.zeros_like(x)
    y[0] = x[0] % 2 == 0
    scores = np.full((4, 64), 0.2)
    scores[0, ::2] = 0.86
    scores[0, 0] = 0.3  # the direct decision misses context 0, so the gate has one request
    bank = six.Bank()
    table, first, _ = bank.apply(scores, x, y, 1, "reuse")
    assert first["calls"] == 1 and first["h"] == 2 and table[0] == 1
    # the relation gives way to fair coins: nothing is eligible, so nothing stored is used
    noise = np.random.default_rng(6).integers(0, 2, x.shape)
    table, gone, ask = bank.apply(scores, x, noise, 2, "reuse")
    assert gone["active"] == gone["requests"] == gone["hits"] == gone["calls"] == 0
    assert not ask.any() and np.array_equal(table, action(scores))
    # it returns inside the lease: the stored judgment is used once more, then it expires
    table, back, _ = bank.apply(scores, x, y, 3, "reuse")
    assert back["hits"] == 1 and back["calls"] == 0 and table[0] == 1
    late = bank.apply(scores, x, y, 4, "reuse")[1]
    assert late["hits"] == 0 and late["calls"] == 1


def test_new_version_can_require_a_new_licence():
    store = reuse(audit_rate=0.5, relicense="version")
    for t in range(1, 400):
        store.decide(f"k{t % 20}", t, "m2" if t > 20 else "m1", lambda: 1, 10**6)
    assert store.monitor.epoch == 1 and store.stats["audit"] == 20 and store.stats["same"] == 359
    for t in range(400, 800):  # one refit per request: every hit crosses a version
        store.decide(f"k{t % 20}", t, f"v{t}", lambda: 1, 10**6)
    assert store.monitor.epoch == 401 and store.stats["transfer"] == 0
    assert store.monitor.state == "probation" and store.stats["audit"] == 420
