"""Regressions for the observation boundary and single-writer recovery."""

import os
from fractions import Fraction

import numpy as np
import pytest

from clipr_net.contract import (
    Choice,
    ContractError,
    LeakError,
    StreamContract,
    TapeEnvironment,
    leak_check,
    run_stream,
)
from clipr_net.ledger import Ledger, LedgerCorrupt, Receipt


def tape():
    return TapeEnvironment(
        StreamContract(2, 0, (1,)), np.array([[0], [1]], dtype=np.float32),
        [0.1, 0.2], np.ones((2, 2)), np.array([[1, 0], [1, 1]], dtype=bool),
    )


class Controller:
    def act(self, tick, context, legal):
        assert context.base is None and legal.base is None
        assert context.flags.owndata and legal.flags.owndata
        return Choice(0)

    def digest(self):
        return ""

    def observe(self, feedback):
        pass


@pytest.mark.parametrize("custom", [True, False])
def test_mask_and_context_isolation(custom):
    env = tape()
    context, legal = env.context(0)
    assert context.base is legal.base is None
    if custom:
        # Even if a custom environment returns views, the driver must isolate them.
        env.context = lambda t: (env._contexts[t], env._legal[t])

    class Mutate(Controller):
        def act(self, tick, context, legal):
            super().act(tick, context, legal)
            context.fill(1)
            legal.fill(True)
            return Choice(1)

    with pytest.raises(ContractError, match="illegal action"):
        run_stream(env, Mutate(), 1)
    assert env._next == 0
    assert env._contexts[0, 0] == 0 and not env._legal[0, 1]
    with pytest.raises(ContractError, match="illegal action"):
        env.read(0, 1)
    assert run_stream(env, Controller(), 2).hits() == 2


@pytest.mark.parametrize("field", ["context", "legal", "current"])
def test_detects_side_channel_even_for_a_single_future_row(field):
    holder = {}

    def make():
        holder["env"] = tape()
        return holder["env"]

    class Leak(Controller):
        def act(self, tick, context, legal):
            env = holder["env"]
            values = dict(context=env._contexts[1:].sum(), legal=env._legal[1:].sum(), current=env._uniform[tick])
            return Choice(0, key=str(values[field]))

    with pytest.raises(LeakError, match="key"):
        leak_check(make, Leak, 1, [0])
    assert leak_check(make, Controller, 1, [0])[0] > 0


@pytest.mark.parametrize("u,p", [
    ([np.nan], [[0.1]]), ([0.0], [[np.nan]]), ([[0.1]], [[0.2]]),
    ([0.0], [[np.inf]]), ([np.inf], [[1.0]]),
])
def test_invalid_tape_never_produces_a_bit(u, p):
    with pytest.raises(ContractError):
        TapeEnvironment(StreamContract(1, 1, (1,)), np.zeros((1, 1), dtype=np.float32), u, p)


def test_bad_key_consumes_no_issue_and_close_is_terminal(tmp_path):
    path = tmp_path / "log"
    ledger = Ledger("test", 1, journal=path)
    before = path.read_bytes(), ledger.state()
    for key in (b"cache-key", [0], object()):
        with pytest.raises(ContractError, match="key"):
            ledger.issue(0, 0, key=key)
        assert (path.read_bytes(), ledger.state()) == before
    receipt = ledger.issue(1, 0, key="valid")
    assert receipt.issue == 0
    ledger.close()
    ledger.close()
    for command in (lambda: ledger.resolve(receipt, 1, 1), lambda: ledger.issue(2, 0),
                    ledger.compact, lambda: ledger.reset(2), lambda: ledger.sweep(3)):
        with pytest.raises(RuntimeError, match="closed"):
            command()
    recovered = Ledger.recover(path)
    assert recovered.state() == ledger.state()
    assert recovered.resolve(receipt, 1, 1)[0] == "applied"
    recovered.close()


def test_short_write_occurs_before_apply_and_forces_recovery(tmp_path, monkeypatch):
    path = tmp_path / "log"
    ledger = Ledger("test", 1, journal=path)
    receipt = ledger.issue(1, 0)
    before = ledger.state(), ledger._lines, ledger._chain
    write = ledger._file.write
    monkeypatch.setattr(ledger._file, "write", lambda line: write(line[:10]))
    with pytest.raises(OSError, match="short"):
        ledger.resolve(receipt, 1, 1)
    assert (ledger.state(), ledger._lines, ledger._chain) == before
    with pytest.raises(RuntimeError, match="recover"):
        ledger.issue(2, 0)
    ledger.close()
    recovered = Ledger.recover(path)
    assert recovered.torn == 1 and recovered.state() == before[0]
    assert recovered.resolve(receipt, 1, 1)[0] == "applied"
    recovered.close()


def fail(*args):
    raise OSError("simulated IO error")


def test_flush_before_sync_failure_may_have_committed(tmp_path, monkeypatch):
    path = tmp_path / "log"
    ledger = Ledger("test", 1, journal=path, sync=True)
    receipt = ledger.issue(1, 0)
    with monkeypatch.context() as m:
        m.setattr(os, "fsync", fail)
        with pytest.raises(OSError, match="simulated"):
            ledger.resolve(receipt, 1, 1)
    assert ledger.counts["applied"] == 0
    with pytest.raises(RuntimeError, match="recover"):
        ledger.resolve(receipt, 1, 1)
    ledger.close()
    recovered = Ledger.recover(path)
    assert recovered.resolve(receipt, 1, 1) == ("closed", None)
    assert recovered.counts["applied"] == 1
    recovered.close()


def test_compaction_io_failure_leaves_original_recoverable(tmp_path, monkeypatch):
    path = tmp_path / "log"
    ledger = Ledger("test", 1, journal=path)
    receipt = ledger.issue(1, 0)
    with monkeypatch.context() as m:
        m.setattr(os, "replace", fail)
        with pytest.raises(OSError, match="simulated"):
            ledger.compact()
    assert list(tmp_path.iterdir()) == [path]
    with pytest.raises(RuntimeError, match="recover"):
        ledger.resolve(receipt, 1, 1)
    ledger.close()
    recovered = Ledger.recover(path)
    assert recovered.state() == ledger.state()
    assert recovered.resolve(receipt, 1, 1)[0] == "applied"
    recovered.close()


def test_unknown_kind_fails_before_fit():
    from clipr_net import sixbit, stream

    with pytest.raises(ContractError, match="kind"):
        stream.run(1, "mxi", blocks=1)
    with pytest.raises(ContractError, match="kind"):
        sixbit.environment(1, "mxi", blocks=1)


@pytest.mark.parametrize("journal", [False, True])
def test_no_numeric_aliases_before_apply_or_journal(tmp_path, journal):
    path = tmp_path / "ledger"
    ledger = Ledger("s", 1, journal=path if journal else None)
    receipt = ledger.issue(np.int64(0), np.int32(0), Fraction(1, 2))
    before = ledger.state(), path.read_bytes() if journal else None
    for bad in (Receipt("s", 0.25, 0.75), Receipt("s", False, 0), Receipt("s", 0, np.bool_(False)),
                Receipt("s", 0, "0"), Receipt("s", -1, 0), Receipt("", 0, 0), Receipt(b"s", 0, 0)):
        with pytest.raises(ContractError):
            ledger.resolve(bad, 1, 0)
        with pytest.raises(ContractError):
            ledger.cancel(bad, 0)
    for value in (-1, False, np.bool_(False), "0", 0.5):
        with pytest.raises(ContractError):
            ledger.issue(value, 0)
        with pytest.raises(ContractError):
            ledger.issue(0, value)
        with pytest.raises(ContractError):
            ledger.resolve(receipt, 1, value)
    assert (ledger.state(), path.read_bytes() if journal else None) == before
    assert ledger.resolve(receipt, 1, 0)[0] == "applied"
    ledger.close()


@pytest.mark.parametrize("journal", [False, True])
def test_weights_finite_before_mutation_and_replay(tmp_path, journal):
    path = tmp_path / "ledger"
    ledger = Ledger("s", 1, journal=path if journal else None)
    before = ledger.state(), path.read_bytes() if journal else None
    for value in (Fraction(1, 10**400), 1e-320, 10**400, np.nan, np.inf, -1, 0, 1.1):
        with pytest.raises(ContractError, match="propensity"):
            ledger.issue(0, 0, value)
    assert (ledger.state(), path.read_bytes() if journal else None) == before
    first = ledger.issue(0, 0, 1e-308)
    assert ledger.resolve(first, 1, 0)[0] == "applied"
    second = ledger.issue(1, 0, 1e-308)
    before = ledger.state(), path.read_bytes() if journal else None
    for bit in (1, 0):
        with pytest.raises(ContractError, match="overflow"):
            ledger.resolve(second, bit, 1)
    assert (ledger.state(), path.read_bytes() if journal else None) == before
    assert ledger.cancel(second, 1) == "withdrawn"
    ledger.close()
    if journal:
        recovered = Ledger.recover(path)
        assert recovered.state() == ledger.state()
        recovered.close()


def test_selected_unreleased_law_is_hidden():
    holder = {}

    def make():
        holder["env"] = TapeEnvironment(
            StreamContract(1, 2, (1,)), np.zeros((2, 1), dtype=np.float32),
            [0.1, 0.2], np.ones((2, 1)),
        )
        return holder["env"]

    class Peek(Controller):
        def act(self, tick, context, legal):
            return Choice(0, key=str(holder["env"]._probability[0, 0]))

    with pytest.raises(LeakError, match="key"):
        leak_check(make, Peek, 2, [0, 1])
    assert leak_check(make, Controller, 2, [0, 1])


@pytest.mark.parametrize("compact", [False, True])
def test_complete_last_record_damage_is_not_a_torn_append(tmp_path, compact):
    path = tmp_path / "ledger"
    ledger = Ledger("s", 1, journal=path)
    receipt = ledger.issue(0, 0)
    assert ledger.resolve(receipt, 1, 0)[0] == "applied"
    if compact:
        ledger.compact()
    ledger.close()
    raw = path.read_bytes()
    damaged = bytearray(raw)
    damaged[raw.rindex(b'"h":"') + 5] ^= 1
    path.write_bytes(damaged)
    with pytest.raises(LedgerCorrupt):
        Ledger.recover(path)
    assert path.read_bytes() == damaged


def test_required_snapshot_cannot_be_truncated_to_an_empty_ledger(tmp_path):
    path = tmp_path / "ledger"
    ledger = Ledger("s", 1, journal=path)
    ledger.issue(0, 0)
    ledger.compact()
    ledger.close()
    raw = path.read_bytes()
    for partial in (raw[:raw.index(b"\n") + 1], raw[:-1]):
        path.write_bytes(partial)
        with pytest.raises(LedgerCorrupt, match="snapshot"):
            Ledger.recover(path)
        assert path.read_bytes() == partial
    path.write_bytes(raw)
    recovered = Ledger.recover(path)
    assert ledger.state() == recovered.state()
    recovered.close()
