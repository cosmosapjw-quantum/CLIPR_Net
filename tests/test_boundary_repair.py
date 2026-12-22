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


# ------------------------------------------------------------------ R02 (DAG-20261222)
# Regressions for the confirmed audit findings D1-01 .. D2-11. A test_r02_<finding>_* case fails on 1731862 and
# passes after the repair; a test_r02_guard_* case passes on both. Only names that exist at 1731862 are imported.

import gc  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import stat  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import weakref  # noqa: E402
from decimal import Decimal  # noqa: E402
from pathlib import Path  # noqa: E402

import clipr_net  # noqa: E402
from clipr_net import sixbit  # noqa: E402
from clipr_net.contract import StreamLog  # noqa: E402
from clipr_net.ledger import COUNTERS  # noqa: E402
from clipr_net.world import T  # noqa: E402

_HEADER = dict(op="open", scope="s", lifetime=1, capacity=8, format=1)
_R02_N = 120
_R02_RULES = {
    "parity": lambda nxt: int((nxt > 0).sum()) % 2,
    "abs_sum": lambda nxt: int(abs(float(nxt.sum())) > 2),
    "product": lambda nxt: int(nxt[0] * nxt[1] > 0),
}


def _forge(path, events):
    """Write a journal whose hash chain is valid, whatever the events say."""
    chain, lines = "", []
    for k, event in enumerate(events, 1):
        body = json.dumps(event, sort_keys=True, separators=(",", ":"))
        chain = hashlib.sha256(f"{chain}|{k}|{body}".encode()).hexdigest()
        lines.append(f'{{"n":{k},"h":"{chain}","e":{body}}}\n')
    Path(path).write_bytes("".join(lines).encode())


def _snapshot(**changes):
    state = dict(scope="s", generation=0, next=0, floor=0, open={}, closed={},
                 counts=dict.fromkeys(COUNTERS, 0), stats={})
    state.update(changes)
    return dict(op="snapshot", state=state, prior="")


def _counts(**changes):
    return {**dict.fromkeys(COUNTERS, 0), **changes}


def _child(script, *args, optimize=False):
    """Run ``script`` in a fresh interpreter on the source tree under test and return its stdout."""
    root = Path(clipr_net.__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(root), PYTHONDONTWRITEBYTECODE="1")
    command = [sys.executable, *(["-O"] if optimize else []), "-c", script, *args]
    proc = subprocess.run(command, capture_output=True, text=True, env=env, timeout=600)
    if proc.returncode or proc.stderr:
        print(proc.stderr)  # shown by pytest when the assertion on stdout fails
    return proc.stdout


def _r02_context_tape():
    contexts = np.random.default_rng(5).choice([-1.0, 1.0], (_R02_N, 6)).astype(np.float32)
    uniform = np.random.default_rng(1).random(_R02_N)
    return TapeEnvironment(StreamContract(2, 3, (6,)), contexts, uniform, np.full((_R02_N, 2), 0.5))


def _r02_legal_tape():
    legal = np.zeros((_R02_N, 2), dtype=bool)
    legal[np.arange(_R02_N), np.arange(_R02_N) % 2] = True
    uniform = np.random.default_rng(1).random(_R02_N)
    return TapeEnvironment(StreamContract(2, 3, (1,)), np.zeros((_R02_N, 1), dtype=np.float32), uniform,
                           np.full((_R02_N, 2), 0.5), legal)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("rule", list(_R02_RULES))
def test_r02_d1_01_complement_invariant_context_leak_is_detected(rule, seed):
    holder = {}

    def make():
        holder["env"] = _r02_context_tape()
        return holder["env"]

    class Leak(Controller):
        def act(self, tick, context, legal):
            env = holder["env"]
            nxt = env._contexts[tick + 1] if tick + 1 < len(env) else context
            return Choice(_R02_RULES[rule](nxt) % 2)

    with pytest.raises(LeakError):
        leak_check(make, Leak, _R02_N, range(_R02_N - 1), seed=seed)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_r02_d1_01_complement_invariant_legal_leak_is_detected(seed):
    holder = {}

    def make():
        holder["env"] = _r02_legal_tape()
        return holder["env"]

    class Leak(Controller):
        def act(self, tick, context, legal):
            env = holder["env"]
            key = str(int(env._legal[tick + 1].sum())) if tick + 1 < len(env) else "end"
            return Choice(int(np.flatnonzero(legal)[0]), key=key)

    with pytest.raises(LeakError, match="key"):
        leak_check(make, Leak, _R02_N, range(_R02_N - 1), seed=seed)


class _R02Honest(Controller):
    """Acts on the parity of its own context within its legal set; its state is the released feedback."""

    def __init__(self):
        self.seen = []

    def act(self, tick, context, legal):
        options = np.flatnonzero(legal)
        return Choice(int(options[int((context > 0).sum()) % len(options)]))

    def observe(self, feedback):
        self.seen.append((feedback.issue, feedback.action, feedback.bit))

    def digest(self):
        return hashlib.sha256(repr(self.seen).encode()).hexdigest()


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_r02_guard_d1_01_honest_controllers_still_pass(seed):
    for make in (_r02_context_tape, _r02_legal_tape):
        report = leak_check(make, _R02Honest, _R02_N, range(_R02_N), seed=seed)
        assert sorted(report) == list(range(_R02_N)) and all(v > 0 for v in report.values())


def test_r02_d1_03_unit_separator_population_is_refused():
    with pytest.raises(ContractError, match="population"):
        StreamContract(2, 0, (1,)).check_choice(Choice(0, 1.0, "a\x1fb"), np.array([True, True]))

    class Separator(Controller):
        def act(self, tick, context, legal):
            return Choice(0, 1.0, "a\x1fb")

    env = tape()
    with pytest.raises(ContractError, match="population"):
        run_stream(env, Separator(), 1)
    assert env._next == 0
    contract = StreamContract(2, 0, (1,))
    for names in (["a\x1fb", "c"], ["a", "b\x1fc"]):
        log = StreamLog(contract, np.zeros(2, dtype=np.int64), np.ones(2), np.zeros(2, dtype=np.int8), names)
        with pytest.raises(ContractError, match="population"):
            log.decision_hash()


def test_r02_guard_d1_03_hash_of_valid_logs_is_unchanged():
    action = np.array([0, 2, 1], dtype=np.int64)
    propensity = np.array([1.0, 0.25, 0.5])
    names = ["deploy", "probe", "d\u00f6ner"]
    log = StreamLog(StreamContract(3, 1, (1,)), action, propensity, np.zeros(3, dtype=np.int8), names)

    def old(n):
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(action[:n]).tobytes())
        h.update(np.ascontiguousarray(propensity[:n]).tobytes())
        h.update("\x1f".join(names[:n]).encode())
        return h.hexdigest()

    assert log.decision_hash() == old(3)
    assert log.decision_hash(upto=2) == old(2)


_R02_BAD_TABLES = {
    "len128": lambda: np.zeros(128, dtype=np.int64),
    "float_1_9": lambda: np.full(64, 1.9),
    "bool": lambda: np.ones(64, dtype=bool),
    "two_d": lambda: np.zeros((64, 2), dtype=np.int64),
    "scalar": lambda: np.int64(0),
    "five": lambda: np.full(64, 5),
    "minus_one": lambda: np.full(64, -1),
    "len1": lambda: np.zeros(1, dtype=np.int64),
    "string": lambda: "x" * 64,
}


@pytest.mark.parametrize("case", list(_R02_BAD_TABLES))
def test_r02_d1_05_learner_table_is_validated_at_the_block_boundary(case):
    env, slots = sixbit.environment(3, "mixed", 2)
    ctl = sixbit.BlockTableController(lambda x, y: _R02_BAD_TABLES[case](), slots)
    with pytest.raises(ContractError, match="learner must return"):
        run_stream(env, ctl, 2 * T)
    assert env._next == T


def test_r02_d1_05_played_actions_follow_the_recorded_table():
    env, slots = sixbit.environment(3, "mixed", 2)
    contexts = env._contexts.copy()
    buf = np.zeros(64, dtype=np.int64)  # the learner keeps a reference to the table it returns
    ctl = sixbit.BlockTableController(lambda x, y: buf, slots)
    act = ctl.act

    def mutate_then_act(tick, context, legal):
        if tick == T + 5:
            buf[:] = 3
        return act(tick, context, legal)

    ctl.act = mutate_then_act
    log = run_stream(env, ctl, 2 * T)
    deploy = [t for t in range(T, 2 * T) if log.population[t] == "deploy"]
    assert deploy
    assert log.action[deploy].tolist() == [int(ctl.tables[1][sixbit.decode(contexts[t])]) for t in deploy]


@pytest.mark.parametrize("dtype", ["int64", "int32", "uint8", "list"])
def test_r02_guard_d1_05_valid_tables_are_accepted(dtype):
    env, slots = sixbit.environment(3, "mixed", 2)
    table = [2] * 64 if dtype == "list" else np.full(64, 2, dtype=dtype)
    ctl = sixbit.BlockTableController(lambda x, y: table, slots)
    log = run_stream(env, ctl, 2 * T)
    deploy = np.array(log.population[T:]) == "deploy"
    assert deploy.any() and (log.action[T:][deploy] == 2).all()


def _r02_stream():
    from clipr_net import stream

    return stream


_R02_USE_ERRORS = {
    "run_seed_negative": lambda: _r02_stream().run(-1, "mixed", blocks=1),
    "run_seed_float": lambda: _r02_stream().run(1.5, "mixed", blocks=1),
    "run_seed_bool": lambda: _r02_stream().run(True, "mixed", blocks=1),
    "run_seed_above_bound": lambda: _r02_stream().run(18446744073709552, "mixed", blocks=1),
    "run_seed_2_64": lambda: _r02_stream().run(2**64, "mixed", blocks=1),
    "run_blocks_bool": lambda: _r02_stream().run(1, "mixed", blocks=True),
    "run_steps_bool": lambda: _r02_stream().run(1, "mixed", blocks=1, steps=True),
    "learner_seed_negative": lambda: _r02_stream().learner(seed=-1),
    "environment_blocks_zero": lambda: sixbit.environment(1, "mixed", 0),
    "environment_blocks_float": lambda: sixbit.environment(1, "mixed", 2.5),
    "environment_blocks_bool": lambda: sixbit.environment(1, "mixed", True),
    "environment_seed_negative": lambda: sixbit.environment(-1, "mixed", 1),
    "environment_seed_float": lambda: sixbit.environment(1.5, "mixed", 1),
    "environment_seed_bool": lambda: sixbit.environment(True, "mixed", 1),
    "contract_actions_bool": lambda: StreamContract(True, 1, (1,)),
    "contract_delay_bool": lambda: StreamContract(2, True, (1,)),
    "run_stream_ticks_bool": lambda: run_stream(tape(), Controller(), True),
}


@pytest.mark.parametrize("case", list(_R02_USE_ERRORS))
def test_r02_d1_06_errors_of_use_raise_contract_error(case):
    with pytest.raises(ContractError):
        _R02_USE_ERRORS[case]()


@pytest.mark.parametrize("value", [np.array([1]), np.array([1, 0])], ids=["one_element", "two_elements"])
def test_r02_d1_06_read_must_return_one_bit(value):
    env = tape()
    env.read = lambda t, a: value
    with pytest.raises(ContractError, match="one bit"):
        run_stream(env, Controller(), 1)


def test_r02_guard_d1_06_read_values_unchanged():
    for value in (1, 0, True, False, np.int8(1), 1.0, np.True_, np.array(1)):
        env = tape()
        env.read = lambda t, a, value=value: value
        assert run_stream(env, Controller(), 1).bit.tolist() == [int(value)]
    for value in (None, "1", 2, 0.5):
        env = tape()
        env.read = lambda t, a, value=value: value
        with pytest.raises(ContractError, match="one bit"):
            run_stream(env, Controller(), 1)


def test_r02_guard_d1_06_largest_seed_still_fits():
    # One real fit at key 18446744073709551 * 1000 + 2. If this fails the seed bound is wrong: never loosen it.
    assert _r02_stream().run(18446744073709551, "mixed", blocks=2)["fallbacks"] == []


def test_r02_guard_d1_06_numpy_integers_still_accepted():
    env, slots = sixbit.environment(np.int64(1), "mixed", np.int64(1))
    assert len(env) == T and slots.shape[0] == 1
    out = _r02_stream().run(np.int64(5), "mixed", blocks=1)
    assert out["fallbacks"] == [] and out["decisions"] == _r02_stream().run(5, "mixed", blocks=1)["decisions"]


@pytest.mark.parametrize("journal", [False, True])
def test_r02_d1_10_ledger_population_and_model_must_be_strings(tmp_path, journal):
    path = tmp_path / "ledger"
    ledger = Ledger("s", 1, journal=path if journal else None)

    def snapshot():
        return ledger.state(), path.read_bytes() if journal else None

    before = snapshot()
    for population in ("", None, b"x", 3, object()):
        with pytest.raises(ContractError, match="population"):
            ledger.issue(0, 0, population=population)
        assert snapshot() == before
    for model in (None, 3.5, b"m"):
        with pytest.raises(ContractError, match="model"):
            ledger.issue(0, 0, model=model)
        assert snapshot() == before
    receipt = ledger.issue(0, 0, population="probe", model="m")
    assert ledger.resolve(receipt, 1, 0)[0] == "applied"
    ledger.close()
    if journal:
        recovered = Ledger.recover(path)
        assert recovered.state() == ledger.state()
        recovered.close()


@pytest.mark.parametrize("journal", [False, True])
def test_r02_d2_01_oversized_integers_are_refused_without_poisoning(tmp_path, journal):
    path = tmp_path / "ledger"
    ledger = Ledger("s", 1, journal=path if journal else None)
    receipt = ledger.issue(0, 0)

    def snapshot():
        return ledger.state(), path.read_bytes() if journal else None

    before = snapshot()
    for big in (2**63, 10**5000):
        for command in (
            lambda: ledger.issue(big, 0),
            lambda: ledger.issue(0, big),
            lambda: ledger.issue(0, 0, delay=big),
            lambda: ledger.resolve(receipt, 1, big),
            lambda: ledger.cancel(receipt, big),
            lambda: ledger.sweep(big),
            lambda: ledger.reset(big),
            lambda: ledger.resolve(Receipt("s", big, 0), 1, 0),
            lambda: ledger.resolve(Receipt("s", 0, big), 1, 0),
        ):
            with pytest.raises(ContractError, match="must be a nonnegative integer"):
                command()
            assert snapshot() == before
    assert ledger.resolve(receipt, 1, 0)[0] == "applied"
    top = 2**63 - 1
    last = ledger.issue(top, 0)
    assert ledger.resolve(last, 1, top)[0] == "applied"
    want = ledger.digest()
    ledger.close()
    if journal:
        recovered = Ledger.recover(path)
        assert recovered.digest() == want
        recovered.close()


def test_r02_d2_01_oversized_constructor_arguments_are_refused():
    with pytest.raises(ContractError, match="lifetime"):
        Ledger("s", 2**63)
    with pytest.raises(ContractError, match="capacity"):
        Ledger("s", 1, capacity=2**63)
    assert Ledger("s", 2**63 - 1, capacity=2**63 - 1).check()


@pytest.mark.parametrize("ending", ["close", "gc"])
def test_r02_d2_03_failed_handle_never_writes_after_recovery(tmp_path, ending):
    path = tmp_path / "ledger"
    ledger = Ledger("s", 1, journal=path)
    receipt = ledger.issue(1, 0)
    real = ledger._file.write
    handle = weakref.ref(ledger._file)

    def short(data):
        real(data[:-1])
        raise OSError("simulated short write")

    ledger._file.write = short
    with pytest.raises(OSError):
        ledger.resolve(receipt, 1, 1)
    recovered = Ledger.recover(path)
    recovered.issue(2, 1)
    want = recovered.digest()
    recovered.close()
    if ending == "close":
        ledger.close()
    else:
        del ledger, real, short
        gc.collect()
        assert handle() is None  # the failed handle was finalized
    again = Ledger.recover(path)
    assert again.digest() == want
    again.close()


_R02_SHORT_WRITE = r"""
import gc, os, resource, signal, sys
from clipr_net.ledger import Ledger
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
path = sys.argv[1]
L = Ledger("s", 1, journal=path)
r = L.issue(1, 0)
soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
resource.setrlimit(resource.RLIMIT_FSIZE, (os.path.getsize(path) + 20, hard))
try:
    L.resolve(r, 1, 1)
    print("raised", False)
except OSError:
    print("raised", True)
finally:
    resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
R = Ledger.recover(path)
R.issue(2, 1)
want = R.digest()
R.close()
L.close()
del L
gc.collect()
try:
    print(Ledger.recover(path).digest() == want)
except Exception as error:
    print(type(error).__name__)
"""


@pytest.mark.skipif(os.name != "posix", reason="needs a POSIX file size limit")
def test_r02_d2_03_real_short_write_then_stale_close_keeps_the_journal(tmp_path):
    resource = pytest.importorskip("resource")
    if not hasattr(resource, "RLIMIT_FSIZE"):
        pytest.skip("no RLIMIT_FSIZE")
    assert _child(_R02_SHORT_WRITE, str(tmp_path / "ledger")).split() == ["raised", "True", "True"]


@pytest.mark.parametrize("p", [1e-310, 5e-324, np.float64(1e-310)], ids=["1e-310", "5e-324", "np_1e-310"])
def test_r02_d2_05_propensity_needs_a_finite_inverse(p):
    class Tiny(Controller):
        def act(self, tick, context, legal):
            return Choice(0, p)

    env = tape()
    with pytest.raises(ContractError, match="propensity"):
        run_stream(env, Tiny(), 1)
    assert env._next == 0


def test_r02_d2_05_release_is_recorded_before_the_controller_observes():
    env = TapeEnvironment(StreamContract(1, 1, (1,)), np.zeros((3, 1), dtype=np.float32), [0.1, 0.2, 0.3],
                          np.ones((3, 1)))
    observed = []

    class Watch(Controller):
        def observe(self, feedback):
            observed.append(feedback.issue)

    def record(feedback):
        raise OSError("simulated record failure")

    with pytest.raises(OSError, match="simulated record failure"):
        run_stream(env, Watch(), 3, on_release=record)
    assert observed == []


def test_r02_guard_d2_05_smallest_normal_propensities_stay_accepted():
    contract = StreamContract(2, 0, (1,))
    for p in (1e-308, 2.2250738585072014e-308, np.float32(1e-45)):
        contract.check_choice(Choice(0, p), np.array([True, True]))
        assert Ledger("s", 1).issue(0, 0, p).issue == 0


_R02_RECOVER = r"""
import sys
from clipr_net.ledger import Ledger
try:
    Ledger.recover(sys.argv[1]).close()
    print("accepted")
except Exception as error:
    print(type(error).__name__)
"""

_R02_CHECK = r"""
from clipr_net.ledger import Ledger
L = Ledger("s", 1)
L.counts["applied"] = 5
try:
    print(L.check())
except Exception as error:
    print(type(error).__name__)
"""


@pytest.mark.parametrize("optimize", [False, True])
def test_r02_d2_07_forged_snapshot_is_refused(tmp_path, optimize):
    path = tmp_path / "ledger"
    _forge(path, [_HEADER, _snapshot(counts=_counts(applied=5, issued=0))])
    raw = path.read_bytes()
    assert _child(_R02_RECOVER, str(path), optimize=optimize).strip() == "LedgerCorrupt"
    assert path.read_bytes() == raw


@pytest.mark.parametrize("optimize", [False, True])
def test_r02_d2_07_check_raises_ledger_corrupt(optimize):
    assert _child(_R02_CHECK, optimize=optimize).strip() == "LedgerCorrupt"


_R02_MALFORMED = {
    "unknown_op": [
        _HEADER,
        dict(op="issue", tick=0, due=0, action=0, p=1.0, pop="deploy", key=None, model=""),
        {"op": "frobnicate", "scope": "s", "gen": 0, "issue": 0, "bit": 1, "tick": 0},
    ],
    "open_list": [_HEADER, _snapshot(open=[1])],
    "stats_none": [_HEADER, _snapshot(stats=None)],
    "counts_missing": [_HEADER, _snapshot(counts={k: 0 for k in COUNTERS if k != "applied"})],
}


@pytest.mark.parametrize("case", list(_R02_MALFORMED))
def test_r02_d2_08_malformed_records_are_corrupt_not_replayed(tmp_path, case):
    path = tmp_path / "ledger"
    _forge(path, _R02_MALFORMED[case])
    raw = path.read_bytes()
    with pytest.raises(LedgerCorrupt):
        Ledger.recover(path)
    assert path.read_bytes() == raw


def test_r02_guard_d2_08_second_header_stays_corrupt(tmp_path):
    path = tmp_path / "ledger"
    _forge(path, [_HEADER, _HEADER])
    raw = path.read_bytes()
    with pytest.raises(LedgerCorrupt):
        Ledger.recover(path)
    assert path.read_bytes() == raw


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")
def test_r02_d2_09_compaction_keeps_permission_bits(tmp_path):
    path = tmp_path / "ledger"
    ledger = Ledger("s", 1, journal=path)
    os.chmod(path, 0o640)
    ledger.issue(0, 0)
    ledger.compact()
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o640
    ledger.close()


@pytest.mark.skipif(os.name != "posix", reason="POSIX symbolic links")
def test_r02_d2_09_compaction_keeps_a_symlinked_journal(tmp_path):
    store = tmp_path / "store"
    store.mkdir()
    target = store / "journal"
    ledger = Ledger("s", 1, journal=target)
    ledger.issue(0, 0)
    ledger.close()
    link = tmp_path / "link"
    link.symlink_to(target)
    recovered = Ledger.recover(link)
    recovered.issue(1, 0)
    recovered.compact()
    recovered.issue(2, 0)  # appended after the compaction, so a stale target would differ
    want = recovered.digest()
    recovered.close()
    assert link.is_symlink() and os.path.realpath(link) == os.path.realpath(target)
    again = Ledger.recover(target)
    assert again.digest() == want
    again.close()


@pytest.mark.parametrize("journal", [False, True])
def test_r02_d2_10_bit_must_be_an_integer_zero_or_one(tmp_path, journal):
    path = tmp_path / "ledger"
    ledger = Ledger("s", 1, journal=path if journal else None)
    receipt = ledger.issue(0, 0)

    def snapshot():
        return ledger.state(), path.read_bytes() if journal else None

    before = snapshot()
    for bit in (True, False, 1.0, 0.0, np.True_, np.float32(1), Decimal(1), Fraction(1), "1", None, 2,
                np.array([1]), np.array([0, 1])):
        with pytest.raises(ContractError, match="one bit"):
            ledger.resolve(receipt, bit, 0)
        assert snapshot() == before
    outcome, feedback = ledger.resolve(receipt, np.int64(1), 0)
    assert outcome == "applied" and feedback.bit == 1 and type(feedback.bit) is int
    assert ledger.resolve(ledger.issue(1, 0), np.int8(0), 1)[0] == "applied"
    ledger.close()


@pytest.mark.parametrize("kwargs", [dict(lifetime=True), dict(lifetime=False), dict(lifetime=1, capacity=True)],
                         ids=["lifetime_true", "lifetime_false", "capacity_true"])
def test_r02_d2_10_constructor_refuses_bools(kwargs):
    with pytest.raises(ContractError):
        Ledger("s", **kwargs)


@pytest.mark.parametrize("case", ["huge_lifetime", "bound_lifetime", "fsync"])
def test_r02_d2_11_failed_constructor_leaves_no_file(tmp_path, monkeypatch, case):
    path = tmp_path / "ledger"
    if case == "fsync":
        with monkeypatch.context() as m:
            m.setattr(os, "fsync", fail)
            with pytest.raises(OSError, match="simulated"):
                Ledger("s", 1, journal=path, sync=True)
    else:
        with pytest.raises(ContractError):
            Ledger("s", 10**5000 if case == "huge_lifetime" else 2**63, journal=path)
    assert not path.exists()
    Ledger("s", 1, journal=path).close()
    recovered = Ledger.recover(path)
    assert recovered.digest() == Ledger("s", 1).digest()
    recovered.close()


def test_r02_guard_d2_11_existing_journal_is_never_touched(tmp_path):
    path = tmp_path / "ledger"
    path.write_bytes(b"precious\n")
    with pytest.raises(FileExistsError):
        Ledger("s", 1, journal=path)
    assert path.read_bytes() == b"precious\n"


# F1 (Amendment 1): a TapeEnvironment ends once a stream that read from it returns or raises.


def _r02_f1_tape(n=12):
    """Action 1 is illegal at every tick; the bit of action 0 is 1 below tick n / 2."""
    legal = np.zeros((n, 2), dtype=bool)
    legal[:, 0] = True
    return TapeEnvironment(StreamContract(2, 1, (1,)), np.zeros((n, 1), dtype=np.float32), np.arange(n) / n,
                           np.full((n, 2), 0.5), legal)


def _r02_f1_failing(kind, k):
    """``(controller, on_issue, on_release, (error, match))`` for a stream that fails at tick k after k reads."""
    if kind == "on_issue":
        def on_issue(issue, tick, choice):
            if tick == k:
                raise OSError("simulated record failure")

        return Controller(), on_issue, None, (OSError, "simulated record failure")
    if kind == "on_release":
        if k < 1:
            raise ValueError("a release at tick k needs an issue at tick k - 1")

        def on_release(feedback):
            if feedback.issue == k - 1:  # released at tick k because the delay is 1
                raise OSError("simulated record failure")

        return Controller(), None, on_release, (OSError, "simulated record failure")
    if kind == "raise":
        class Raise(Controller):
            def act(self, tick, context, legal):
                if tick == k:
                    raise RuntimeError("simulated controller failure")
                return super().act(tick, context, legal)

        return Raise(), None, None, (RuntimeError, "simulated controller failure")
    if kind == "illegal":
        class Illegal(Controller):
            def act(self, tick, context, legal):
                choice = super().act(tick, context, legal)
                return Choice(1) if tick == k else choice

        return Illegal(), None, None, (ContractError, "illegal action")
    raise ValueError(f"unknown failure kind {kind!r}")


def _r02_f1_assert_ended(env, n, new_streams=(0, 1, 12)):
    """Every context, every read and every new stream is refused, and the read count does not change."""
    reads = env._next
    for t in range(n + 1):
        with pytest.raises(ContractError, match="contexts are served once"):
            env.context(t)
        with pytest.raises(ContractError, match="one read per tick"):
            env.read(t, 0)
    for m in new_streams:
        with pytest.raises(ContractError, match="contexts are served once"):
            run_stream(env, Controller(), m)
    assert env._next == reads


@pytest.mark.parametrize("kind", ["on_issue", "raise", "illegal", "on_release"])
@pytest.mark.parametrize("tick", [1, 5])
def test_r02_f1_failed_stream_ends_the_environment(tick, kind):
    env = _r02_f1_tape()
    controller, on_issue, on_release, (error, match) = _r02_f1_failing(kind, tick)
    with pytest.raises(error, match=match):
        run_stream(env, controller, 12, on_issue=on_issue, on_release=on_release)
    assert env._next == tick
    _r02_f1_assert_ended(env, 12)


def test_r02_f1_returned_stream_ends_the_environment():
    env = _r02_f1_tape()
    log = run_stream(env, Controller(), 5)
    assert len(log.action) == 5 and env._next == 5
    _r02_f1_assert_ended(env, 12)


def test_r02_f1_zero_tick_stream_after_the_end_is_refused():
    env = _r02_f1_tape()
    run_stream(env, Controller(), 12)
    assert env._next == 12
    with pytest.raises(ContractError, match="contexts are served once"):
        run_stream(env, Controller(), 0)
    assert env._next == 12


def test_r02_guard_f1_completed_stream_is_refused():
    env = _r02_f1_tape()
    run_stream(env, Controller(), 12)
    _r02_f1_assert_ended(env, 12, new_streams=(1, 12))


@pytest.mark.parametrize("kind", ["on_issue", "raise", "illegal"])
def test_r02_guard_f1_pre_read_failure_leaves_the_environment_reusable(kind):
    env = _r02_f1_tape()
    controller, on_issue, on_release, (error, match) = _r02_f1_failing(kind, 0)
    with pytest.raises(error, match=match):
        run_stream(env, controller, 12, on_issue=on_issue, on_release=on_release)
    assert env._next == 0
    context, legal = env.context(0)
    assert context.tolist() == [0.0] and legal.tolist() == [True, False]
    log = run_stream(env, Controller(), 12)
    assert env._next == 12
    reference = run_stream(_r02_f1_tape(), Controller(), 12)
    assert reference.action.tolist() == [0] * 12 and reference.bit.tolist() == [1] * 6 + [0] * 6
    assert log.action.tolist() == reference.action.tolist() and log.bit.tolist() == reference.bit.tolist()


def test_r02_guard_f1_zero_tick_stream_leaves_the_environment_reusable():
    env = _r02_f1_tape()
    log0 = run_stream(env, Controller(), 0)
    assert len(log0.action) == 0 and env._next == 0
    context, legal = env.context(0)
    assert context.tolist() == [0.0] and legal.tolist() == [True, False]
    assert run_stream(env, Controller(), 12).hits() == 6
    assert env._next == 12


def test_r02_guard_f1_custom_environment_is_not_ended():
    class Custom:
        contract = StreamContract(2, 1, (1,))

        def context(self, tick):
            return np.zeros(1, dtype=np.float32), np.array([True, False])

        def read(self, tick, action):
            return 1

    custom = Custom()
    for _ in range(2):
        assert run_stream(custom, Controller(), 3).hits() == 3
    context, legal = custom.context(0)
    assert context.tolist() == [0.0] and legal.tolist() == [True, False]
    assert vars(custom) == {}  # run_stream sets nothing on a custom environment
