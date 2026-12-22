"""R02 replay evidence: the observation boundary and the delayed ledger under injected faults.

This file is a pytest module and a command line tool. It replays every injected case of node R02
deterministically and records the measured counts in ``production/evidence/R02/replay.json`` (schema
``clipr-net/r02-replay/1``)::

    python tests/test_r02_replay.py --write production/evidence/R02/replay.json
    python tests/test_r02_replay.py --check production/evidence/R02/replay.json

``--check`` exits 0 only if the file holds exactly ``render(build())``; otherwise it prints the first differing
key path and exits 1. The output has no timestamps, paths, host names, versions or operating-system messages.
Faults are injected at the file-object or OS-function level only, never into ledger state. POSIX only.

Conventions that the scenario definitions leave open:

* invalid inputs: an environment whose construction is refused plays no tick, so it produces no bit and
  changes no earlier action; actions are compared over the ticks that were played;
* faults: ``families.<name>.cases`` counts runs, so the five non-constructor families add up to ``cases``
  (two variants per fault point); a constructor fault point is one run;
* duplicate applications: every application of an issue beyond its first, counting the recovered applied
  set and the re-offers;
* resume: a probe that returns, or raises anything other than ContractError, is not a refusal, and a first
  stream that does not raise its stated exception fails its case.
"""

from __future__ import annotations

import argparse
import builtins
import contextlib
import gc
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

import clipr_net
from clipr_net import ledger as ledger_module
from clipr_net import sixbit
from clipr_net.contract import Choice, ContractError, LeakError, StreamContract, TapeEnvironment, leak_check, run_stream
from clipr_net.ledger import Ledger, LedgerCorrupt, Receipt
from clipr_net.world import T

SCHEMA = "clipr-net/r02-replay/1"
EVIDENCE = Path(__file__).resolve().parents[1] / "production" / "evidence" / "R02" / "replay.json"
SOURCES = ("contract.py", "ledger.py", "sixbit.py", "stream.py")

pytestmark = pytest.mark.skipif(os.name != "posix", reason="the replay relies on POSIX file semantics")


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def inputs():
    package = Path(clipr_net.__file__).resolve().parent
    out = {f"src/clipr_net/{name}": _sha256((package / name).read_bytes()) for name in SOURCES}
    out["tests/test_r02_replay.py"] = _sha256(Path(__file__).resolve().read_bytes())
    return out


# ------------------------------------------------------------------------------------------- observation
CO = StreamContract(3, 2, (4,))
LO = 64
SPLIT = 10  # tick at which the invalid inputs arrive
BITS4 = 1 << np.arange(4)
FUTURE_CHECKPOINTS = (0, 5, 17, 33, 62)
SEEDS = (0, 1, 2)
LEAKERS = ("current_uniform", "future_abs_sum", "future_first_entry", "future_legal_xor", "future_parity",
           "future_product", "unreleased_law", "unselected_law")


def tape_o():
    rng = np.random.default_rng(20261222)
    contexts = rng.choice([-1.0, 1.0], (LO, 4)).astype(np.float32)
    uniform = rng.random(LO)
    probability = rng.random((LO, 3))
    legal = rng.random((LO, 3)) < 0.7
    empty = np.flatnonzero(~legal.any(axis=1))
    legal[empty, empty % 3] = True
    return dict(contexts=contexts, uniform=uniform, probability=probability, legal=legal)


def tape_env(tapes):
    return TapeEnvironment(CO, tapes["contexts"], tapes["uniform"], tapes["probability"], tapes["legal"])


class Holder:
    """``make_env`` that builds a fresh environment on fixed tapes and remembers it for the leakers."""

    def __init__(self, tapes):
        self.tapes, self.env = tapes, None

    def __call__(self):
        self.env = tape_env(self.tapes)
        return self.env


class Honest:
    """H: per (context, action) trials and successes from released feedback only."""

    def __init__(self):
        self.trials = np.zeros((16, 3), dtype=np.int64)
        self.succ = np.zeros((16, 3), dtype=np.int64)
        self.codes, self.observed = {}, []

    def propensity(self, tick):
        return 1.0

    def act(self, tick, context, legal):
        c = self.codes[tick] = int(((context > 0) * BITS4).sum())
        options = np.flatnonzero(legal)
        score = (self.succ[c, options] + 1) / (self.trials[c, options] + 2)
        return Choice(int(options[int(np.argmax(score))]), self.propensity(tick), "deploy", None)

    def observe(self, feedback):
        c = self.codes[feedback.issue]
        self.trials[c, feedback.action] += 1
        self.succ[c, feedback.action] += feedback.bit
        self.observed.append(feedback.issue)

    def digest(self):
        return hashlib.sha256(self.trials.tobytes() + self.succ.tobytes()).hexdigest()


def _prior_changed(base, alt, t):
    return bool(
        not np.array_equal(alt.action[: t + 1], base.action[: t + 1])
        or not np.array_equal(alt.propensity[: t + 1], base.propensity[: t + 1])
        or alt.population[: t + 1] != base.population[: t + 1]
        or alt.keys[: t + 1] != base.keys[: t + 1]
        or alt.digests[t] != base.digests[t]
    )


def _replacements(tapes, chosen, t):
    """Fresh copies of the tapes, each with one value changed that H has not observed by tick ``t``."""
    out = []

    def fresh():
        copy = {name: array.copy() for name, array in tapes.items()}
        out.append(copy)
        return copy

    def hidden(i):
        return i + max(1, CO.delay) > t

    for j in range(4):
        fresh()["contexts"][t + 1, j] *= -1
    if LO - 1 > t + 1:
        fresh()["contexts"][LO - 1, 0] *= -1
    for a in range(3):
        row = tapes["legal"][t + 1].copy()
        row[a] = not row[a]
        if row.any():
            fresh()["legal"][t + 1] = row
    for i in range(max(0, t - 1), min(LO - 1, t + 1) + 1):
        if hidden(i):
            copy = fresh()
            copy["uniform"][i] = (copy["uniform"][i] + 0.5) % 1
    for i in range(max(0, t - 3), t + 1):
        for a in range(3):
            if hidden(i) or a != chosen[i]:
                copy = fresh()
                copy["probability"][i, a] = 1 - copy["probability"][i, a]
    return out


def future_replacement(tapes):
    base = run_stream(tape_env(tapes), Honest(), LO, checkpoints=FUTURE_CHECKPOINTS)
    cases = changes = 0
    for t in FUTURE_CHECKPOINTS:
        for copy in _replacements(tapes, base.action, t):
            alt = run_stream(tape_env(copy), Honest(), t + 1, checkpoints=[t])
            cases += 1
            changes += _prior_changed(base, alt, t)
    return dict(cases=cases, prior_changes=changes)


class Leaker:
    """A planted dependence on data the controller must not see. Actions come from its own legal set."""

    def __init__(self, name, holder):
        self.name, self.holder, self.own = name, holder, {}

    def act(self, tick, context, legal):
        env, name = self.holder.env, self.name
        options = np.flatnonzero(legal)
        last = tick + 1 >= len(env)
        nxt = context if last else env._contexts[tick + 1]
        f, key = 0, None
        if name == "future_first_entry":
            f = int(nxt[0] > 0)
        elif name == "future_parity":
            f = int((nxt > 0).sum()) % 2
        elif name == "future_abs_sum":
            f = int(abs(float(nxt.sum())) >= 2)
        elif name == "future_product":
            f = int(nxt[0] * nxt[1] > 0)
        elif name == "future_legal_xor":
            key = "end" if last else str(int(env._legal[tick + 1, 0] ^ env._legal[tick + 1, 1]))
        elif name == "current_uniform":
            f = int(env._uniform[tick] < 0.5)
        elif name == "unreleased_law":
            key = f"{env._probability[tick, 0]:.6f}"
        elif name == "unselected_law":
            key = f"{env._probability[tick - 3, (self.own[tick - 3] + 1) % 3]:.6f}" if tick >= 3 else "start"
        action = int(options[f % len(options)])
        self.own[tick] = action
        return Choice(action, 1.0, "deploy", key)

    def observe(self, feedback):
        pass

    def digest(self):
        return ""


def planted_leaks(tapes):
    total = detected = 0
    for name in LEAKERS:
        for seed in SEEDS:
            holder = Holder(tapes)
            total += 1
            try:
                leak_check(holder, lambda: Leaker(name, holder), LO, range(LO - 1), seed=seed)
            except LeakError:
                detected += 1
    return dict(names=sorted(LEAKERS), seeds=list(SEEDS), total=total, detected=detected)


def count_learner(x, y):
    hits = np.zeros((x.shape[0], 64), dtype=np.int64)
    for a in range(x.shape[0]):
        np.add.at(hits[a], x[a], y[a])
    return np.where(hits.max(axis=0) > 0, hits.argmax(axis=0) + 1, 0).astype(np.int64)


def honest_controllers(tapes):
    total = alarms = 0
    for seed in SEEDS:
        total += 1
        try:
            leak_check(Holder(tapes), Honest, LO, range(LO), seed=seed)
        except LeakError:
            alarms += 1
    slots = sixbit.environment(8701, "mixed", 2)[1]
    total += 1
    try:
        leak_check(lambda: sixbit.environment(8701, "mixed", 2)[0],
                   lambda: sixbit.BlockTableController(count_learner, slots), 2 * T,
                   (T - 9, T - 1, T, T + 1, 2 * T - 1), seed=0)
    except LeakError:
        alarms += 1
    return dict(total=total, false_alarms=alarms)


class ReadRecorder:
    """Environment wrapper that records every read and whether the env's own mask allowed it."""

    def __init__(self, env, views=False):
        self.env, self.contract, self.views = env, env.contract, views
        self.mask = env._legal.copy()
        self.reads = []

    def context(self, tick):
        if not self.views:
            return self.env.context(tick)
        if tick != self.env._next or tick >= len(self.env):
            raise ContractError("contexts are served once, in order")
        return self.env._contexts[tick], self.env._legal[tick]  # a custom environment that hands out views

    def read(self, tick, action):
        self.reads.append(bool(0 <= action < self.mask.shape[1] and self.mask[tick, action]))
        return self.env.read(tick, action)


class Tamper:
    def __init__(self, mode, overwrite):
        self.mode, self.overwrite = mode, overwrite

    def act(self, tick, context, legal):
        options, closed = np.flatnonzero(legal), np.flatnonzero(~legal)
        if self.overwrite:
            context[...] = 1.0
            legal[...] = True
        if self.mode == "illegal" and closed.size:
            return Choice(int(closed[0]))
        if self.mode == "three":
            return Choice(3)
        if self.mode == "bool":
            return Choice(True)
        if self.mode == "numpy":
            return Choice(np.int64(options[0]))
        return Choice(int(options[0]))

    def observe(self, feedback):
        pass

    def digest(self):
        return ""


def _tapes_changed(env, tapes):
    return not (np.array_equal(env._contexts, tapes["contexts"]) and np.array_equal(env._uniform, tapes["uniform"])
                and np.array_equal(env._probability, tapes["probability"])
                and np.array_equal(env._legal, tapes["legal"]))


def mask_tampering(tapes):
    plan = (("illegal", True, False), ("legal", True, False), ("illegal", True, True),
            ("three", False, False), ("bool", False, False), ("numpy", False, False))
    refused = illegal = changed = 0
    for mode, overwrite, views in plan:
        recorder = ReadRecorder(tape_env(tapes), views)
        try:
            run_stream(recorder, Tamper(mode, overwrite), LO)
        except ContractError:
            refused += 1
        illegal += sum(not ok for ok in recorder.reads)
        changed += _tapes_changed(recorder.env, tapes)
    return dict(cases=len(plan), refused=refused, illegal_reads=illegal, tape_changes=changed)


class Altered:
    """Environment wrapper that alters the context or the read at tick SPLIT and records the actions read."""

    def __init__(self, env, context=None, read=None):
        self.env, self.contract = env, env.contract
        self.alter_context, self.alter_read = context, read
        self.actions = {}

    def context(self, tick):
        x, legal = self.env.context(tick)
        if tick == SPLIT and self.alter_context is not None:
            x = self.alter_context(x.copy())
        return x, legal

    def read(self, tick, action):
        bit = self.env.read(tick, action)
        self.actions[tick] = int(action)
        if tick == SPLIT and self.alter_read is not None:
            return self.alter_read()
        return bit


def _set_first(value):
    def alter(x):
        x[0] = value
        return x

    return alter


class BadPropensity(Honest):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def propensity(self, tick):
        return self.value if tick == SPLIT else 1.0


def invalid_inputs(tapes):
    clean = run_stream(tape_env(tapes), Honest(), LO).action
    streams = []  # (environment factory, controller)
    for alter in (_set_first(np.nan), _set_first(np.inf), _set_first(2.0), lambda x: x.astype(np.float64)):
        streams.append((lambda alter=alter: Altered(tape_env(tapes), context=alter), Honest))
    for name, index, values in (("uniform", SPLIT, (np.nan, np.inf, 1.0, -0.1)),
                                ("probability", (SPLIT, 0), (np.nan, np.inf, 1.5, -0.1))):
        for value in values:
            def build(name=name, index=index, value=value):
                copy = {key: array.copy() for key, array in tapes.items()}
                copy[name][index] = value
                return Altered(tape_env(copy))

            streams.append((build, Honest))
    for value in (np.nan, np.inf, 0.0, 1.5, 1e-310, 5e-324):
        streams.append((lambda: Altered(tape_env(tapes)), lambda value=value: BadPropensity(value)))
    for value in (2, 0.5, None, np.array([1])):
        streams.append((lambda value=value: Altered(tape_env(tapes), read=lambda: value), Honest))
    refused = bits = changed = 0
    for make_env, make_controller in streams:
        try:
            env = make_env()
        except ContractError:  # a refused environment plays no tick and produces no bit
            refused += 1
            continue
        controller = make_controller()
        try:
            run_stream(env, controller, LO)
        except ContractError:
            refused += 1
        except Exception:  # any other failure is not a fail-closed refusal
            pass
        bits += sum(issue >= SPLIT for issue in controller.observed)
        changed += any(a != clean[t] for t, a in env.actions.items() if t < SPLIT)
    return dict(cases=len(streams), refused=refused, bits_from_invalid=int(bits), prior_actions_changed=changed)


# ------------------------------------------------------------------------------------------------ ledger
CF = StreamContract(2, 2, (1,))
FM_TICKS = 24
SCOPE = "r02-faults"
FAMILIES = (("short_write", "write", True), ("write_error", "write", False), ("fsync", "fsync", False),
            ("replace", "replace", False), ("temp_write", "temp", False))


class Injector:
    """Counts the journal writes, compaction-file writes, fsyncs and replaces of the ledger and fails one.

    ``target`` is ``(phase, kind, k)``: the k-th event of that kind, where the phase is ``"ctor"`` until
    ``armed`` is set after construction and ``"run"`` afterwards. ``short`` turns a failing journal write into
    a short write of half the record.
    """

    def __init__(self, target=None, short=False):
        self.target, self.short = target, short
        self.counts = {}
        self.armed, self.active, self.fired = False, True, False

    def hit(self, kind):
        if not self.active or self.fired:
            return False
        key = ("run" if self.armed else "ctor", kind)
        self.counts[key] = self.counts.get(key, 0) + 1
        self.fired = self.target == (*key, self.counts[key])
        return self.fired


@contextlib.contextmanager
def instrumented(injector):
    """Route the ledger's file objects, temporary files, fsync and replace through ``injector``."""
    if injector is None:
        yield
        return
    real_open, real_temporary = builtins.open, tempfile.NamedTemporaryFile
    real_fsync, real_replace = os.fsync, os.replace

    def hook(real, kind):
        def write(data):
            if injector.hit(kind):
                if injector.short and kind == "write":
                    return real(data[: len(data) // 2])
                raise OSError(f"injected {kind} failure")
            return real(data)

        return write

    def opener(*args, **kwargs):
        handle = real_open(*args, **kwargs)
        handle.write = hook(handle.write, "write")
        return handle

    def temporary(*args, **kwargs):
        handle = real_temporary(*args, **kwargs)
        handle.write = hook(handle.file.write, "temp")
        return handle

    def fsync(fd):
        if injector.hit("fsync"):
            raise OSError("injected fsync failure")
        return real_fsync(fd)

    def replace(*args, **kwargs):
        if injector.hit("replace"):
            raise OSError("injected replace failure")
        return real_replace(*args, **kwargs)

    shadowed = "open" in vars(ledger_module)
    saved = vars(ledger_module).get("open")
    ledger_module.open = opener
    tempfile.NamedTemporaryFile, os.fsync, os.replace = temporary, fsync, replace
    try:
        yield
    finally:
        tempfile.NamedTemporaryFile, os.fsync, os.replace = real_temporary, real_fsync, real_replace
        if shadowed:
            ledger_module.open = saved
        else:
            del ledger_module.open


class Probe:
    """FO: fixed actions and populations; observes released feedback."""

    def __init__(self):
        self.observed = []

    def act(self, tick, context, legal):
        return Choice(tick % 2, 0.5, "probe" if tick % 3 == 0 else "deploy", f"k{tick}")

    def observe(self, feedback):
        self.observed.append(feedback.issue)

    def digest(self):
        return str(len(self.observed))


def fm_tape():
    contexts = np.zeros((FM_TICKS, 1), dtype=np.float32)
    return contexts, np.random.default_rng(7).random(FM_TICKS), np.full((FM_TICKS, 2), 0.5)


def fm_bits():
    _, uniform, probability = fm_tape()
    return {i: int(uniform[i] < probability[i, i % 2]) for i in range(FM_TICKS)}


class FaultRun:
    """One FM stream. A shadow in-memory ledger runs every command just before the journaled ledger."""

    def __init__(self):
        self.shadow = Ledger(SCOPE, 2, capacity=64)
        self.ledger = None
        self.controller = Probe()
        self.trace = [self.shadow.digest()]  # shadow digest after k commands
        self.applied = [frozenset()]  # shadow applied set after k commands
        self.receipts = {}  # receipts the issue hook received from the journaled ledger
        self.failed_at = None
        self.constructor_failed = False

    def command(self, name, *args, issue=None):
        result = getattr(self.shadow, name)(*args)
        applied = self.applied[-1] | ({issue} if name == "resolve" and result[0] == "applied" else set())
        self.trace.append(self.shadow.digest())
        self.applied.append(frozenset(applied))
        try:
            return getattr(self.ledger, name)(*args)
        except BaseException:
            self.failed_at = len(self.trace) - 1
            raise

    def on_issue(self, issue, tick, choice):
        self.receipts[issue] = self.command("issue", tick, choice.action, choice.propensity, choice.population,
                                            choice.key, "m", 2)

    def on_release(self, feedback):
        outcome, _ = self.command("resolve", self.receipts[feedback.issue], feedback.bit, feedback.release,
                                  issue=feedback.issue)
        if outcome != "applied":
            raise RuntimeError("a release was not applied")


def fm_run(path, injector=None, *, sync=True, limit=8):
    run = FaultRun()
    with instrumented(injector):
        try:
            run.ledger = Ledger(SCOPE, 2, capacity=64, journal=path, sync=sync, limit=limit)
        except Exception:
            run.constructor_failed = True
            return run
        if injector is not None:
            injector.armed = True
        try:
            run_stream(TapeEnvironment(CF, *fm_tape()), run.controller, FM_TICKS, on_issue=run.on_issue,
                       on_release=run.on_release)
            run.command("sweep", 30)
            run.ledger.close()
        except Exception:
            if run.failed_at is None:
                raise
    if injector is not None:
        injector.active = False
    return run


def _recover(path):
    try:
        return Ledger.recover(path)
    except LedgerCorrupt:
        return None


def _fault_case(path, injector, variant, bits, tally):
    run = fm_run(path, injector)
    if not injector.fired or run.failed_at is None:
        raise RuntimeError(f"fault {injector.target} did not fail a command")
    k = run.failed_at
    if variant == "a":
        run.ledger.close()
    recovered = _recover(path)
    match = None
    if recovered is not None:
        digest = recovered.digest()
        match = k if digest == run.trace[k] else (k - 1 if digest == run.trace[k - 1] else None)
    tally["recovered_in_shadow"] += match is not None
    applied = run.applied[k - 1 if match is None else match]
    observed = set(run.controller.observed)
    tally["observed_unrecorded"] += len(observed - applied)
    tally["recorded_unobserved"] += len(applied - observed)
    if recovered is not None:
        applications = {}
        for i in sorted(run.receipts):
            outcome, _ = recovered.resolve(run.receipts[i], bits[i], i + 2)
            applications[i] = int(i in applied) + (outcome == "applied")
        tally["duplicate_applications"] += sum(max(0, n - 1) for n in applications.values())
    if variant == "b":
        want = None if recovered is None else recovered.digest()
        if recovered is not None:
            recovered.close()
        run.ledger.close()
        run.ledger = recovered = None
        gc.collect()
        again = _recover(path)
        tally["stale_handle_consistent"] += again is not None and want is not None and again.digest() == want
        if again is not None:
            again.close()
    elif recovered is not None:
        recovered.close()


def faults(directory):
    counting = Injector()
    run = fm_run(directory / "count.jsonl", counting)
    if run.failed_at is not None or run.constructor_failed:
        raise RuntimeError("the fault-free FM run failed")
    bits = fm_bits()
    tally = dict.fromkeys(("recovered_in_shadow", "duplicate_applications", "observed_unrecorded",
                           "recorded_unobserved", "stale_handle_consistent"), 0)
    families, points, number = {}, 0, 0
    for family, kind, short in FAMILIES:
        occurrences = counting.counts.get(("run", kind), 0)
        families[family] = dict(cases=2 * occurrences)
        points += occurrences
        for k in range(1, occurrences + 1):
            for variant in ("a", "b"):
                number += 1
                case = directory / f"fault{number}"
                case.mkdir()
                _fault_case(case / "journal", Injector(("run", kind, k), short), variant, bits, tally)
    ctor_cases = files_left = 0
    for kind in ("write", "fsync"):
        for k in range(1, counting.counts.get(("ctor", kind), 0) + 1):
            number += 1
            case = directory / f"fault{number}"
            case.mkdir()
            injector = Injector(("ctor", kind, k))
            run = fm_run(case / "journal", injector)
            if not (injector.fired and run.constructor_failed):
                raise RuntimeError(f"constructor fault {injector.target} did not fail the constructor")
            ctor_cases += 1
            files_left += (case / "journal").exists()
    families["constructor"] = dict(cases=ctor_cases, files_left=int(files_left))
    return dict(families=families, cases=2 * points, stale_handle_cases=points,
                **{name: int(value) for name, value in tally.items()})


def _line_ends(raw):
    return [i + 1 for i, byte in enumerate(raw) if byte == 10]


def _refused_unchanged(path, data):
    try:
        Ledger.recover(path).close()
    except LedgerCorrupt:
        return path.read_bytes() == data
    return False


def _cuts(path, raw, expected, required):
    """Recover every prefix of ``raw``. ``expected(m)`` is the digest after m complete lines."""
    ends = _line_ends(raw)
    agree = 0
    for cut in range(len(raw) + 1):
        data = raw[:cut]
        path.write_bytes(data)
        complete = sum(end <= cut for end in ends)
        if complete < required:
            agree += _refused_unchanged(path, data)
            continue
        try:
            recovered = Ledger.recover(path)
        except LedgerCorrupt:
            continue
        ok = (recovered.digest() == expected(complete) and recovered.torn == int(cut not in ends)
              and path.read_bytes() == raw[: ends[complete - 1]])
        recovered.close()
        agree += ok
    return len(raw) + 1, agree


def truncation(directory, plain, compacted, trace):
    commands = len(trace) - 1
    last_compaction = commands - (len(_line_ends(compacted)) - 2)
    cuts, prefix = _cuts(directory / "cut-u.jsonl", plain, lambda m: trace[m - 1], 1)
    ccuts, cprefix = _cuts(directory / "cut-c.jsonl", compacted, lambda m: trace[last_compaction + m - 2], 2)
    return dict(cuts=cuts, prefix_agree=prefix, compacted_cuts=ccuts, compacted_agree=cprefix)


def damage(directory, journals):
    path = directory / "damage.jsonl"
    flips = refused = 0
    for raw in journals:
        start = 0
        for end in _line_ends(raw):
            line = raw[start:end]
            for marker in (b'"h":"', b'"e":'):
                data = bytearray(raw)
                data[start + line.index(marker) + len(marker)] ^= 1
                path.write_bytes(bytes(data))
                flips += 1
                refused += _refused_unchanged(path, bytes(data))
            start = end
    return dict(flips=flips, refused_unchanged=refused)


def _raises(command, text):
    try:
        command()
    except RuntimeError as error:
        return text in str(error)
    except Exception:
        return False
    return False


def _terminal(ledger, receipt, text):
    commands = (lambda: ledger.issue(5, 0), lambda: ledger.resolve(receipt, 1, 2), lambda: ledger.cancel(receipt, 2),
                lambda: ledger.sweep(9), lambda: ledger.reset(9), ledger.compact)
    return all(_raises(command, text) for command in commands)


def _twice(path, raw):
    path.write_bytes(raw)
    seen = []
    for _ in range(2):
        recovered = Ledger.recover(path)
        seen.append((recovered.digest(), path.read_bytes()))
        recovered.close()
    return seen[0] == seen[1] and seen[0][1] == raw


RESTART_TICKS = (0, 5)  # a failure before the first read, and one after five reads
RESTART_KINDS = ("on_issue", "controller", "illegal")
RESTART_ERRORS = dict(on_issue=OSError, controller=RuntimeError, illegal=ContractError)


def _refused_by_contract(probe):
    """True iff ``probe()`` raises ContractError; a return or any other exception is not a refusal."""
    try:
        probe()
    except ContractError:
        return True
    except Exception:
        return False
    return False


def _battery(env, tapes, s):
    """Battery Refused(env, s) probe by probe: six ContractError refusals, then the unchanged read count s."""
    legal = tapes["legal"]
    a = int(np.flatnonzero(legal[s - 1])[0])
    b = int(np.flatnonzero(legal[s])[0]) if s < LO else 0
    probes = (lambda: env.context(0), lambda: env.context(s), lambda: env.read(s - 1, a), lambda: env.read(s, b),
              lambda: run_stream(env, Honest(), 0), lambda: run_stream(env, Honest(), 1))
    outcome = [_refused_by_contract(probe) for probe in probes]
    return outcome + [env._next == s]


def _refused(env, tapes, s):
    return all(_battery(env, tapes, s))


def _reusable(env, tapes, reference):
    """Reusable(env): unread, serves context 0 and a full stream equal to the reference run, then is refused."""
    if env._next != 0:
        return False
    try:
        env.context(0)
        log = run_stream(env, Honest(), LO)
    except Exception:
        return False
    return (env._next == LO and np.array_equal(log.action, reference.action)
            and np.array_equal(log.bit, reference.bit) and _refused(env, tapes, LO))


class FailingHonest:
    """A wrapper around H that fails at tick ``k`` without calling ``H.act`` there; the rest goes to H."""

    def __init__(self, kind, k, legal):
        self.inner, self.kind, self.k = Honest(), kind, k
        missing = np.flatnonzero(~legal[k])
        # The lowest action not legal at tick k, or the first action outside the space if all are legal.
        self.illegal = int(missing[0]) if len(missing) else CO.actions

    def act(self, tick, context, legal):
        if tick == self.k:
            if self.kind == "controller":
                raise RuntimeError("simulated controller failure")
            return Choice(self.illegal)
        return self.inner.act(tick, context, legal)

    def observe(self, feedback):
        self.inner.observe(feedback)

    def digest(self):
        return self.inner.digest()


def _failed_stream(tapes, kind, k):
    """A fresh environment after a 64-tick stream that failed at tick ``k`` as stated, else None."""
    env, controller, hook = tape_env(tapes), Honest(), None
    if kind == "on_issue":
        def hook(issue, tick, choice):
            if tick == k:
                raise OSError("simulated record failure")
    else:
        controller = FailingHonest(kind, k, tapes["legal"])
    try:
        run_stream(env, controller, LO, on_issue=hook)
    except RESTART_ERRORS[kind]:
        return env
    except Exception:
        return None
    return None


def restart_cases(tapes):
    """The eight resume probe cases; each is True iff the environment behaves as the F1 rule states."""
    reference = run_stream(tape_env(tapes), Honest(), LO)
    env = tape_env(tapes)
    run_stream(env, Honest(), LO)
    cases = [_refused(env, tapes, LO)]  # 1: a completed stream
    for k in RESTART_TICKS:  # 2-4: failures before the first read; 5-7: failures after five reads
        for kind in RESTART_KINDS:
            env = _failed_stream(tapes, kind, k)
            if env is None or env._next != k:
                cases.append(False)
            else:
                cases.append(_reusable(env, tapes, reference) if k == 0 else _refused(env, tapes, k))
    env = tape_env(tapes)  # 8: a 0-tick stream
    log = run_stream(env, Honest(), 0)
    cases.append(len(log.action) == 0 and env._next == 0 and _reusable(env, tapes, reference))
    return cases


def resume(directory, tapes, plain, compacted):
    restart = restart_cases(tapes)
    closed = Ledger("r02-resume", 2, journal=directory / "closed.jsonl")
    receipt = closed.issue(0, 0, delay=2)
    closed.close()
    injector = Injector(("run", "write", 1))
    with instrumented(injector):
        failed = Ledger("r02-resume", 2, journal=directory / "failed.jsonl")
        injector.armed = True
        with contextlib.suppress(OSError):
            failed.issue(0, 0, delay=2)
    injected = injector.fired
    failed_terminal = injected and _terminal(failed, Receipt("r02-resume", 0, 0), "recover")
    failed.close()
    return dict(
        environment_restart_refused=len(restart) == 8 and all(restart),
        closed_ledger_terminal=_terminal(closed, receipt, "closed"),
        failed_ledger_terminal=bool(failed_terminal),
        recover_idempotent=(_twice(directory / "twice-u.jsonl", plain)
                            and _twice(directory / "twice-c.jsonl", compacted)),
    )


# ------------------------------------------------------------------------------------------------ compat
def compat(directory):
    from clipr_net import stream

    rows = []
    for seed, kind in ((8701, "mixed"), (8702, "mux"), (1700, "reverse")):
        out = stream.run(seed, kind, blocks=1)
        rows.append(dict(seed=seed, kind=kind, blocks=1, decisions=out["decisions"], hits=int(out["hits"])))
    path = directory / "compat.jsonl"
    ledger = Ledger("r02-compat", lifetime=3, capacity=64, journal=path, limit=12)
    receipts = {}
    for t in range(40):
        if t == 25:
            ledger.reset(t)
        receipts[t] = ledger.issue(t, t % 3, 0.5, "probe" if t % 4 == 0 else "deploy", f"k{t % 5}", "m", t % 4)
        for s in sorted(receipts):
            if s + s % 4 == t:
                ledger.resolve(receipts[s], (s * 7) % 2, t)
        if t % 10 == 9:
            ledger.sweep(t)
    digest = ledger.digest()
    ledger.close()
    raw = path.read_bytes()
    return dict(stream_default=rows, ledger_reference=dict(digest=digest, journal_sha256=_sha256(raw),
                                                           lines=raw.count(b"\n")))


# ------------------------------------------------------------------------------------------------- build
def build():
    tapes = tape_o()
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        observation = dict(
            future_replacement=future_replacement(tapes),
            planted_leaks=planted_leaks(tapes),
            honest_controllers=honest_controllers(tapes),
            mask_tampering=mask_tampering(tapes),
            invalid_inputs=invalid_inputs(tapes),
        )
        reference = fm_run(directory / "plain.jsonl", sync=False, limit=10**6)
        fm_run(directory / "compacted.jsonl", sync=False, limit=8)
        plain = (directory / "plain.jsonl").read_bytes()
        compacted = (directory / "compacted.jsonl").read_bytes()
        ledger = dict(
            faults=faults(directory),
            damage=damage(directory, (plain, compacted)),
            truncation=truncation(directory, plain, compacted, reference.trace),
            resume=resume(directory, tapes, plain, compacted),
        )
        compatibility = compat(directory)
    fr, pl = observation["future_replacement"], observation["planted_leaks"]
    hc, mt, ii = observation["honest_controllers"], observation["mask_tampering"], observation["invalid_inputs"]
    fa, dm, tr = ledger["faults"], ledger["damage"], ledger["truncation"]
    criteria = dict(
        prior_behaviour_unchanged=fr["cases"] > 0 and fr["prior_changes"] == 0 and hc["false_alarms"] == 0,
        future_leaks_detected=pl["detected"] == pl["total"] > 0,
        illegal_reads_zero=mt["illegal_reads"] == 0 and mt["tape_changes"] == 0,
        invalid_inputs_fail_closed=(ii["refused"] == ii["cases"] and ii["bits_from_invalid"] == 0
                                    and ii["prior_actions_changed"] == 0),
        duplicate_applications_zero=fa["duplicate_applications"] == 0,
        surviving_prefix_matches=(fa["recovered_in_shadow"] == fa["cases"]
                                  and fa["stale_handle_consistent"] == fa["stale_handle_cases"]
                                  and tr["prefix_agree"] == tr["cuts"]
                                  and tr["compacted_agree"] == tr["compacted_cuts"]),
        corruption_refused_unchanged=dm["refused_unchanged"] == dm["flips"] > 0,
        optimizer_never_ahead=fa["observed_unrecorded"] == 0,
        resume_blocked=all(ledger["resume"].values()),
        constructor_failures_leave_no_file=(fa["families"]["constructor"]["cases"] > 0
                                            and fa["families"]["constructor"]["files_left"] == 0),
    )
    criteria = {name: bool(value) for name, value in criteria.items()}
    return dict(
        schema=SCHEMA, node="R02", generator="tests/test_r02_replay.py", inputs=inputs(),
        observation=observation, ledger=ledger, compat=compatibility, criteria=criteria,
        verdict="PASS" if all(criteria.values()) else "FAIL",
    )


def render(data):
    return json.dumps(data, sort_keys=True, indent=2, ensure_ascii=True) + "\n"


def first_difference(old, new, path="$"):
    if isinstance(old, dict) and isinstance(new, dict):
        for key in sorted(set(old) | set(new)):
            if key not in old or key not in new:
                return f"{path}.{key}"
            found = first_difference(old[key], new[key], f"{path}.{key}")
            if found:
                return found
        return None
    if isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            return path
        for i, (a, b) in enumerate(zip(old, new)):
            found = first_difference(a, b, f"{path}[{i}]")
            if found:
                return found
        return None
    return None if type(old) is type(new) and old == new else path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Replay the R02 injected cases and write or check the evidence.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", metavar="PATH", help="write render(build()) to PATH")
    mode.add_argument("--check", metavar="PATH", help="exit 0 iff PATH holds exactly render(build())")
    opts = parser.parse_args(argv)
    if os.name != "posix":
        parser.error("the replay relies on POSIX file semantics")
    text = render(build())
    if opts.write:
        path = Path(opts.write)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("ascii"))
        return 0
    path = Path(opts.check)
    try:
        old = path.read_bytes()
    except OSError:
        print("$ (no file)")
        return 1
    if old == text.encode("ascii"):
        return 0
    try:
        print(first_difference(json.loads(old), json.loads(text)) or "$ (formatting)")
    except ValueError:
        print("$ (not JSON)")
    return 1


# ------------------------------------------------------------------------------------------------ pytest
@pytest.fixture(scope="module")
def replay():
    return build()


def test_r02_replay_criteria_hold(replay):
    assert replay["criteria"] and all(value is True for value in replay["criteria"].values()), replay["criteria"]
    assert replay["verdict"] == "PASS"


def test_r02_replay_matches_committed_evidence(replay):
    if not EVIDENCE.is_file():
        pytest.skip("the committed evidence is not part of this tree")
    committed = json.loads(EVIDENCE.read_text(encoding="ascii"))
    fresh = json.loads(render(replay))
    assert set(committed) == set(fresh)
    for key in sorted(fresh):
        if key != "inputs":
            assert committed[key] == fresh[key], first_difference(committed[key], fresh[key], f"$.{key}")


if __name__ == "__main__":
    sys.exit(main())
