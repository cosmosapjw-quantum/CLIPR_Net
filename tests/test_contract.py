"""P1. Information boundary of single reads with delayed correctness."""

import hashlib

import numpy as np
import pytest

from clipr_net import contract as C
from clipr_net import experiment as exp
from clipr_net import sixbit
from clipr_net import reuse
from clipr_net.decision import action, proposal
from clipr_net.world import B, T, block, world

BITS4 = 1 << np.arange(4)


def make_env(seed=5, ticks=400, delay=2):
    rng = np.random.default_rng(seed)
    contract = C.StreamContract(actions=3, delay=delay, input_shape=(4,))
    codes = rng.integers(16, size=ticks)
    contexts = (((codes[:, None] >> np.arange(4)) & 1) * 2 - 1).astype("float32")
    law = rng.random((16, 3))
    legal = rng.random((ticks, 3)) < 0.8
    legal[np.arange(ticks), rng.integers(3, size=ticks)] = True
    return C.TapeEnvironment(contract, contexts, rng.random(ticks), law[codes], legal)


class Learner:
    """Per context-action counts with design-randomized probes.

    ``peek`` selects a deliberate violation used to show that the test can fail.
    """

    def __init__(self, seed=3, peek=None, env=None):
        self.rng = np.random.default_rng(seed)
        self.wins = np.zeros((16, 3))
        self.tries = np.zeros((16, 3))
        self.peek, self.env, self.last = peek, env, None

    def act(self, tick, context, legal):
        code = int(((context > 0) * BITS4).sum())
        options = np.flatnonzero(legal)
        explore = self.rng.random() < 0.2
        pick = int(options[int(self.rng.random() * len(options))])
        if self.peek == "early" and self.last is not None:
            # uses the previous bit before its release tick
            s, a = self.last
            bit = int(self.env._uniform[s] < self.env._probability[s, a])
            pick = int(options[bit % len(options)])
            explore = True
        if self.peek == "future" and tick + 1 < len(self.env):
            pick = int(options[int((self.env._contexts[tick + 1] > 0).sum()) % len(options)])
            explore = True
        if explore:
            self.last = (tick, pick)
            return C.Choice(pick, 0.2 / len(options), "probe", str(code))
        mean = (self.wins[code] + 1) / (self.tries[code] + 2)
        if self.peek == "law":
            mean = self.env._probability[tick]
        best = int(np.where(legal, mean, -np.inf).argmax())
        self.last = (tick, best)
        return C.Choice(best, 1.0, "deploy", str(code))

    def observe(self, fb):
        self.tries[int(fb.key), fb.action] += 1
        self.wins[int(fb.key), fb.action] += fb.bit

    def digest(self):
        return hashlib.sha256(self.wins.tobytes() + self.tries.tobytes()).hexdigest()


def test_contract_rejects_bad_declarations_and_inputs():
    for bad in (
        dict(actions=0, delay=1, input_shape=(2,)),
        dict(actions=2, delay=-1, input_shape=(2,)),
        dict(actions=2, delay=1, input_shape=()),
        dict(actions=2, delay=1, input_shape=(2,), input_low=1.0, input_high=0.0),
        dict(actions=2, delay=1, input_shape=(2,), default_action=0),
        dict(actions=2, delay=1, input_shape=(2,), default_action=2, default_mean=0.5),
    ):
        with pytest.raises(C.ContractError):
            C.StreamContract(**bad)
    c = C.StreamContract(actions=3, delay=1, input_shape=(2,))
    ok = np.zeros(2, dtype="float32")
    assert c.check_context(ok) is ok
    for x in (
        np.zeros(3, dtype="float32"),
        np.zeros(2, dtype="float64"),
        np.array([np.nan, 0], dtype="float32"),
        np.array([2, 0], dtype="float32"),
    ):
        with pytest.raises(C.ContractError):
            c.check_context(x)
    legal = np.array([True, False, True])
    for mask in (np.zeros(3, dtype=bool), np.ones(2, dtype=bool), np.ones(3)):
        with pytest.raises(C.ContractError):
            c.check_legal(mask)
    c.check_choice(C.Choice(2, 0.5, "probe"), legal)
    for choice in (
        C.Choice(1),
        C.Choice(3),
        C.Choice(True),
        C.Choice(0, 0.0),
        C.Choice(0, 1.5),
        C.Choice(0, float("nan")),
        C.Choice(0, 1.0, ""),
    ):
        with pytest.raises(C.ContractError):
            c.check_choice(choice, legal)
    assert c.describe()["input_shape"] == [2]


def test_feedback_is_delayed_chosen_only_and_never_illegal():
    env = make_env(delay=3)
    probability, uniform = env._probability.copy(), env._uniform.copy()
    legal = env._legal.copy()
    seen = []

    class Recorder(Learner):
        def act(self, tick, context, legal):
            self.now = tick
            return super().act(tick, context, legal)

        def observe(self, fb):
            seen.append((self.now + 1, fb))
            super().observe(fb)

    log = C.run_stream(env, Recorder(), 400)
    assert len(seen) == 400 - 3
    for delivered, fb in seen:
        assert delivered == fb.release == fb.tick + 3
        assert fb.bit == int(uniform[fb.tick] < probability[fb.tick, fb.action])
    assert legal[np.arange(400), log.action].all()
    assert log.hits() == int((uniform < probability[np.arange(400), log.action]).sum())

    class Illegal(Learner):
        def act(self, tick, context, legal):
            return C.Choice(int(np.flatnonzero(~legal)[0]) if not legal.all() else 0)

    with pytest.raises(C.ContractError, match="illegal action"):
        C.run_stream(make_env(), Illegal(), 400)


def test_hidden_bits_unselected_outcomes_and_future_contexts_do_not_matter():
    marks = [0, 1, 2, 7, 50, 199, 398, 399]
    report = C.leak_check(make_env, Learner, 400, marks, seed=11)
    assert sorted(report) == marks and all(v > 0 for v in report.values())
    # zero delay: the current bit is still withheld from the current decision
    assert C.leak_check(lambda: make_env(delay=0), Learner, 400, [0, 13, 399])


@pytest.mark.parametrize("peek", ["law", "early", "future"])
def test_boundary_test_detects_each_violation(peek):
    holder = {}

    def env():
        holder["env"] = make_env()
        return holder["env"]

    def cheat():
        return Learner(peek=peek, env=holder["env"])

    with pytest.raises(C.LeakError):
        C.leak_check(env, cheat, 400, [3, 20, 77, 150, 260, 399], seed=2)


def sketch(x, y):
    return action(proposal(x[:, :96], y[:, :96])[0])


def test_tick_stream_reproduces_the_archived_block_simulator():
    seed, kind = 1700, "mixed"
    env, slots = sixbit.environment(seed, kind)
    ctl = sixbit.BlockTableController(sketch, slots)
    log = C.run_stream(env, ctl, B * T)
    row, trace = exp.run(seed, kind, "Sketch", 0, 1)
    per_block = log.bit.reshape(B, T).sum(1)
    assert log.hits() == row["correct"]
    assert per_block.tolist() == [r[0] for r in trace]
    p, cuts = world(seed, kind)
    for b, table in enumerate(ctl.tables):
        assert block(seed, b, table, p, cuts)[2] == per_block[b]
    probes = np.array(log.population) == "probe"
    assert probes.reshape(B, T).sum(1).tolist() == [512] * B
    assert np.allclose(log.propensity[probes], 128 / (T - 8))


def test_block_protocol_passes_the_boundary_test():
    marks = [T - 9, T - 1, T, T + 1, 2 * T + 777, 3 * T - 1]
    report = C.leak_check(
        lambda: sixbit.environment(8611, "mux", 3)[0],
        lambda: sixbit.BlockTableController(sketch, sixbit.environment(8611, "mux", 3)[1]),
        3 * T,
        marks,
    )
    assert len(report) == len(marks)


def test_future_blocks_cannot_change_committed_tables(monkeypatch):
    before = reuse.trial(8357, "mux", "mlp", "reuse", steps=3)

    def altered(seed, b, table, p, cuts):
        # new contexts, uniforms and probe positions from block 6 onward
        return block(seed + 99 if b >= 6 else seed, b, table, p, cuts)

    monkeypatch.setattr(reuse, "block", altered)
    after = reuse.trial(8357, "mux", "mlp", "reuse", steps=3)
    rows0, rows1 = before["rows"], after["rows"]
    assert [r["table"] for r in rows0[:7]] == [r["table"] for r in rows1[:7]]
    assert [r["hits"] for r in rows0[:6]] == [r["hits"] for r in rows1[:6]]
    assert rows0[6]["hits"] != rows1[6]["hits"]
