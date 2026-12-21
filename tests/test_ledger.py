"""P2. Exactly-once application, censoring, isolation, bounds and crash recovery."""

import shutil

import numpy as np
import pytest

from clipr_net import contract as C
from clipr_net.ledger import Ledger, LedgerCorrupt, LedgerFull, Receipt


def chaos(ledger, seed, steps=600, digests=None):
    """Random transport: late, early, repeated, reordered, cancelled and lost responses.

    Returns the truth kept by the transport and everything the ledger applied.
    """
    rng = np.random.default_rng(seed)
    truth, mailbox, applied, cancelled, live = {}, [], [], set(), {}
    for tick in range(steps):
        if tick % 97 == 96:
            ledger.reset(tick)
            live.clear()
        if tick % 13 == 0:
            ledger.sweep(tick)
        delay = int(rng.integers(0, 6))
        receipt = ledger.issue(tick, int(rng.integers(4)), float(rng.uniform(0.1, 1)),
                               "probe" if rng.random() < 0.3 else "deploy",
                               f"k{tick % 7}", "m1", delay)
        bit = int(rng.random() < 0.5)
        truth[receipt] = (bit, tick + delay, tick + delay + ledger.lifetime)
        live[receipt] = True
        for _ in range(int(rng.choice([0, 1, 1, 2, 3]))):  # lost, once, or repeated
            mailbox.append((tick + delay + int(rng.integers(-3, 40)), receipt))
        if rng.random() < 0.05:
            assert ledger.cancel(receipt, tick) == "withdrawn"
            cancelled.add(receipt)
        due = [m for m in mailbox if m[0] <= tick]
        mailbox = [m for m in mailbox if m[0] > tick]
        for k in rng.permutation(len(due)):  # out of order within the tick
            r = due[int(k)][1]
            outcome, fb = ledger.resolve(r, truth[r][0], tick)
            if outcome == "applied":
                applied.append((r, fb, tick))
            else:
                assert fb is None
        if rng.random() < 0.02:  # a response nobody issued, and one for another scope
            assert ledger.resolve(Receipt(ledger.scope, ledger.generation, 10**9), 1, tick)[0] == "unknown"
            assert ledger.resolve(Receipt("elsewhere", ledger.generation, 0), 1, tick)[0] == "foreign"
        ledger.check()
        if digests is not None:
            digests.append(ledger.digest())
    return truth, applied, cancelled


@pytest.mark.parametrize("seed", range(6))
def test_no_double_application_and_no_missing_counted_as_wrong(seed):
    ledger = Ledger("game-1/search-0", lifetime=20, capacity=4096)
    truth, applied, cancelled = chaos(ledger, seed)
    receipts = [r for r, _, _ in applied]
    assert len(receipts) == len(set(receipts)) == ledger.counts["applied"]
    for r, fb, tick in applied:
        bit, due, expiry = truth[r]
        assert fb.bit == bit and fb.issue == r.issue and due <= tick <= expiry
        assert r not in cancelled
    # every issue is accounted for once, and only applied bits enter the statistics
    c = ledger.counts
    assert c["issued"] == len(truth) == len(ledger.open) + c["applied"] + c["withdrawn"] + c["censored"]
    assert sum(s[0] for s in ledger.stats.values()) == len(applied)
    assert sum(s[1] for s in ledger.stats.values()) == sum(fb.bit for _, fb, _ in applied)
    assert c["censored"] > 0 and c["duplicate"] > 0 and c["early"] > 0 and c["late"] > 0
    assert c["stale"] > 0 and c["withdrawn"] == len(cancelled)


def test_scopes_and_generations_do_not_contaminate():
    a, b = Ledger("game-A", 5), Ledger("game-B", 5)
    ra, rb = a.issue(0, 1, delay=2), b.issue(0, 2, delay=2)
    before = b.state()
    assert b.resolve(ra, 1, 3) == ("foreign", None)
    after = b.state()
    assert after["counts"].pop("foreign") == 1 and before["counts"].pop("foreign") == 0
    assert after == before
    assert a.resolve(ra, 1, 3)[0] == "applied"
    # the window has moved past issue 0, so the repeat is refused as closed
    assert a.resolve(ra, 0, 4) == ("closed", None) and a.counts["applied"] == 1
    b.reset(4)
    assert b.resolve(rb, 1, 4) == ("stale", None) and b.counts["applied"] == 0
    fresh = b.issue(5, 0, delay=0)
    assert fresh.generation == 1 and b.resolve(fresh, 0, 5)[0] == "applied"
    assert b.stats == {"deploy": [1, 0, 0.0]} and a.stats == {"deploy": [1, 1, 1.0]}
    with pytest.raises(C.ContractError):
        a.resolve(ra, 2, 5)


def test_record_size_is_bounded():
    ledger = Ledger("s", lifetime=3, capacity=8)
    receipts = [ledger.issue(t, 0, delay=1) for t in range(8)]
    with pytest.raises(LedgerFull):
        ledger.issue(8, 0)
    assert ledger.resolve(receipts[5], 1, 6)[0] == "applied"
    with pytest.raises(LedgerFull):  # the oldest issue still pins the window
        ledger.issue(8, 0)
    assert ledger.sweep(12) == 7 and not ledger.open and not ledger.closed
    assert ledger.resolve(receipts[0], 1, 12) == ("closed", None)
    for t in range(13, 5000):
        r = ledger.issue(t, 0, delay=0)
        assert ledger.resolve(r, t % 2, t)[0] == "applied"
        assert len(ledger.open) + len(ledger.closed) <= 8
    assert ledger.counts["applied"] == 4988 and ledger.check()


def test_recovery_equals_the_state_after_the_last_complete_line(tmp_path):
    path = tmp_path / "ledger.jsonl"
    trace = []

    class Traced(Ledger):  # live digest after every journal line
        def _commit(self, event):
            out = super()._commit(event)
            trace.append(self.digest())
            return out

    ledger = Traced("crash", lifetime=20, capacity=4096, journal=path)
    trace.append(ledger.digest())  # state after the header line
    chaos(ledger, 3, steps=120)
    ledger.close()
    raw = path.read_bytes()
    ends = [i + 1 for i, ch in enumerate(raw) if ch == 10]
    assert len(ends) == len(trace)
    probe = Ledger.recover(shutil.copy(path, tmp_path / "full.jsonl"))
    assert probe.digest() == trace[-1] and probe.torn == 0
    probe.close()
    rng = np.random.default_rng(0)
    seen = set()
    cuts = set(rng.integers(ends[0], len(raw), 60).tolist()) | {ends[0], ends[3], len(raw) - 1}
    for cut in sorted(cuts):
        trial = tmp_path / f"cut{cut}.jsonl"
        trial.write_bytes(raw[:cut])
        rec = Ledger.recover(trial)
        lines = sum(e <= cut for e in ends)
        assert rec.torn == int(cut not in ends) and trial.stat().st_size == ends[lines - 1]
        assert rec.digest() == trace[lines - 1]
        seen.add(lines)
        rec.check()
        # recovered ledgers keep working and recover again to the same state
        r = rec.issue(10**6, 1, delay=0)
        assert rec.resolve(r, 1, 10**6)[0] == "applied"
        again = rec.digest()
        rec.close()
        twice = Ledger.recover(trial)
        assert twice.digest() == again
        twice.close()
    assert 1 in seen and len(seen) > 20
    with pytest.raises(LedgerCorrupt):  # no complete header
        (tmp_path / "head.jsonl").write_bytes(raw[: ends[0] - 2])
        Ledger.recover(tmp_path / "head.jsonl")
    damaged = bytearray(raw)
    damaged[ends[5] + 12] ^= 1
    (tmp_path / "bad.jsonl").write_bytes(bytes(damaged))
    with pytest.raises(LedgerCorrupt):
        Ledger.recover(tmp_path / "bad.jsonl")
    with pytest.raises(FileExistsError):
        Ledger("crash", 20, journal=path)


def test_compaction_bounds_the_journal_and_preserves_state(tmp_path):
    path = tmp_path / "small.jsonl"
    ledger = Ledger("compact", lifetime=20, capacity=4096, journal=path, limit=50)
    chaos(ledger, 8, steps=400)
    assert ledger._lines <= 51 and path.read_bytes().count(b"\n") == ledger._lines
    want = ledger.digest()
    ledger.close()
    rec = Ledger.recover(path, limit=50)
    assert rec.digest() == want and rec.counts["issued"] == 400
    rec.close()


def test_stream_through_the_ledger_applies_each_release_once():
    rng = np.random.default_rng(4)
    contract = C.StreamContract(actions=2, delay=4, input_shape=(1,))
    env = C.TapeEnvironment(contract, np.zeros((300, 1), "float32"), rng.random(300),
                            np.full((300, 2), 0.5))
    ledger, receipts, delivered = Ledger("stream", lifetime=0), {}, []

    class Fixed:
        def act(self, tick, context, legal):
            return C.Choice(tick % 2)

        def observe(self, fb):
            delivered.append(fb.issue)

        def digest(self):
            return ""

    def issued(issue, tick, choice):
        receipts[issue] = ledger.issue(tick, choice.action, choice.propensity,
                                       choice.population, choice.key, "m", contract.delay)

    def released(fb):
        assert ledger.resolve(receipts[fb.issue], fb.bit, fb.release)[0] == "applied"

    log = C.run_stream(env, Fixed(), 300, on_issue=issued, on_release=released)
    assert delivered == list(range(296)) and ledger.counts["applied"] == 296
    assert len(ledger.open) == 4 and ledger.sweep(10**6) == 4
    assert ledger.stats["deploy"][1] == int(log.bit[:296].sum())
