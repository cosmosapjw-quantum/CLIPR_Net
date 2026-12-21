"""Regression tests for issuing one read before knowing if a relation helped."""

import numpy as np
import pytest

from clipr_net import reuse
from clipr_net.decision import CUBE, action
from clipr_net.world import B, block, world


def fixture():
    x = np.tile(CUBE, (4, 2))
    y = np.zeros_like(x)
    y[0] = x[0] % 2 == 0
    pred = np.full((4, 64), 0.2)
    pred[0, ::2] = 0.86
    pred[0, 0] = 0.3
    return x, y, pred


def test_reuse_deadline_and_strict_threshold():
    assert reuse.lifetime(0.4, 0.5) == 1
    assert reuse.lifetime(0.4, 0) == 0
    assert reuse.lifetime(0.4, 1, cap=7) == 7
    assert reuse.lifetime(0.4, 0.9, fee=0.28) == 0
    for v in (np.nan, -1, 1.02):
        with pytest.raises(ValueError):
            reuse.lifetime(0.3, v)


def test_zero_calls_on_empty_gate_and_proxy(monkeypatch):
    x, y, p = fixture()

    def stop(*args):
        pytest.fail("Unrequested conditional reconstruction")

    monkeypatch.setattr(reuse, "conditional", stop)
    bank = reuse.Bank()
    out, stat, _ = bank.apply(p, x, y, 1, "proxy")
    assert stat["active"] == 1 and out[0] == 1
    assert bank.apply(p, x, y * 0, 2, "reuse")[1]["active"] == 0
    assert not bank.memory


def test_cache_hit_needs_same_signed_binding_and_live_entry():
    x, y, p = fixture()
    b = reuse.Bank()
    out, first, _ = b.apply(p, x, y, 1, "reuse")
    assert out[0] == 1 and first["calls"] == 1
    assert first["h"] == 2
    out, second, _ = b.apply(p, x, y, 2, "reuse")
    assert second["calls"] == 0 and second["hits"] == 1
    out, third, _ = b.apply(p, x, y, 3, "reuse")
    assert third["hits"] == 1
    assert not b.memory
    assert b.apply(p, x, y, 4, "reuse")[1]["calls"] == 1
    y[0] = 1 - y[0]
    rev = b.apply(p, x, y, 5, "reuse")[1]
    assert rev["hits"] == 0 and rev["calls"] == 1


def test_fresh_reconstructed_only_for_demanded_groups():
    x, y, p = fixture()
    p[0, 2] = 0.1
    out, stat, ask = reuse.Bank().apply(p, x, y, 1, "fresh")
    assert stat["calls"] == 1 and ask.sum() == 2
    assert (out[~ask] == action(p)[~ask]).all()
    assert out[0] == out[2] == 1


def test_one_fit_and_replay_of_selected_actions():
    s = 8311
    trial = reuse.trial(s, "reverse", "mlp", "reuse", steps=2)
    probs, cuts = world(s, "reverse")
    assert sum(r["fits"] for r in trial["rows"]) == B - 1
    for b, row in enumerate(trial["rows"]):
        table = np.frombuffer(bytes.fromhex(row["table"]), dtype=np.uint8)
        assert block(s, b, table, probs, cuts)[2] == row["hits"]
    assert (
        sum(r["fits"] for r in reuse.trial(s, "reverse", "mlp", "cv", steps=1)["rows"])
        == 45
    )


def test_current_bit_cannot_change_current_decision(monkeypatch):
    before = reuse.trial(8357, "mux", "mlp", "reuse", steps=3)

    def perturb(seed, b, table, p, cuts):
        x, y, h = block(seed, b, table, p, cuts)
        return x, 1 - y if b == 5 else y, h

    monkeypatch.setattr(reuse, "block", perturb)
    after = reuse.trial(8357, "mux", "mlp", "reuse", steps=3)
    assert [r["table"] for r in before["rows"][:6]] == [
        r["table"] for r in after["rows"][:6]
    ]
    assert before["rows"][6]["table"] != after["rows"][6]["table"]
