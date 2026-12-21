"""Search and QUARTZ regression cases using public contracts and controlled clocks."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

from clipr_net.cache import CacheCorrupt
from clipr_net.contract import ContractError
from clipr_net.games import MNK
from clipr_net.quartz import QuartzError, QuartzMemo, QuartzServer, QuartzUnavailable
from clipr_net.search import Search

GAME = "tictactoe"
RAW = dict(board=[0] * 9, player=1)
FAKE = Path(__file__).with_name("fake_quartz.py")


@pytest.mark.parametrize("bad", [0, -1, False, True, 0.5, float("nan"), float("inf")])
def test_simulations_must_be_positive_integers(bad):
    game = MNK()
    with pytest.raises(ContractError):
        Search(game, None).run(game.play(game.initial(), 0), simulations=bad)


@pytest.mark.parametrize("bad", [0, -1, False, True, float("nan"), float("inf")])
def test_seconds_must_be_positive_and_finite(bad):
    game = MNK()
    with pytest.raises(ContractError):
        Search(game, None).run(game.initial(), seconds=bad)


def test_root_deadline_charged_and_expired_move_legal():
    game = MNK()
    state = game.play(game.initial(), 0)
    now = [0.0]

    def expensive_root(s):
        assert s == state
        now[0] += 0.2
        return [0.6, 0.0, 0.2, 0.2] + [0.0] * 5, 0.3

    r = Search(game, expensive_root, clock=lambda: now[0]).run(state, seconds=0.1)
    assert r.evaluations == 1 and r.simulations == sum(r.visits) == 0
    assert r.action == 2 and game.legal(state)[r.action] and r.value == 0.3


@pytest.mark.skipif(os.name != "posix", reason="POSIX child")
def test_reconfigure_invalidates_memo_and_no_hits_after_close():
    with QuartzServer(sys.executable, args=(str(FAKE), "--server")) as q:
        m = QuartzMemo(q)
        q.configure(GAME, gpu_spec="mock")
        kwargs = dict(way="gpu", seed=7, **RAW)
        assert m.move(GAME, **kwargs)[1] is not None
        assert m.move(GAME, **kwargs)[1] is None
        q.configure(GAME, gpu_spec="changed")
        assert m.move(GAME, **kwargs)[1] is not None
        q.request({"cmd": "configure_prod", "lane": GAME})
        with pytest.raises(QuartzError) as err:
            m.move(GAME, **kwargs)
        assert err.value.code == "evaluator_not_loaded"
        m.move(GAME, seed=7, **RAW)
    with pytest.raises(QuartzUnavailable):
        m.move(GAME, seed=7, **RAW)


@pytest.mark.skipif(os.name != "posix", reason="POSIX child")
@pytest.mark.parametrize("field", ["evaluator_sha256", "observer_sha256"])
def test_verification_detects_worker_change_even_on_same_move(monkeypatch, field):
    with QuartzServer(sys.executable, args=(str(FAKE), "--server")) as q:
        q.configure(GAME, gpu_spec="mock", observer_path="observer")
        m = QuartzMemo(q, verify=1)
        m.move(GAME, way="both", seed=7, **RAW)
        move = q.move

        def changed(*args, **kwargs):
            return {**move(*args, **kwargs), field: "00" * 32}

        monkeypatch.setattr(q, "move", changed)
        with pytest.raises(CacheCorrupt):
            m.move(GAME, way="both", seed=7, **RAW)
        assert len(m.memo) == 0


@pytest.mark.skipif(os.name != "posix", reason="POSIX child")
def test_unseeded_and_timed_calls_bypass_memo_and_board_is_lossless():
    with QuartzServer(sys.executable, args=(str(FAKE), "--server")) as q:
        m = QuartzMemo(q)
        for _ in range(2):
            assert m.move(GAME, **RAW)[1] is not None
            assert m.move(GAME, seed=1, way="cpu", budget_us=800000, **RAW)[1] is not None
        assert len(m.memo) == 0
        m.move(GAME, seed=1, **RAW)
        with pytest.raises(QuartzError) as err:
            m.move(GAME, seed=1, board=[256] + [0] * 8, player=1)
        assert err.value.code == "invalid_board_value"


def controlled_server(monkeypatch, elapsed_us, error):
    now, sent = [0], []
    monkeypatch.setattr("clipr_net.quartz.time.monotonic_ns", lambda: now[0])

    def request(payload):
        sent.append(payload)
        now[0] += elapsed_us * 1000
        if payload["controller_mode"] != "baseline":
            raise QuartzError(error)
        return {"controller_mode": "baseline", "move": 0}

    q = QuartzServer.__new__(QuartzServer)
    q.request = request
    return q, sent


def test_retry_and_fallback_share_outer_deadline_and_reserve(monkeypatch):
    q, sent = controlled_server(monkeypatch, 200, "evaluator_call_failed")
    r = q.move(GAME, way="gpu", **RAW, retries=1, fallback=True, budget_us=1000,
               budget_scope="request", budget_reserve_us=100)
    assert [p["budget_us"] for p in sent] == [1000, 800, 500]
    assert r["clipr_retries"] == 1 and r["clipr_way"] == "direct"
    assert r["clipr_fallback_from"] == "gpu" and q._deadline_ns is None


@pytest.mark.parametrize("error", ["evaluator_not_loaded", "evaluator_call_failed"])
def test_no_retry_or_fallback_after_expiry(monkeypatch, error):
    q, sent = controlled_server(monkeypatch, 1000, error)
    with pytest.raises(QuartzError) as err:
        q.move(GAME, way="gpu", **RAW, retries=1, fallback=True, budget_us=1000)
    assert err.value.code == "budget_exhausted" and len(sent) == 1


def test_hard_budget_refuses_baseline_and_late_soft_fallback_is_discarded(monkeypatch):
    q, sent = controlled_server(monkeypatch, 600, "evaluator_not_loaded")
    with pytest.raises(QuartzError) as err:
        q.move(GAME, way="both", **RAW, fallback=True, budget_us=1000, hard_budget=True)
    assert err.value.code == "evaluator_not_loaded" and len(sent) == 1
    with pytest.raises(QuartzError) as err:
        q.move(GAME, way="both", **RAW, fallback=True, budget_us=1000)
    assert err.value.code == "budget_exhausted" and sent[-1]["budget_us"] == 400


@pytest.mark.parametrize("controls", [
    {"hard_budget": True}, {"budget_us": False}, {"budget_us": 0},
    {"budget_us": 1, "budget_reserve_us": 1}, {"budget_us": 8, "budget_reserve_us": -1},
])
def test_invalid_budget_rejected_before_first_call(monkeypatch, controls):
    q, sent = controlled_server(monkeypatch, 10, "evaluator_not_loaded")
    with pytest.raises(ContractError):
        q.move(GAME, way="gpu", **RAW, **controls)
    assert not sent


@pytest.mark.parametrize("way", ["cpu", "gpu", "both"])
@pytest.mark.parametrize("mode", ["baseline", "legacy"])
def test_production_controller_cannot_be_overridden_to_baseline(monkeypatch, way, mode):
    q, sent = controlled_server(monkeypatch, 10, "evaluator_not_loaded")
    with pytest.raises(ContractError):
        q.move(GAME, way=way, **RAW, controller_mode=mode, hard_budget=True, budget_us=1000000)
    assert not sent


@pytest.mark.skipif(os.name != "posix", reason="POSIX child")
def test_invalid_integer_position_cannot_alias_cache_or_reach_server():
    with QuartzServer(sys.executable, args=(str(FAKE), "--server")) as q:
        memo = QuartzMemo(q)
        memo.move(GAME, board=np.zeros(9, dtype=np.int32), player=np.int64(1), seed=4)
        sent = q.requests
        for invalid in (dict(board=[0.9] * 9), dict(player=1.1), dict(board=[False] * 9),
                        dict(player=True), dict(player="1"), dict(board=[np.bool_(False)] * 9)):
            for client in (q, memo):
                with pytest.raises(ContractError):
                    client.move(GAME, seed=4, **{**RAW, **invalid})
        assert memo.stats["hits"] == 0 and q.requests == sent


@pytest.mark.parametrize("weight, error, expected", [(0.0, "scale", [0]), (2.0, "score", [])])
def test_puct_overflow_stops_before_invalid_play(monkeypatch, weight, error, expected):
    game = MNK()
    played, play = [], game.play

    def record(state, action):
        played.append(action)
        return play(state, action)

    monkeypatch.setattr(game, "play", record)
    search = Search(game, lambda s: ([weight] * game.actions, 0.0), c_puct=1.6e308)
    with pytest.raises(ContractError, match=f"PUCT {error}"):
        search.run(game.initial(), simulations=2)
    assert played == expected
