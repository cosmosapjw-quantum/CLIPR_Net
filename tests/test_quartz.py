"""P8. The QUARTZ adapter against a contract stand-in, and against a real binary when QUARTZ_BIN is set."""

import os
import stat
import sys
from pathlib import Path

import numpy as np
import pytest

from clipr_net.cache import CacheCorrupt
from clipr_net.contract import ContractError
from clipr_net.games import play_game
from clipr_net.quartz import (
    QuartzError,
    QuartzMemo,
    QuartzPlayer,
    QuartzServer,
    QuartzUnavailable,
    TicTacToe,
    observed_way,
)

FAKE = Path(__file__).with_name("fake_quartz.py")
REAL = os.environ.get("QUARTZ_BIN")
BOARD = [1, 1, 0, -1, -1, 0, 0, 0, 0]  # player 1 to move
WON = [1, 1, 1, -1, -1, 0, 0, 0, 0]
pytestmark = pytest.mark.skipif(os.name != "posix", reason="the server is a POSIX child process")
real = pytest.mark.skipif(not REAL, reason="set QUARTZ_BIN to a QUARTZ server binary")


@pytest.fixture
def binary(tmp_path):
    path = tmp_path / "mcts_demo"
    path.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" "$@"\n')
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def server(binary, fault="", **kw):
    return QuartzServer(binary, env=dict(os.environ, FAKE_QUARTZ_FAULT=fault), **kw)


def lowest(game):
    return lambda state: int(np.flatnonzero(game.legal(state))[0])


def position(ttt, *cells):
    state = ttt.game.initial()
    for cell in cells:
        state = ttt.game.play(state, cell)
    return state


def test_handshake_identity_and_missing_server(binary, tmp_path):
    with server(binary) as q:
        assert q.info["version"] == "1.3.0" and q.info["api_version"] == "1.1"
        name, digest = q.identity.rsplit("/", 1)
        assert name == "quartz-mcts/1.3.0/api1.1" and len(digest) == 64
    assert not q.alive
    plain = tmp_path / "plain"
    plain.write_text("not a program")
    for path in (tmp_path / "missing", plain):
        with pytest.raises(QuartzUnavailable) as e:
            QuartzServer(path)
        assert e.value.code == "no_binary"
    with pytest.raises(QuartzUnavailable) as e:
        server(binary, "api2")
    assert e.value.code == "api_mismatch"


def test_each_way_is_what_the_server_reports(binary):
    with server(binary) as q:
        direct = q.move("tictactoe", board=BOARD, player=1, iters=16, seed=7)
        assert direct["clipr_way"] == observed_way(direct) == "direct" and BOARD[direct["move"]] == 0
        cpu = q.move("tictactoe", way="cpu", board=BOARD, player=1)
        assert cpu["clipr_way"] == "cpu" and cpu["evaluator_loaded"] is False
        for way in ("gpu", "both"):  # no evaluator: refuse, or go direct when asked to and say so
            with pytest.raises(QuartzError) as e:
                q.move("tictactoe", way=way, board=BOARD, player=1)
            assert e.value.code == "evaluator_not_loaded" and not isinstance(e.value, QuartzUnavailable)
            safe = q.move("tictactoe", way=way, board=BOARD, player=1, fallback=True, budget_us=800000,
                          budget_scope="request")
            assert safe["clipr_way"] == "direct" and safe["clipr_fallback_from"] == way
        q.configure("tictactoe", gpu_spec="bin_io_fast_unix:/nowhere", evaluator_path="model.pt")
        assert q.move("tictactoe", way="gpu", board=BOARD, player=1)["clipr_way"] == "gpu"
        for way in ("both", "cpu"):  # the server would answer as gpu: never relabelled
            with pytest.raises(QuartzError) as e:
                q.move("tictactoe", way=way, board=BOARD, player=1)
            assert e.value.code == "way_mismatch"
        q.configure("tictactoe", gpu_spec="bin_io_fast_unix:/nowhere", evaluator_path="model.pt", observer_path="o.bin")
        both = q.move("tictactoe", way="both", board=BOARD, player=1)
        assert both["clipr_way"] == "both" and both["observer_sha256"]
        with pytest.raises(QuartzError):
            q.move("tictactoe", way="gpu", board=BOARD, player=1)
        assert q.move("tictactoe", board=BOARD, player=1)["clipr_way"] == "direct"  # always available
    with server(binary, "nocuda") as q:
        with pytest.raises(QuartzError) as e:
            q.configure("tictactoe", gpu_spec="bin_io_fast_unix:/nowhere", evaluator_path="model.pt")
        assert e.value.code == "configure_prod_failed"
        assert q.move("tictactoe", way="both", board=BOARD, player=1, fallback=True)["clipr_way"] == "direct"


def test_a_failed_evaluator_call_is_typed_retried_or_replaced_by_the_direct_search(binary):
    ttt = TicTacToe()
    spec = dict(gpu_spec="bin_io_fast_unix:/nowhere", evaluator_path="model.pt")
    with server(binary, "flaky") as q:  # requests 1, 4, 7, ... with the evaluator fail once
        q.configure("tictactoe", **spec)
        with pytest.raises(QuartzError) as e:
            q.move("tictactoe", way="gpu", board=BOARD, player=1)
        assert e.value.code == "evaluator_call_failed" and q.alive
        assert q.move("tictactoe", way="gpu", board=BOARD, player=1)["clipr_retries"] == 0
        q.move("tictactoe", way="gpu", board=BOARD, player=1)
        again = q.move("tictactoe", way="gpu", board=BOARD, player=1, retries=2)  # fails once, then answers
        assert again["clipr_way"] == "gpu" and again["clipr_retries"] == 1
        player = QuartzPlayer(q, ttt, way="gpu", retries=1, seed=3)
        play_game(ttt.game, player, lowest(ttt.game))
        assert player.retried >= 1 and player.ways["gpu"] == sum(player.ways.values())
        memo = QuartzMemo(q, retries=1)
        assert memo.move("tictactoe", way="gpu", **ttt.position(position(ttt, 4)))[1] is not None
        with pytest.raises(ContractError):
            q.move("tictactoe", way="gpu", board=BOARD, player=1, retries=-1)
    with server(binary, "broken") as q:  # the evaluator never answers: retries run out
        q.configure("tictactoe", **spec)
        with pytest.raises(QuartzError) as e:
            q.move("tictactoe", way="gpu", board=BOARD, player=1, retries=2)
        assert e.value.code == "evaluator_call_failed"
        safe = q.move("tictactoe", way="gpu", board=BOARD, player=1, retries=2, fallback=True)
        assert (safe["clipr_way"], safe["clipr_fallback_from"], safe["clipr_retries"]) == ("direct", "gpu", 2)
        memo = QuartzMemo(q)
        with pytest.raises(QuartzError):  # nothing is stored for a failed call
            memo.move("tictactoe", way="gpu", **ttt.position(position(ttt, 4)))
        assert len(memo.memo) == 0


def test_errors_are_typed_and_the_server_keeps_running(binary):
    with server(binary) as q:
        cases = ((dict(board=WON, player=-1), "terminal_state"), (dict(board=BOARD, player=-1), "player_parity_mismatch"),
                 (dict(board=BOARD[:8], player=1), "invalid_board_length"), (dict(moves=[0, 0]), "invalid_moves_value"))
        for kwargs, code in cases:
            with pytest.raises(QuartzError) as e:
                q.move("tictactoe", **kwargs)
            assert e.value.code == code and not isinstance(e.value, QuartzUnavailable)
        with pytest.raises(QuartzError) as e:
            q.move("checkers", board=BOARD, player=1)
        assert e.value.code == "unknown_game" and q.alive
        assert q.move("tictactoe", moves=[0, 3, 1, 4])["move"] in (2, 5, 6, 7, 8)
        for bad in (dict(), dict(board=BOARD), dict(way="fast", board=BOARD, player=1),
                    dict(board=BOARD, player=1, controller_mode="fixed")):
            with pytest.raises(ContractError):
                q.move("tictactoe", **bad)
        with pytest.raises(ContractError):
            q.request({"cmd": "move", "komi": float("nan")})
        with pytest.raises(ContractError):
            q.request(["version"])
        assert q.alive


@pytest.mark.parametrize("fault, code", [("garbage", "bad_response"), ("exit", "server_exited"), ("hang", "timeout")])
def test_a_broken_stream_ends_the_process(binary, fault, code):
    q = server(binary, fault, timeout=0.5 if fault == "hang" else 20)
    with pytest.raises(QuartzUnavailable) as e:
        q.move("tictactoe", board=BOARD, player=1)
    assert e.value.code == code and not q.alive
    with pytest.raises(QuartzUnavailable) as e:  # a late answer can never be read as a new one
        q.request({"cmd": "version"})
    assert e.value.code == "server_exited"
    q.close()


def test_player_moves_are_checked_against_the_rules(binary):
    ttt = TicTacToe()
    with server(binary) as q:
        player = QuartzPlayer(q, ttt, iters=16, seed=3)
        for first, second in ((player, lowest(ttt.game)), (lowest(ttt.game), player)):
            result, line = play_game(ttt.game, first, second)
            assert result in (-1.0, 0.0, 1.0) and len(line) >= 5
        assert player.ways["direct"] >= 5 and sum(player.ways.values()) == player.ways["direct"]
    with server(binary, "illegal") as q:
        with pytest.raises(ContractError):
            QuartzPlayer(q, ttt)(position(ttt, 4))


def test_memo_hits_only_the_same_request(binary):
    ttt = TicTacToe()
    a, b, c = position(ttt, 0, 4, 8), position(ttt, 8, 4, 0), position(ttt, 0, 4, 2)
    assert a == b != c
    with server(binary) as q:
        memo = QuartzMemo(q)
        first, answer = memo.move("tictactoe", **ttt.position(a), iters=16, seed=5)
        sent = q.requests
        again, nothing = memo.move("tictactoe", **ttt.position(b), iters=16, seed=5)  # same position, other order
        assert answer is not None and nothing is None and first == again and q.requests == sent
        assert memo.move("tictactoe", **ttt.position(a), iters=16, seed=6)[1] is not None  # another control
        assert memo.move("tictactoe", way="cpu", **ttt.position(a), iters=16, seed=5)[1] is not None  # another way
        assert memo.stats["hits"] == 1 and memo.stats["computed"] == 3
        crowded = QuartzMemo(q, digest=lambda key: b"same")  # every key collides
        crowded.move("tictactoe", **ttt.position(a), seed=1)
        other, answer = crowded.move("tictactoe", **ttt.position(c), seed=1)
        assert answer is not None and crowded.stats["collisions"] == 1 and crowded.stats["hits"] == 0
        assert other == q.move("tictactoe", **ttt.position(c), seed=1)["move"]
        with pytest.raises(ContractError):
            QuartzPlayer(q, ttt, memo=memo, fallback=True)
    with server(binary, "drift") as q:  # an engine that does not repeat itself cannot be memoized
        checked = QuartzMemo(q, verify=1.0)
        checked.move("tictactoe", **ttt.position(a))
        with pytest.raises(CacheCorrupt):
            checked.move("tictactoe", **ttt.position(a))
        assert len(checked.memo) == 0


@real
def test_real_engine_same_position_and_safe_path(tmp_path):
    ttt = TicTacToe()
    raw = ttt.position(position(ttt, 0, 4, 8))
    with QuartzServer(REAL, cwd=tmp_path) as q:
        assert q.info["name"] == "quartz-mcts" and q.info["api_version"].startswith("1.")
        for way in ("direct", "cpu"):  # two move orders, the raw board, and a repeat: one answer
            answers = [q.move("tictactoe", way=way, moves=order, iters=64, seed=7)["move"]
                       for order in ([0, 4, 8], [8, 4, 0])]
            answers += [q.move("tictactoe", way=way, iters=64, seed=7, **raw)["move"] for _ in range(2)]
            assert len(set(answers)) == 1 and raw["board"][answers[0]] == 0, (way, answers)
        for way in ("gpu", "both"):  # no evaluator attached: the state of a host without CUDA
            with pytest.raises(QuartzError) as e:
                q.move("tictactoe", way=way, iters=64, **raw)
            assert e.value.code == "evaluator_not_loaded"
            safe = q.move("tictactoe", way=way, fallback=True, iters=64, seed=7, **raw)
            assert safe["clipr_way"] == "direct" and safe["clipr_fallback_from"] == way
        with pytest.raises(QuartzError) as e:
            q.move("tictactoe", board=WON, player=-1)
        assert e.value.code == "terminal_state" and q.alive
        memo = QuartzMemo(q, verify=1.0)  # every hit is asked again and must repeat the stored move
        player = QuartzPlayer(q, ttt, memo=memo, iters=64, seed=7)
        for _ in range(2):  # the second round replays the first and is served from the memo
            for first, second in ((player, lowest(ttt.game)), (lowest(ttt.game), player)):
                play_game(ttt.game, first, second)
        assert memo.stats["verified"] > 0 and memo.stats["hits"] == memo.stats["verified"]
        crowded = QuartzMemo(q, digest=lambda key: b"one slot")  # two positions in one slot stay apart
        for cells in ((0, 4, 8), (0, 4, 2), (0, 4, 8)):
            move, answer = crowded.move("tictactoe", iters=64, seed=7, **ttt.position(position(ttt, *cells)))
            assert answer is not None and move == q.move("tictactoe", iters=64, seed=7,
                                                         **ttt.position(position(ttt, *cells)))["move"]
        assert crowded.stats["collisions"] == 2 and crowded.stats["hits"] == 0
