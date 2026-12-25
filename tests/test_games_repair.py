"""Search and QUARTZ regression cases using public contracts and controlled clocks."""

import array
import hashlib
import os
import select
import stat
import subprocess
import sys
import threading
import time
import uuid
import warnings
from pathlib import Path

import numpy as np
import pytest

import clipr_net.quartz as quartz_mod
from clipr_net.cache import CacheCorrupt
from clipr_net.contract import ContractError
from clipr_net.games import MNK, play_game
from clipr_net.quartz import QuartzError, QuartzMemo, QuartzPlayer, QuartzServer, QuartzUnavailable, TicTacToe, observed_way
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
    assert [p["budget_us"] for p in sent] == [1000, 800, 600]
    assert r["clipr_retries"] == 1 and r["clipr_way"] == "direct"
    assert r["clipr_fallback_from"] == "gpu" and q._deadline_ns is None


@pytest.mark.parametrize("error", ["evaluator_not_loaded", "evaluator_call_failed"])
def test_no_retry_or_fallback_after_expiry(monkeypatch, error):
    q, sent = controlled_server(monkeypatch, 1000, error)
    with pytest.raises(QuartzError) as err:
        q.move(GAME, way="gpu", **RAW, retries=1, fallback=True, budget_us=1000)
    assert err.value.code == "budget_exhausted" and len(sent) == 1


def test_hard_budget_refuses_baseline_and_late_soft_fallback_is_discarded(monkeypatch):
    monkeypatch.setattr("clipr_net.quartz.TRANSPORT_SLACK_NS", 0)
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


# --- R03-quartz regression coverage (C1-C10, C6b) ---

REAL = os.environ.get("QUARTZ_BIN")
DEFAULT_REAL_SHA = "09b2386a8388a69db069e0b10e6330c91f0c245d798044881b6e0794c8640400"
posix = pytest.mark.skipif(os.name != "posix", reason="POSIX child")
real_engine = pytest.mark.skipif(not REAL, reason="set QUARTZ_BIN to a QUARTZ server binary")


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_exec(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _find_token(token):
    needle = token.encode()
    if Path("/proc").is_dir():
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                cmdline = (entry / "cmdline").read_bytes()
            except OSError:
                continue
            if needle in cmdline:
                return True
        return False
    try:
        out = subprocess.run(["pgrep", "-f", "--", token], capture_output=True, text=True)
    except FileNotFoundError:
        return None
    return bool(out.stdout.strip())


def _assert_no_child(token, timeout=5.0):
    end = time.monotonic() + timeout
    while True:
        found = _find_token(token)
        if found is None:
            pytest.skip("neither /proc nor pgrep available for leftover check")
        if not found:
            return
        if time.monotonic() >= end:
            pytest.fail(f"child process with token {token} still alive after {timeout}s")
        time.sleep(0.025)


def _wait_readable(fd, timeout=5.0):
    ready, _, _ = select.select([fd], [], [], timeout)
    assert ready, f"pipe did not become readable within {timeout}s"


def _fake_wrapper(path, tag="", fault="", launch_file=None):
    prefix = f'echo "$$" > "{launch_file}"\n' if launch_file is not None else ""
    env_part = f'FAKE_QUARTZ_FAULT="{fault}" ' if fault else ""
    return _write_exec(path, f'#!/bin/sh\n# {tag}\n{prefix}{env_part}exec "{sys.executable}" "{FAKE}" "$@"\n')


@posix
def test_child_token_positive_control(tmp_path):
    token = uuid.uuid4().hex
    wrapper = _fake_wrapper(tmp_path / "srv", tag="pos")
    q = QuartzServer(wrapper, args=("--server", token))
    try:
        found = _find_token(token)
        if found is None:
            pytest.skip("neither /proc nor pgrep available for leftover check")
        assert found
    finally:
        q.close()
    _assert_no_child(token)


@posix
def test_c1_identity_frozen_after_replace(tmp_path):
    token = uuid.uuid4().hex
    first = _fake_wrapper(tmp_path / "first", tag="first")
    second = _fake_wrapper(tmp_path / "second", tag="second-different-bytes")
    link = tmp_path / "srv"
    link.symlink_to(first)
    expected = _sha256_file(first)
    with QuartzServer(link, args=("--server", token)) as q:
        link.unlink()
        link.symlink_to(second)
        assert q.identity.endswith("/" + expected)
        assert q.identity.endswith("/" + expected)
        assert q.move(GAME, **RAW)["clipr_way"] == "direct"
    _assert_no_child(token)


@posix
def test_c1_relative_path_with_dirname_runs_checked_file(tmp_path, monkeypatch):
    token = uuid.uuid4().hex
    good = _fake_wrapper(tmp_path / "sub" / "srv", tag="good")
    work = tmp_path / "work"
    _fake_wrapper(work / "sub" / "srv", tag="decoy", fault="api2")
    monkeypatch.chdir(tmp_path)
    expected = _sha256_file(good)
    with QuartzServer("sub/srv", args=("--server", token), cwd=work) as q:
        assert q.identity.endswith("/" + expected)
        assert q.move(GAME, **RAW)["clipr_way"] == "direct"
    _assert_no_child(token)


@posix
def test_c1_bare_name_runs_cwd_file_not_path(tmp_path, monkeypatch):
    token = uuid.uuid4().hex
    good = _fake_wrapper(tmp_path / "srv", tag="good")
    path_dir = tmp_path / "bin"
    _fake_wrapper(path_dir / "srv", tag="decoy", fault="api2")
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", str(path_dir))
    expected = _sha256_file(good)
    with QuartzServer("srv", args=("--server", token), cwd=work) as q:
        assert q.identity.endswith("/" + expected)
        assert q.move(GAME, **RAW)["clipr_way"] == "direct"
    _assert_no_child(token)


@posix
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores 0o111 read bit")
def test_c1_unreadable_binary_refused_with_no_binary(tmp_path):
    token = uuid.uuid4().hex
    exe = _fake_wrapper(tmp_path / "exec_only", tag="exec-only")
    exe.chmod(0o111)
    try:
        with pytest.raises(QuartzUnavailable) as err:
            QuartzServer(exe, args=("--server", token))
        assert err.value.code == "no_binary"
    finally:
        exe.chmod(0o700)
    _assert_no_child(token)


@posix
def test_c1_binary_changed_during_handshake_stops_child(tmp_path):
    token = uuid.uuid4().hex
    link = tmp_path / "srv"
    other = _fake_wrapper(tmp_path / "other", tag="replacement-bytes")
    script = _write_exec(
        tmp_path / "self_swap.py",
        f"""#!{sys.executable}
import json, os, sys
link, target = {str(link)!r}, {str(other)!r}
for line in sys.stdin:
    req = json.loads(line)
    if req.get("cmd") == "version":
        os.unlink(link)
        os.symlink(target, link)
        out = {{"api_version": "1.1", "binary": "mcts_demo", "name": "quartz-mcts", "version": "1.3.0"}}
    elif req.get("cmd") == "quit":
        break
    else:
        out = {{"controller_mode": "baseline", "move": 0}}
    sys.stdout.write(json.dumps(out) + "\\n")
    sys.stdout.flush()
""",
    )
    link.symlink_to(script)
    with pytest.raises(QuartzUnavailable) as err:
        QuartzServer(link, args=("--server", token))
    assert err.value.code == "binary_changed"
    _assert_no_child(token)


@posix
def test_c2_memo_and_player_retries_contract(tmp_path):
    token = uuid.uuid4().hex
    wrapper = _fake_wrapper(tmp_path / "srv", tag="c2")
    with QuartzServer(wrapper, args=("--server", token)) as q:
        for bad in (-1, True, False, 1.0, "1"):
            with pytest.raises(ContractError):
                QuartzMemo(q, retries=bad)
        memo = QuartzMemo(q, retries=2)
        sent = q.requests
        for val in (0, 1):
            with pytest.raises(ContractError):
                memo.move(GAME, way="direct", retries=val, **RAW)
        assert q.requests == sent
        ttt = TicTacToe()
        for bad in (1, 3, -1, True, False, 2.0):
            with pytest.raises(ContractError):
                QuartzPlayer(q, ttt, memo=memo, retries=bad)
        assert QuartzPlayer(q, ttt, memo=memo, retries=0).retries == 0
        assert QuartzPlayer(q, ttt, memo=memo, retries=2).retries == 2
    _assert_no_child(token)


def _framing_wrapper(path, mode, signal_file=None):
    return _write_exec(
        path,
        f"""#!{sys.executable}
import json, os, sys, time
mode = {mode!r}
sig = {str(signal_file) if signal_file is not None else None!r}
ver = {{"api_version": "1.1", "binary": "mcts_demo", "name": "quartz-mcts", "version": "1.3.0"}}
ok = {{"controller_mode": "baseline", "evaluator_loaded": False, "move": 0}}
err = {{"error": "boom", "error_code": "unknown_game"}}
calls = 0
for line in sys.stdin:
    req = json.loads(line)
    cmd = req.get("cmd", "move")
    if cmd == "quit":
        break
    if cmd == "version":
        if mode == "handshake_extra":
            os.write(1, (json.dumps(ver) + "\\n" + json.dumps(ok) + "\\n").encode())
        else:
            os.write(1, (json.dumps(ver) + "\\n").encode())
        continue
    calls += 1
    if mode == "extra_ok":
        os.write(1, (json.dumps(ok) + "\\n" + json.dumps(ok) + "\\n").encode())
    elif mode == "extra_err":
        os.write(1, (json.dumps(err) + "\\n" + json.dumps(ok) + "\\n").encode())
    elif mode in ("unsolicited", "eof_before_next") and calls == 1:
        os.write(1, (json.dumps(ok) + "\\n").encode())
        end = time.monotonic() + 5.0
        while not os.path.exists(sig):
            if time.monotonic() >= end:
                sys.exit(2)
            time.sleep(0.01)
        if mode == "unsolicited":
            os.write(1, (json.dumps(ok) + "\\n").encode())
        else:
            sys.exit(0)
    else:
        os.write(1, (json.dumps(ok) + "\\n").encode())
""",
    )


@posix
@pytest.mark.parametrize("mode", ["extra_ok", "extra_err"])
def test_c3_surplus_line_in_same_write_stops_server(tmp_path, mode):
    token = uuid.uuid4().hex
    wrapper = _framing_wrapper(tmp_path / f"srv_{mode}.py", mode)
    q = QuartzServer(wrapper, args=("--server", token))
    try:
        with pytest.raises(QuartzUnavailable) as err:
            q.move(GAME, **RAW)
        assert err.value.code == "bad_response" and not q.alive
    finally:
        q.close()
    _assert_no_child(token)


@posix
@pytest.mark.parametrize("mode, code", [("unsolicited", "bad_response"), ("eof_before_next", "server_exited")])
def test_c3_output_or_eof_between_requests_stops_server(tmp_path, mode, code):
    token = uuid.uuid4().hex
    sig = tmp_path / f"go_{mode}"
    wrapper = _framing_wrapper(tmp_path / f"srv_{mode}.py", mode, signal_file=sig)
    q = QuartzServer(wrapper, args=("--server", token))
    try:
        assert q.move(GAME, **RAW)["move"] == 0
        sent = q.requests
        sig.write_text("go")
        _wait_readable(q._proc.stdout.fileno(), 5.0)
        with pytest.raises(QuartzUnavailable) as err:
            q.move(GAME, **RAW)
        assert err.value.code == code and not q.alive and q.requests == sent
    finally:
        q.close()
    _assert_no_child(token)


@posix
def test_c3_surplus_line_on_handshake_is_no_handshake(tmp_path):
    token = uuid.uuid4().hex
    wrapper = _framing_wrapper(tmp_path / "srv_hs.py", "handshake_extra")
    with pytest.raises(QuartzUnavailable) as err:
        QuartzServer(wrapper, args=("--server", token))
    assert err.value.code == "no_handshake"
    _assert_no_child(token)


@pytest.mark.parametrize("bad", [
    "4", True, False, 2.5, float("nan"), None, np.bool_(True), np.array(4), 9, -1, -9,
])
def test_c4_play_game_rejects_non_integral_and_oob_actions(bad):
    game = MNK()
    calls = [0]

    def first(state):
        calls[0] += 1
        return bad if calls[0] == 1 else int(np.flatnonzero(game.legal(state))[0])

    with pytest.raises(ContractError, match="ply 0"):
        play_game(game, first, lambda s: int(np.flatnonzero(game.legal(s))[0]))
    assert calls[0] == 1


def test_c4_play_game_rejects_tensor_scalar_and_accepts_numpy_int():
    torch = pytest.importorskip("torch")
    game = MNK()
    with pytest.raises(ContractError, match="ply 0"):
        play_game(game, lambda s: torch.tensor(4), lambda s: int(np.flatnonzero(game.legal(s))[0]))
    sent = [0]

    def first(state):
        if sent[0] == 0:
            sent[0] += 1
            return np.int64(4)
        return int(np.flatnonzero(game.legal(state))[0])

    _, moves = play_game(game, first, lambda s: int(np.flatnonzero(game.legal(s))[0]))
    assert type(moves[0]) is int and moves[0] == 4


def test_c5_search_huge_c_puct_and_seconds():
    game = MNK()
    with pytest.raises(ContractError, match="c_puct must be positive and finite"):
        Search(game, lambda s: ([1.0] * 9, 0.0), c_puct=10**400)
    search = Search(game, lambda s: ([1.0] * 9, 0.0))
    with pytest.raises(ContractError, match="seconds must be positive and finite"):
        search.run(game.initial(), seconds=10**400)
    assert (search.simulations, search.evaluations, search.calls) == (0, 0, 0)


@pytest.mark.parametrize("prior", [
    None, 5, ["0.5"] * 9, [b"0.5"] * 9, [bytearray(b"0.5")] * 9, [memoryview(b"0.5")] * 9,
    [array.array("b", b"0.5")] * 9, [np.str_("0.5")] * 9, [np.bytes_(b"0.5")] * 9,
    [10**400] * 9, [1 + 0j] * 9, [np.complex128(1 + 0j)] * 9,
])
def test_c5_prior_weights_reject_invalid_without_moving_counters(prior):
    game = MNK()
    search = Search(game, lambda s: ([1.0] * 9, 0.0))
    if prior is None:
        search = Search(game, lambda s: (None, 0.0))
        with pytest.raises(ContractError, match="prior weight"):
            search.run(game.initial(), simulations=1)
        assert search.simulations == 0 and search.calls == 0 and search.evaluations == 1
        return
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ContractError, match="prior weight"):
            search.run(game.initial(), simulations=1, prior=prior)
    assert (search.simulations, search.evaluations, search.calls) == (0, 0, 0)


def test_c5_prior_generator_and_bool_weights_accepted():
    game = MNK()
    weights = [0.5, 0.5] + [0.0] * 7
    r_list = Search(game, lambda s: (weights, 0.0)).run(game.initial(), simulations=4, prior=weights)
    r_gen = Search(game, lambda s: (weights, 0.0)).run(game.initial(), simulations=4, prior=(w for w in weights))
    assert r_gen == r_list
    for bool_w in ([True, False] + [False] * 7, [np.bool_(True), np.bool_(False)] + [np.bool_(False)] * 7):
        r = Search(game, lambda s: (bool_w, 0.0)).run(game.initial(), simulations=2, prior=bool_w)
        assert r.simulations == 2


@pytest.mark.parametrize("bad_value", [
    "0.5", b"0.5", bytearray(b"0.5"), memoryview(b"0.5"), array.array("b", b"0.5"),
    np.str_("0.5"), np.bytes_(b"0.5"), 10**400, 1 + 0j, np.complex128(1 + 0j), float("nan"), float("inf"),
])
def test_c5_evaluator_value_rejects_invalid_and_preserves_float32(bad_value):
    game = MNK()
    search = Search(game, lambda s: ([1.0] * 9, bad_value))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ContractError, match="finite value"):
            search.run(game.initial(), simulations=1)
    assert search.evaluations == 1 and search.simulations == 0 and search.calls == 0


def test_c5_evaluator_value_preserves_float32_object():
    game = MNK()
    val = np.float32(0.5)
    search = Search(game, lambda s: ([1.0] * 9, val))
    node, got = search._node(game.initial())
    assert type(got) is np.float32 and got == val and len(node.prior) == 9


def test_c6_non_iterable_moves_rejected_before_send(monkeypatch):
    q, sent = controlled_server(monkeypatch, 10, "evaluator_not_loaded")
    with pytest.raises(ContractError):
        q.move(GAME, moves=123)
    assert not sent


@pytest.mark.parametrize("controls", [
    {"budget_us": 10**306},
    {"budget_us": 10**400 + 5, "budget_reserve_us": 10**400},
])
def test_c6b_huge_budget_rejected_before_send(monkeypatch, controls):
    q, sent = controlled_server(monkeypatch, 10, "evaluator_not_loaded")
    with pytest.raises(ContractError):
        q.move(GAME, way="gpu", **RAW, **controls)
    assert not sent


@posix
@pytest.mark.parametrize("bad", [
    0, -1, float("nan"), float("inf"), 10**400, 1e300, 9.3e9, threading.TIMEOUT_MAX + 1.0,
    "5", b"5", bytearray(b"5"), memoryview(b"5"), array.array("b", b"5"),
    np.str_("5"), np.bytes_(b"5"), 1 + 0j, np.complex128(1 + 0j),
])
def test_c6b_invalid_timeout_does_not_start_process(tmp_path, bad):
    token = uuid.uuid4().hex
    launch = tmp_path / f"launch_{token}"
    wrapper = _fake_wrapper(tmp_path / f"srv_{token}", tag="t", launch_file=launch)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        try:
            QuartzServer(wrapper, args=("--server", token), timeout=bad)
        except ContractError:
            pass
        except Exception as err:
            pytest.fail(f"expected ContractError for timeout={bad!r}, got {type(err).__name__}: {err}; "
                        f"launched={launch.exists()}, child_alive={_find_token(token)}")
        else:
            pytest.fail(f"expected ContractError for timeout={bad!r}")
    assert not launch.exists(), f"process launched for timeout={bad!r}"
    _assert_no_child(token)


def test_c8_outer_deadline_includes_full_budget_and_transport_slack(monkeypatch):
    assert getattr(quartz_mod, "TRANSPORT_SLACK_NS", None) == 5_000_000
    now, seen_deadlines, sent = [0], [], []
    monkeypatch.setattr("clipr_net.quartz.time.monotonic_ns", lambda: now[0])

    def make_server(step_us, fail_first=False):
        q = QuartzServer.__new__(QuartzServer)

        def request(payload):
            sent.append(payload)
            seen_deadlines.append(q._deadline_ns)
            now[0] += step_us * 1000
            if fail_first and len(sent) == 1:
                raise QuartzError("evaluator_call_failed")
            return {"controller_mode": "quartz_prod", "evaluator_loaded": True, "move": 0}

        q.request = request
        return q

    # 950 us completes inside reserve window (budget=1000, reserve=100) and is accepted.
    q = make_server(950)
    r = q.move(GAME, way="gpu", **RAW, budget_us=1000, budget_reserve_us=100)
    assert r["clipr_way"] == "gpu" and seen_deadlines[-1] == 6_000_000 and q._deadline_ns is None

    # 5000 us completes inside budget_us (1000) + TRANSPORT_SLACK_NS (5000) even with reserve=0.
    now[0] = 0
    q = make_server(5000)
    assert q.move(GAME, way="gpu", **RAW, budget_us=1000)["clipr_way"] == "gpu"

    # 6000 us hits outer_deadline_ns and is discarded as late.
    now[0] = 0
    q = make_server(6000)
    with pytest.raises(QuartzError) as err:
        q.move(GAME, way="gpu", **RAW, budget_us=1000)
    assert err.value.code == "budget_exhausted"

    # Retry sends left=50 without adding budget_reserve_us=100 back.
    now[0] = 0
    sent.clear()
    q = make_server(950, fail_first=True)
    r = q.move(GAME, way="gpu", **RAW, retries=1, budget_us=1000, budget_reserve_us=100)
    assert r["clipr_way"] == "gpu" and r["clipr_retries"] == 1 and [p["budget_us"] for p in sent] == [1000, 50]


@posix
def test_c9_weights_digest_change_bumps_memo_version(tmp_path):
    token = uuid.uuid4().hex
    wrapper = _fake_wrapper(tmp_path / "srv", tag="c9")
    with QuartzServer(wrapper, args=("--server", token)) as q:
        q.configure(GAME, gpu_spec="mock", observer_path="obs")
        q.move(GAME, way="both", **RAW)
        v1 = q.memo_version
        orig_line = q._line
        import json

        def bumped_line():
            data = json.loads(orig_line())
            data["weights_digest"] = 999
            return json.dumps(data).encode()

        q._line = bumped_line
        q.move(GAME, way="both", **RAW)
        assert q.memo_version != v1
    _assert_no_child(token)


@pytest.mark.parametrize("resp, expected", [
    ({}, None),
    ({"move": 3}, None),
    ({"controller_mode": 1, "evaluator_loaded": False}, None),
    ({"controller_mode": "quartz_prod"}, None),
    ({"controller_mode": "quartz_prod", "evaluator_loaded": 0}, None),
    ({"controller_mode": "quartz_prod", "evaluator_loaded": 1}, None),
    ({"controller_mode": "baseline"}, "direct"),
    ({"controller_mode": "legacy"}, "direct"),
    ({"controller_mode": "quartz_prod", "evaluator_loaded": False}, "cpu"),
    ({"controller_mode": "quartz_prod", "evaluator_loaded": True}, "gpu"),
    ({"controller_mode": "quartz_prod", "evaluator_loaded": True, "observer_sha256": "cd" * 32}, "both"),
])
def test_c7_observed_way_requires_mode_and_bool_loaded(resp, expected):
    assert observed_way(resp) == expected


def test_c7_move_rejects_response_without_way(monkeypatch):
    q, _ = controlled_server(monkeypatch, 10, "evaluator_not_loaded")
    q.request = lambda payload: {"move": 3}
    with pytest.raises(QuartzError) as err:
        q.move(GAME, way="cpu", **RAW)
    assert err.value.code == "way_mismatch"


@real_engine
def test_real_engine_c1_c3_c7(tmp_path, monkeypatch):
    real_path = Path(REAL).resolve()
    expected_sha = os.environ.get("QUARTZ_SHA256", DEFAULT_REAL_SHA)
    actual_sha = _sha256_file(real_path)
    assert actual_sha == expected_sha, f"real QUARTZ sha mismatch ({actual_sha} != {expected_sha}); re-record identity"
    link = tmp_path / "mcts_link"
    link.symlink_to(real_path)
    decoy = _fake_wrapper(tmp_path / "decoy", tag="decoy")
    token = uuid.uuid4().hex
    monkeypatch.chdir(tmp_path)
    with QuartzServer("mcts_link", args=("--server", token), cwd=tmp_path) as q:
        link.unlink()
        link.symlink_to(decoy)
        assert q.identity.endswith("/" + expected_sha)
        for way in ("direct", "cpu"):
            out = q.move(GAME, way=way, iters=16, seed=7, **RAW)
            assert out["clipr_way"] == observed_way(out) == way
            assert isinstance(out["controller_mode"], str) and type(out["evaluator_loaded"]) is bool
    _assert_no_child(token)
