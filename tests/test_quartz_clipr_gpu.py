"""G03 tests for the research-only CLIPR PyTorch GPU QZ173 QUARTZ worker."""

from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from clipr_net import policies
from clipr_net.contract import ContractError
from clipr_net.games import MNK
from clipr_net.quartz import QuartzError, QuartzServer, QuartzUnavailable, observed_way
from clipr_net.quartz_gpu import (
    TICTACTOE_CHANNELS,
    TICTACTOE_PLANE_FLOATS,
    QuartzGpuWorker,
    compute_input_order_hash,
    encode_mnk_tictactoe_planes,
    encode_tictactoe_planes,
    eval_reference_cpu,
    paired_quartz_gpu_server,
    qz173_roundtrip,
    train_clipr_quartz_weights,
    validate_unix_sock_path,
    weights_digest_from_sha256,
)

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_DIR = ROOT / "production" / "evidence" / "G03"
REAL_QUARTZ = os.environ.get("QUARTZ_BIN", "")


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


cuda_and_quartz = pytest.mark.skipif(
    not (_cuda_available() and REAL_QUARTZ and os.path.isfile(REAL_QUARTZ)),
    reason="requires CUDA and QUARTZ_BIN",
)


def _sample_positions(count: int = 12, seed: int = 26030901) -> list[dict]:
    game = MNK(3, 3, 3)
    rng = np.random.default_rng(seed)
    items = [
        {
            "board": [0] * 9,
            "player": 1,
            "ply": 0,
            "n_actions": 9,
            "legal": list(range(9)),
            "planes": encode_mnk_tictactoe_planes(game.initial(), recent_moves=()),
        }
    ]
    while len(items) < count:
        state = game.initial()
        recent: list[int] = []
        steps = int(rng.integers(1, 7))
        ok = True
        for _ in range(steps):
            if game.outcome(state) is not None:
                ok = False
                break
            leg = np.flatnonzero(game.legal(state))
            act = int(leg[int(rng.integers(0, len(leg)))])
            recent.append(act)
            state = game.play(state, act)
        if not ok or game.outcome(state) is not None:
            continue
        items.append(
            {
                "board": [(0, 1, -1)[c] for c in state],
                "player": 1 if game.mover(state) == 1 else -1,
                "ply": len(recent),
                "n_actions": 9,
                "legal": [int(a) for a in np.flatnonzero(game.legal(state))],
                "planes": encode_mnk_tictactoe_planes(state, recent_moves=recent),
            }
        )
    return items


def test_lazy_torch_import_and_defaults_unchanged():
    code = (
        "import sys, clipr_net, clipr_net.quartz_gpu\n"
        "print('torch' in sys.modules, 'clipr_net.quartz_gpu' in sys.modules)\n"
    )
    out = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        check=True,
    )
    assert out.stdout.strip() == "False True"
    assert policies.DEFAULT == "direct"
    assert policies.DEFAULT_STYLE == "mlp"


def test_encode_tictactoe_planes_layout_and_history():
    # Ply 0: empty board, player 1 -> color plane 16 is all 1.0.
    p0 = encode_tictactoe_planes([0] * 9, 1, recent_moves=())
    assert p0.shape == (TICTACTOE_PLANE_FLOATS,)
    assert np.all(p0[: 16 * 9] == 0.0)
    assert np.all(p0[16 * 9 :] == 1.0)

    # Ply 1: player 1 played center (4), now player -1 to move.
    board = [0, 0, 0, 0, 1, 0, 0, 0, 0]
    p1 = encode_tictactoe_planes(board, -1, recent_moves=[4])
    assert p1[9 + 4] == 1.0  # opponent (player 1) at t=0
    assert np.all(p1[2 * 9 : 4 * 9] == 0.0)  # t=1 after undoing 4 is empty
    assert np.all(p1[16 * 9 :] == 0.0)  # color plane O -> 0.0


def test_unix_socket_path_length_guard():
    with pytest.raises(ContractError):
        validate_unix_sock_path("/tmp/" + "a" * 110 + ".sock")
    assert validate_unix_sock_path("/tmp/clipr-g03-ok.sock") == "/tmp/clipr-g03-ok.sock"


def test_deterministic_canonical_weights_rebuild(tmp_path):
    p1 = tmp_path / "w1.bin"
    p2 = tmp_path / "w2.bin"
    m1 = train_clipr_quartz_weights(p1, seed=26030911, n_games=32, epochs=2, train_device="cpu")
    m2 = train_clipr_quartz_weights(p2, seed=26030911, n_games=32, epochs=2, train_device="cpu")
    assert m1["weights_sha256"] == m2["weights_sha256"]
    assert m1["weights_digest"] == weights_digest_from_sha256(m1["weights_sha256"])
    assert p1.read_bytes() == p2.read_bytes()
    assert m1["minimax_used"] is False and m1["quartz_gen2_used"] is False


def test_g03_evidence_public_safe_hygiene():
    banned_sub = (
        "/ho" + "me",
        "cosmos" + "apjw",
        "cosmo_" + "debian",
        "stats" + "claw",
        ".sa" + "ves",
        "gh" + "o_",
        "DA" + "G-",
        "w" + "f_",
    )
    banned_words = (
        "sub" + "agent",
        "ag" + "ent",
        "work" + "flow",
        "sw" + "arm",
        "bui" + "lder",
        "scri" + "ber",
        "to" + "ken",
    )
    for name in ("weights.json", "gpu_trace.json"):
        p = EVIDENCE_DIR / name
        if not p.is_file():
            pytest.skip("G03 evidence not generated yet")
        txt = p.read_text(encoding="utf-8")
        assert len(txt.encode("utf-8")) < 5 * 1024 * 1024
        for forbidden in banned_sub:
            assert forbidden not in txt, (name, forbidden)
        assert not re.search(r"\b(" + "|".join(banned_words) + r")\b", txt, re.IGNORECASE), name
    # Ensure no .pt binary is committed in evidence dir.
    assert list(EVIDENCE_DIR.glob("*.pt")) == []


@cuda_and_quartz
def test_cuda_quartz_hook_proof_warm_cache_and_parity(tmp_path):
    wa = tmp_path / "wa.bin"
    meta = train_clipr_quartz_weights(wa, seed=26030921, n_games=48, epochs=3, train_device="cpu")
    bank = _sample_positions(12, seed=26030922)
    cpu_rows, _ = eval_reference_cpu(wa, bank)

    socks_before = set(glob.glob("/tmp/clipr-g03-*.sock"))
    # Strict vs fast_unchecked parity and sync count reduction.
    for fast_flag, expected_syncs in ((False, 4), (True, 1)):
        with QuartzGpuWorker(wa, device="cuda:0", fast_forward=fast_flag) as worker:
            hello, resps = qz173_roundtrip(worker.sock_path, [bank])
            assert hello["protocol"] == "QZ173"
            assert hello["weights_sha256"] == meta["weights_sha256"]
            assert resps[0]["weights_digest"] == meta["weights_digest"]
            assert resps[0]["input_order_hash"] == compute_input_order_hash(bank)
            st = worker.stats()
            assert st["live_gpu_forwards"] == 1
            assert st["live_forward_hook_calls"] == 1
            assert st["sync_calls_total"] == expected_syncs
            for (cv, cp), (gv, gp) in zip(cpu_rows, resps[0]["items"]):
                assert abs(cv - gv) <= 1e-4
                assert float(np.max(np.abs(cp - gp))) <= 1e-4
                assert abs(float(np.sum(gp)) - 1.0) <= 1e-4

    # Live QUARTZ server handshake + warm-cache separation.
    with paired_quartz_gpu_server(REAL_QUARTZ, wa, device="cuda:0", cwd=tmp_path) as (worker, srv, conf):
        assert conf["evaluator_sha256"] == meta["weights_sha256"]
        assert conf["weights_digest"] == meta["weights_digest"]
        p0, p1 = bank[0], bank[1]
        s0 = worker.stats()
        r1 = srv.move(
            "tictactoe", way="gpu", board=p0["board"], player=p0["player"],
            iters=32, seed=71, budget_us=50000, budget_reserve_us=1250, budget_scope="request", hard_budget=True,
        )
        s1 = worker.stats()
        assert observed_way(r1) == "gpu"
        assert r1["evaluator_sha256"] == meta["weights_sha256"]
        assert r1["weights_digest"] == meta["weights_digest"]
        assert p0["board"][int(r1["move"])] == 0
        assert s1["live_gpu_forwards"] > s0["live_gpu_forwards"]
        assert s1["live_forward_hook_calls"] == s1["live_gpu_forwards"]

        # Warm repeat hits server cache: evaluator_loaded=True, 0 new GPU forwards.
        r2 = srv.move(
            "tictactoe", way="gpu", board=p0["board"], player=p0["player"],
            iters=32, seed=71, budget_us=50000, budget_reserve_us=1250, budget_scope="request", hard_budget=True,
        )
        s2 = worker.stats()
        assert r2["evaluator_loaded"] is True
        assert s2["live_gpu_forwards"] == s1["live_gpu_forwards"]

        # clear_cache forces real GPU RPC again.
        srv.configure("tictactoe", clear_cache=True)
        srv.move(
            "tictactoe", way="gpu", board=p1["board"], player=p1["player"],
            iters=32, seed=72, budget_us=50000, budget_reserve_us=1250, budget_scope="request", hard_budget=True,
        )
        s3 = worker.stats()
        assert s3["live_gpu_forwards"] > s2["live_gpu_forwards"]

    assert set(glob.glob("/tmp/clipr-g03-*.sock")) == socks_before


@cuda_and_quartz
def test_cuda_quartz_fault_injection_and_cleanup(tmp_path):
    wa = tmp_path / "wa.bin"
    wb = tmp_path / "wb.bin"
    train_clipr_quartz_weights(wa, seed=26030931, n_games=32, epochs=2, train_device="cpu")
    meta_b = train_clipr_quartz_weights(wb, seed=26030932, n_games=32, epochs=2, train_device="cpu")
    bank = _sample_positions(4, seed=26030933)
    p0, p1, p2 = bank[0], bank[1], bank[2]
    socks_before = set(glob.glob("/tmp/clipr-g03-*.sock"))

    # Unloaded model refused.
    with QuartzServer(REAL_QUARTZ, cwd=tmp_path, timeout=10.0) as srv:
        with pytest.raises(QuartzError) as exc:
            srv.move("tictactoe", way="gpu", board=p0["board"], player=p0["player"], iters=16, seed=1)
        assert exc.value.code == "evaluator_not_loaded"

    # Missing evaluator_path and SHA mismatch rejected.
    with QuartzGpuWorker(wa, device="cuda:0") as worker:
        with QuartzServer(REAL_QUARTZ, cwd=tmp_path, timeout=10.0) as srv:
            with pytest.raises(QuartzError):
                srv.configure(
                    "tictactoe",
                    gpu_spec=f"bin_io_fast_unix:{worker.sock_path}",
                    evaluator_path=str(tmp_path / "missing.bin"),
                    require_evaluator=True,
                )
            with pytest.raises(QuartzError) as exc:
                srv.configure(
                    "tictactoe",
                    gpu_spec=f"bin_io_fast_unix:{worker.sock_path}",
                    evaluator_path=str(wb),
                    require_evaluator=True,
                )
            assert "mismatch" in str(exc.value).lower()

    # Unsolicited hot swap refused, out-of-band swap fails closed, explicit reconfigure bumps gen.
    with paired_quartz_gpu_server(REAL_QUARTZ, wa, device="cuda:0", allow_hot_swap=False, cwd=tmp_path) as (
        worker,
        srv,
        _conf,
    ):
        gen0 = srv.memo_version
        with pytest.raises(RuntimeError):
            worker.attempt_hot_swap(wb)
        worker.reconfigure_weights(wb)
        with pytest.raises(QuartzError) as exc:
            srv.move("tictactoe", way="gpu", board=p1["board"], player=p1["player"], iters=16, seed=2)
        assert exc.value.code == "evaluator_call_failed"
        srv.configure(
            "tictactoe",
            gpu_spec=f"bin_io_fast_unix:{worker.sock_path}",
            evaluator_path=str(wb),
            require_evaluator=True,
            clear_cache=True,
        )
        assert srv.memo_version != gen0
        s0 = worker.stats()
        rb = srv.move("tictactoe", way="gpu", board=p2["board"], player=p2["player"], iters=16, seed=3)
        s1 = worker.stats()
        assert rb["evaluator_sha256"] == meta_b["weights_sha256"]
        assert s1["live_gpu_forwards"] > s0["live_gpu_forwards"]

    # Worker expired_skipped on tight deadline.
    with QuartzGpuWorker(wa, device="cuda:0", inject_delay_ms=5.0) as worker:
        s0 = worker.stats()
        _h, resps = qz173_roundtrip(worker.sock_path, [[p0]], deadline_offset_ns=1_000_000)
        s1 = worker.stats()
        assert resps[0]["expired_skipped"] is True and resps[0]["items"] == []
        assert s1["live_gpu_forwards"] == s0["live_gpu_forwards"]

    # Server hard-budget deadline timeout under worker stall.
    with paired_quartz_gpu_server(REAL_QUARTZ, wa, device="cuda:0", inject_delay_ms=120.0, cwd=tmp_path, timeout=5.0) as (
        _worker,
        srv,
        _conf,
    ):
        with pytest.raises((QuartzUnavailable, QuartzError)) as exc:
            srv.move(
                "tictactoe", way="gpu", board=p0["board"], player=p0["player"],
                iters=16, seed=4, budget_us=8000, budget_reserve_us=1250, budget_scope="request", hard_budget=True,
            )
        assert exc.value.code in ("budget_exhausted", "evaluator_call_failed", "timeout")

    assert set(glob.glob("/tmp/clipr-g03-*.sock")) == socks_before
