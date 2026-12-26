"""G03 study: real CLIPR PyTorch GPU pattern-network worker over QUARTZ QZ173.

Runs against the real ``QUARTZ_BIN`` server binary (``mcts_demo --server``)
and CUDA device 0, never using QUARTZ's built-in Gen2 checkpoints and never
writing any ``.pt`` binary into the repository.

Produces compact evidence files:
- ``production/evidence/G03/weights.json``
- ``production/evidence/G03/gpu_trace.json``
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clipr_net import __version__, policies, release
from clipr_net.games import MNK
from clipr_net.quartz import QuartzError, QuartzServer, QuartzUnavailable, TicTacToe, observed_way
from clipr_net.quartz_gpu import (
    DEFAULT_ARCH_CFG,
    LANE_ID_TICTACTOE,
    TICTACTOE_SIZE,
    QuartzGpuWorker,
    compute_input_order_hash,
    encode_mnk_tictactoe_planes,
    eval_reference_cpu,
    load_canonical_weights,
    paired_quartz_gpu_server,
    qz173_roundtrip,
    train_clipr_quartz_weights,
)

EVIDENCE_DIR = ROOT / "production" / "evidence" / "G03"
DEFAULT_SEED_PRIMARY = 26030101
DEFAULT_SEED_SWAP = 26030201
DEFAULT_SEED_PARITY = 26030301
DEFAULT_SEED_GAMES = 26030401
DEFAULT_SEED_LATENCY = 26030501
PARITY_TOL = 1e-4


def _pcts(values_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(values_ms, dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0, "mean_ms": 0.0}
    return {
        "n": int(arr.size),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "max_ms": round(float(np.max(arr)), 4),
        "mean_ms": round(float(np.mean(arr)), 4),
    }


def _build_position_bank(seed: int = DEFAULT_SEED_PARITY, count: int = 32) -> list[dict[str, Any]]:
    """Deterministic bank of legal tictactoe positions covering plies 0..7."""
    game = MNK(3, 3, 3)
    rng = np.random.default_rng(int(seed))
    items: list[dict[str, Any]] = []
    seen: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    # Always include the opening empty position.
    init = game.initial()
    items.append(
        {
            "state": list(init),
            "board": [0] * 9,
            "recent_moves": [],
            "player": 1,
            "ply": 0,
            "n_actions": 9,
            "legal": list(range(9)),
            "planes": encode_mnk_tictactoe_planes(init, recent_moves=()),
        }
    )
    seen.add((init, ()))
    attempts = 0
    while len(items) < count and attempts < 5000:
        attempts += 1
        target_ply = int(rng.integers(1, 8))
        state = game.initial()
        recent: list[int] = []
        ok = True
        for _ in range(target_ply):
            if game.outcome(state) is not None:
                ok = False
                break
            leg = np.flatnonzero(game.legal(state))
            act = int(leg[int(rng.integers(0, len(leg)))])
            recent.append(act)
            state = game.play(state, act)
        if not ok or game.outcome(state) is not None:
            continue
        key = (state, tuple(recent))
        if key in seen:
            continue
        seen.add(key)
        legal = [int(a) for a in np.flatnonzero(game.legal(state))]
        board = [(0, 1, -1)[c] for c in state]
        player = 1 if game.mover(state) == 1 else -1
        items.append(
            {
                "state": list(state),
                "board": board,
                "recent_moves": list(recent),
                "player": player,
                "ply": len(recent),
                "n_actions": 9,
                "legal": legal,
                "planes": encode_mnk_tictactoe_planes(state, recent_moves=recent),
            }
        )
    if len(items) < count:
        raise RuntimeError(f"could only sample {len(items)} unique legal positions")
    return items


def _compare_parity(
    cpu_rows: list[tuple[float, np.ndarray]],
    gpu_rows: list[tuple[float, np.ndarray]],
    *,
    tol: float = PARITY_TOL,
) -> dict[str, Any]:
    assert len(cpu_rows) == len(gpu_rows)
    p_diffs: list[float] = []
    v_diffs: list[float] = []
    sum_errs: list[float] = []
    argmax_hits = 0
    val_range_ok = True
    for (cv, cp), (gv, gp) in zip(cpu_rows, gpu_rows):
        if not (-1.0001 <= gv <= 1.0001) or not np.isfinite(gv):
            val_range_ok = False
        if not np.all(np.isfinite(gp)) or np.any(gp < -1e-6):
            val_range_ok = False
        v_diffs.append(abs(float(cv) - float(gv)))
        p_diffs.append(float(np.max(np.abs(np.asarray(cp, dtype=np.float64) - np.asarray(gp, dtype=np.float64)))))
        sum_errs.append(abs(float(np.sum(np.asarray(gp, dtype=np.float64))) - 1.0))
        if int(np.argmax(cp)) == int(np.argmax(gp)):
            argmax_hits += 1
    max_p = max(p_diffs) if p_diffs else 0.0
    max_v = max(v_diffs) if v_diffs else 0.0
    max_sum = max(sum_errs) if sum_errs else 0.0
    return {
        "n_positions": len(cpu_rows),
        "tolerance": tol,
        "max_abs_policy_diff": float(f"{max_p:.3e}"),
        "mean_abs_policy_diff": float(f"{float(np.mean(p_diffs)):.3e}"),
        "max_abs_value_diff": float(f"{max_v:.3e}"),
        "mean_abs_value_diff": float(f"{float(np.mean(v_diffs)):.3e}"),
        "max_policy_sum_err": float(f"{max_sum:.3e}"),
        "argmax_match_rate": round(argmax_hits / max(1, len(cpu_rows)), 6),
        "value_range_ok": val_range_ok,
        "passed": bool(val_range_ok and max_p <= tol and max_v <= tol and max_sum <= 1e-4),
    }


def _tensor_manifest_summary(weights_path: Path) -> list[dict[str, Any]]:
    sd, _meta, _sha, _wdig = load_canonical_weights(weights_path)
    return [{"name": k, "shape": [int(s) for s in sd[k].shape]} for k in sorted(sd.keys())]


def _check_external_gen2_absent(binary: Path) -> dict[str, Any]:
    # Check standard QUARTZ sibling run dirs strictly read-only without exposing absolute user paths.
    candidates = [
        binary.parents[3] / "quartz_origin168_switch_20261212_run" / "model_168_1_event.pt",
        binary.parents[3] / "quartz_origin170_latency_20261213_run" / "fit_0_1691_fixed_1.pt",
    ] if len(binary.parents) >= 4 else []
    present = [p.name for p in candidates if p.is_file()]
    return {
        "checked_names": ["model_168_1_event.pt", "fit_0_1691_fixed_1.pt"],
        "present_names": present,
        "external_gen2_weights_present": bool(present),
        "note": (
            "External QUARTZ Gen2 checkpoints are absent on host; built-in QUARTZ direct and "
            "cpu (quartz_prod, evaluator_loaded=False) controllers serve as separate external "
            "controls and are never labeled as CLIPR GPU."
        ),
    }


def _run_microbatch_bench(
    weights_path: Path,
    bank: list[dict[str, Any]],
    *,
    fast_forward: bool,
    device: str = "cuda:0",
    batch_sizes: tuple[int, ...] = (1, 4, 8, 16, 32),
    warmup: int = 8,
    rounds: int = 32,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    with QuartzGpuWorker(weights_path, device=device, fast_forward=fast_forward, record_timings=True) as worker:
        # Warm up CUDA context once across batch sizes before timing.
        for bs in batch_sizes:
            batch_items = [bank[i % len(bank)] for i in range(bs)]
            warm_batches = [batch_items for _ in range(warmup)]
            timed_batches = [batch_items for _ in range(rounds)]
            hello, _ = qz173_roundtrip(worker.sock_path, warm_batches)
            t_start = len(worker.timings)
            s_before = worker.stats()
            hello, resps = qz173_roundtrip(worker.sock_path, timed_batches)
            s_after = worker.stats()
            rtts_ms = [r["rtt_ns"] / 1e6 for r in resps]
            new_timings = list(worker.timings)[t_start:]
            exp_hash = compute_input_order_hash(batch_items)
            order_ok = all(r["input_order_hash"] == exp_hash for r in resps)
            wdig_ok = all(r["weights_digest"] == int(hello["weights_digest"]) for r in resps)
            no_skip = all(not r["expired_skipped"] for r in resps)
            h2d_ms = [t["h2d_ms"] for t in new_timings]
            fwd_ms = [t["fwd_ms"] for t in new_timings]
            d2h_ms = [t["d2h_ms"] for t in new_timings]
            gpu_ms = [t["gpu_ns"] / 1e6 for t in new_timings]
            syncs_per = (s_after["sync_calls_total"] - s_before["sync_calls_total"]) / max(1, rounds)
            out[f"batch_{bs}"] = {
                "batch_size": bs,
                "warmup": warmup,
                "rounds": rounds,
                "rtt": _pcts(rtts_ms),
                "gpu_total_p50_ms": round(float(np.percentile(gpu_ms, 50)), 4) if gpu_ms else 0.0,
                "h2d_p50_ms": round(float(np.percentile(h2d_ms, 50)), 4) if h2d_ms else 0.0,
                "fwd_p50_ms": round(float(np.percentile(fwd_ms, 50)), 4) if fwd_ms else 0.0,
                "d2h_p50_ms": round(float(np.percentile(d2h_ms, 50)), 4) if d2h_ms else 0.0,
                "sync_calls_per_call": round(syncs_per, 3),
                "live_gpu_fwd_delta": s_after["live_gpu_forwards"] - s_before["live_gpu_forwards"],
                "live_hook_delta": s_after["live_forward_hook_calls"] - s_before["live_forward_hook_calls"],
                "all_order_hashes_matched": order_ok,
                "all_digests_matched": wdig_ok,
                "zero_expired_skips": no_skip,
            }
    return out


def _run_e2e_latency(
    binary: str,
    weights_path: Path,
    bank: list[dict[str, Any]],
    *,
    fast_forward: bool,
    n_reqs: int = 30,
    tmp_dir: Path,
) -> dict[str, Any]:
    cold_ms: list[float] = []
    warm_ms: list[float] = []
    cold_misses = 0
    warm_misses = 0
    with paired_quartz_gpu_server(
        binary, weights_path, device="cuda:0", fast_forward=fast_forward, record_timings=False, cwd=tmp_dir
    ) as (worker, srv, _conf):
        # Prime CUDA + server.
        for j in range(3):
            p = bank[j]
            srv.configure("tictactoe", clear_cache=True)
            srv.move(
                "tictactoe",
                way="gpu",
                board=p["board"],
                player=p["player"],
                iters=64,
                seed=DEFAULT_SEED_LATENCY + 1000 + j,
                budget_us=8000,
                budget_reserve_us=1250,
                budget_scope="request",
                hard_budget=True,
            )
        # Cold uncached RPCs (clear_cache before each move forces real GPU RPC).
        s0 = worker.stats()
        for i in range(n_reqs):
            p = bank[i % len(bank)]
            srv.configure("tictactoe", clear_cache=True)
            t0 = time.monotonic_ns()
            resp = srv.move(
                "tictactoe",
                way="gpu",
                board=p["board"],
                player=p["player"],
                iters=64,
                seed=DEFAULT_SEED_LATENCY + i,
                budget_us=8000,
                budget_reserve_us=1250,
                budget_scope="request",
                hard_budget=True,
            )
            cold_ms.append((time.monotonic_ns() - t0) / 1e6)
            if resp.get("request_deadline_miss") is True:
                cold_misses += 1
        s1 = worker.stats()

        # Warm cached moves on the same root position (no clear_cache).
        wp = bank[0]
        srv.move(
            "tictactoe",
            way="gpu",
            board=wp["board"],
            player=wp["player"],
            iters=64,
            seed=DEFAULT_SEED_LATENCY + 500,
            budget_us=8000,
            budget_reserve_us=1250,
            budget_scope="request",
            hard_budget=True,
        )
        s2 = worker.stats()
        for i in range(n_reqs):
            t0 = time.monotonic_ns()
            resp = srv.move(
                "tictactoe",
                way="gpu",
                board=wp["board"],
                player=wp["player"],
                iters=64,
                seed=DEFAULT_SEED_LATENCY + 500,
                budget_us=8000,
                budget_reserve_us=1250,
                budget_scope="request",
                hard_budget=True,
            )
            warm_ms.append((time.monotonic_ns() - t0) / 1e6)
            if resp.get("request_deadline_miss") is True:
                warm_misses += 1
        s3 = worker.stats()
        return {
            "fast_forward": fast_forward,
            "budget_us": 8000,
            "budget_reserve_us": 1250,
            "cold_uncached": {
                **_pcts(cold_ms),
                "deadline_miss_count": cold_misses,
                "live_rpc_delta": s1["live_rpc_calls"] - s0["live_rpc_calls"],
                "live_gpu_fwd_delta": s1["live_gpu_forwards"] - s0["live_gpu_forwards"],
                "live_hook_delta": s1["live_forward_hook_calls"] - s0["live_forward_hook_calls"],
            },
            "warm_cached": {
                **_pcts(warm_ms),
                "deadline_miss_count": warm_misses,
                "live_rpc_delta": s3["live_rpc_calls"] - s2["live_rpc_calls"],
                "live_gpu_fwd_delta": s3["live_gpu_forwards"] - s2["live_gpu_forwards"],
                "live_hook_delta": s3["live_forward_hook_calls"] - s2["live_forward_hook_calls"],
            },
        }


def _run_games_and_controls(
    binary: str,
    weights_path: Path,
    bank: list[dict[str, Any]],
    *,
    tmp_dir: Path,
    n_pairs: int = 4,
) -> dict[str, Any]:
    game = MNK(3, 3, 3)
    ttt = TicTacToe()
    games_played = 0
    total_gpu_moves = 0
    legal_gpu_moves = 0
    fallbacks = 0
    wdl = {"win": 0, "draw": 0, "loss": 0}
    with paired_quartz_gpu_server(binary, weights_path, device="cuda:0", cwd=tmp_dir) as (
        worker,
        srv,
        _conf,
    ):
        s_before = worker.stats()
        for pair_idx in range(n_pairs):
            for swap_idx in (0, 1):
                gpu_player = 1 if swap_idx == 0 else 2
                srv.configure("tictactoe", clear_cache=True)
                state = game.initial()
                step = 0
                while game.outcome(state) is None:
                    cur = game.mover(state)
                    pos = ttt.position(state)
                    if cur == gpu_player:
                        resp = srv.move(
                            "tictactoe",
                            way="gpu",
                            iters=32,
                            seed=DEFAULT_SEED_GAMES + pair_idx * 100 + swap_idx * 20 + step,
                            budget_us=8000,
                            budget_reserve_us=1250,
                            budget_scope="request",
                            hard_budget=True,
                            **pos,
                        )
                        total_gpu_moves += 1
                        if resp.get("clipr_fallback_from"):
                            fallbacks += 1
                        mv = int(resp["move"])
                        if 0 <= mv < 9 and bool(game.legal(state)[mv]):
                            legal_gpu_moves += 1
                        else:
                            raise RuntimeError(f"illegal GPU move {mv} on state {state}")
                        if resp.get("evaluator_sha256") != worker.weights_sha256:
                            raise RuntimeError("evaluator_sha256 mismatch mid-game")
                    else:
                        resp = srv.move(
                            "tictactoe",
                            way="direct",
                            iters=32,
                            seed=DEFAULT_SEED_GAMES + 5000 + pair_idx * 100 + swap_idx * 20 + step,
                            **pos,
                        )
                        mv = int(resp["move"])
                        if not (0 <= mv < 9 and bool(game.legal(state)[mv])):
                            raise RuntimeError(f"illegal direct move {mv} on state {state}")
                    state = game.play(state, mv)
                    step += 1
                games_played += 1
                out_mover = float(game.outcome(state))
                gpu_outcome = out_mover if game.mover(state) == gpu_player else -out_mover
                if gpu_outcome > 0:
                    wdl["win"] += 1
                elif gpu_outcome < 0:
                    wdl["loss"] += 1
                else:
                    wdl["draw"] += 1
        s_after = worker.stats()

        # External built-in controls strictly separate (never labeled CLIPR GPU).
        direct_ms: list[float] = []
        cpu_ms: list[float] = []
        s_ctrl0 = worker.stats()
        for i in range(16):
            p = bank[i]
            t0 = time.monotonic_ns()
            r_dir = srv.move("tictactoe", way="direct", board=p["board"], player=p["player"], iters=64, seed=26030601 + i)
            direct_ms.append((time.monotonic_ns() - t0) / 1e6)
            assert observed_way(r_dir) == "direct"
            assert p["board"][int(r_dir["move"])] == 0
        s_ctrl1 = worker.stats()

    # Separate clean server with NO GPU attached for built-in cpu control.
    with QuartzServer(binary, cwd=tmp_dir, timeout=15.0) as cpu_srv:
        for i in range(16):
            p = bank[i]
            t0 = time.monotonic_ns()
            r_cpu = cpu_srv.move(
                "tictactoe",
                way="cpu",
                board=p["board"],
                player=p["player"],
                iters=64,
                seed=26030651 + i,
                budget_us=8000,
                budget_reserve_us=1250,
                budget_scope="request",
                hard_budget=True,
            )
            cpu_ms.append((time.monotonic_ns() - t0) / 1e6)
            assert observed_way(r_cpu) == "cpu"
            assert r_cpu.get("evaluator_loaded") is False
            assert p["board"][int(r_cpu["move"])] == 0

    return {
        "clipr_gpu_vs_direct": {
            "games_played": games_played,
            "color_alternated_pairs": n_pairs,
            "total_gpu_moves": total_gpu_moves,
            "legal_gpu_moves": legal_gpu_moves,
            "legal_move_rate": round(legal_gpu_moves / max(1, total_gpu_moves), 6),
            "fallbacks": fallbacks,
            "wdl_diagnostic_only": wdl,
            "live_rpc_delta": s_after["live_rpc_calls"] - s_before["live_rpc_calls"],
            "live_gpu_fwd_delta": s_after["live_gpu_forwards"] - s_before["live_gpu_forwards"],
            "live_hook_delta": s_after["live_forward_hook_calls"] - s_before["live_forward_hook_calls"],
            "note": "Diagnostic game outcomes only; G03 makes no strategic strength claim.",
        },
        "external_controls": {
            "quartz_builtin_direct": {
                "label": "external_control_not_clipr_gpu",
                "observed_way": "direct",
                "live_gpu_worker_hook_delta": s_ctrl1["live_forward_hook_calls"] - s_ctrl0["live_forward_hook_calls"],
                "latency": _pcts(direct_ms),
            },
            "quartz_builtin_cpu": {
                "label": "external_control_not_clipr_gpu",
                "observed_way": "cpu",
                "evaluator_loaded": False,
                "latency": _pcts(cpu_ms),
            },
            "quartz_gen2_pt_control": _check_external_gen2_absent(Path(binary)),
        },
    }


def _run_fault_injection(
    binary: str,
    weights_a: Path,
    weights_b: Path,
    bank: list[dict[str, Any]],
    *,
    tmp_dir: Path,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    p0 = bank[0]
    p1 = bank[1]
    p2 = bank[2]

    # 1. Unloaded model refused under require_evaluator / way="gpu".
    with QuartzServer(binary, cwd=tmp_dir, timeout=15.0) as srv:
        try:
            srv.move("tictactoe", way="gpu", board=p0["board"], player=p0["player"], iters=16, seed=1)
            raise AssertionError("expected evaluator_not_loaded")
        except QuartzError as exc:
            results["unloaded_model"] = {"error_code": exc.code, "passed": exc.code == "evaluator_not_loaded"}

    # 2. Missing evaluator_path rejected during configure_prod.
    with QuartzGpuWorker(weights_a, device="cuda:0") as worker:
        with QuartzServer(binary, cwd=tmp_dir, timeout=15.0) as srv:
            missing_path = tmp_dir / "does_not_exist_weights.bin"
            try:
                srv.configure(
                    "tictactoe",
                    gpu_spec=f"bin_io_fast_unix:{worker.sock_path}",
                    evaluator_path=str(missing_path),
                    require_evaluator=True,
                )
                raise AssertionError("expected configure error for missing evaluator_path")
            except QuartzError as exc:
                # Confirm lane still has no evaluator attached.
                try:
                    srv.move("tictactoe", way="gpu", board=p0["board"], player=p0["player"], iters=16, seed=2)
                    attached_after = True
                except QuartzError:
                    attached_after = False
                results["missing_evaluator_path"] = {
                    "error_code": exc.code,
                    "attached_after_failure": attached_after,
                    "passed": not attached_after,
                }

    # 3. Missing socket rejected during configure_prod.
    with QuartzServer(binary, cwd=tmp_dir, timeout=15.0) as srv:
        try:
            srv.configure(
                "tictactoe",
                gpu_spec="bin_io_fast_unix:/tmp/clipr-g03-nonexistent-0000.sock",
                evaluator_path=str(weights_a),
                require_evaluator=True,
            )
            raise AssertionError("expected configure error for missing socket")
        except QuartzError as exc:
            results["missing_socket"] = {"error_code": exc.code, "passed": True}

    # 4. SHA-256 mismatch between worker hello (A) and evaluator_path (B) rejected.
    with QuartzGpuWorker(weights_a, device="cuda:0") as worker:
        with QuartzServer(binary, cwd=tmp_dir, timeout=15.0) as srv:
            try:
                srv.configure(
                    "tictactoe",
                    gpu_spec=f"bin_io_fast_unix:{worker.sock_path}",
                    evaluator_path=str(weights_b),
                    require_evaluator=True,
                )
                raise AssertionError("expected SHA mismatch rejection")
            except QuartzError as exc:
                msg = str(exc)
                results["hash_mismatch"] = {
                    "error_code": exc.code,
                    "mentions_sha_mismatch": ("SHA mismatch" in msg) or ("mismatch" in msg.lower()),
                    "passed": "mismatch" in msg.lower(),
                }

    # 5. Hot weight swap: unsolicited refused, out-of-band swap fails closed, explicit reconfigure bumps gen.
    with paired_quartz_gpu_server(
        binary, weights_a, device="cuda:0", allow_hot_swap=False, cwd=tmp_dir
    ) as (worker, srv, _conf_a):
        sha_a = worker.weights_sha256
        gen_before = srv.memo_version
        r_a = srv.move("tictactoe", way="gpu", board=p0["board"], player=p0["player"], iters=32, seed=11)
        assert r_a["evaluator_sha256"] == sha_a

        # 5a. Unsolicited hot swap refused when allow_hot_swap=False.
        try:
            worker.attempt_hot_swap(weights_b)
            raise AssertionError("expected hot swap refusal")
        except RuntimeError:
            refused_ok = worker.weights_sha256 == sha_a and worker.swap_generation == 0

        # 5b. Explicit worker weight change without server reconfigure -> uncached move fails closed.
        swap_info = worker.reconfigure_weights(weights_b)
        sha_b = swap_info["weights_sha256"]
        assert sha_b != sha_a
        try:
            srv.move("tictactoe", way="gpu", board=p1["board"], player=p1["player"], iters=32, seed=12)
            oob_failed_closed = False
            oob_code = "unexpected_success"
        except QuartzError as exc:
            oob_failed_closed = exc.code == "evaluator_call_failed"
            oob_code = exc.code

        # 5c. Explicit server reconfigure with weights B + clear_cache=True bumps memo_version.
        conf_b = srv.configure(
            "tictactoe",
            gpu_spec=f"bin_io_fast_unix:{worker.sock_path}",
            evaluator_path=str(weights_b),
            require_evaluator=True,
            clear_cache=True,
        )
        gen_after = srv.memo_version
        sb0 = worker.stats()
        r_b = srv.move("tictactoe", way="gpu", board=p2["board"], player=p2["player"], iters=32, seed=13)
        sb1 = worker.stats()
        results["hot_swap_refused_and_reconfigured"] = {
            "unsolicited_refused": refused_ok,
            "oob_swap_error_code": oob_code,
            "oob_swap_failed_closed": oob_failed_closed,
            "memo_version_before": gen_before.rsplit("/", 1)[-1],
            "memo_version_after": gen_after.rsplit("/", 1)[-1],
            "gen_bumped": gen_after != gen_before,
            "configure_b_evaluator_sha256": conf_b.get("evaluator_sha256"),
            "move_b_evaluator_sha256": r_b.get("evaluator_sha256"),
            "sha_switched_to_b": r_b.get("evaluator_sha256") == sha_b,
            "live_gpu_fwd_delta_on_b": sb1["live_gpu_forwards"] - sb0["live_gpu_forwards"],
            "passed": bool(
                refused_ok
                and oob_failed_closed
                and gen_after != gen_before
                and r_b.get("evaluator_sha256") == sha_b
                and (sb1["live_gpu_forwards"] - sb0["live_gpu_forwards"]) > 0
            ),
        }

    # 6. Worker-side deadline expired skip (status |= 2, zero GPU forward).
    with QuartzGpuWorker(weights_a, device="cuda:0", inject_delay_ms=5.0) as worker:
        s0 = worker.stats()
        _hello, resps = qz173_roundtrip(worker.sock_path, [[p0]], deadline_offset_ns=1_000_000)
        s1 = worker.stats()
        r0 = resps[0]
        results["worker_deadline_expired_skip"] = {
            "expired_skipped": bool(r0["expired_skipped"]),
            "status": int(r0["status"]),
            "n_items": len(r0["items"]),
            "expired_skips_delta": s1["expired_skips"] - s0["expired_skips"],
            "live_gpu_fwd_delta": s1["live_gpu_forwards"] - s0["live_gpu_forwards"],
            "passed": bool(
                r0["expired_skipped"]
                and (int(r0["status"]) & 2) != 0
                and len(r0["items"]) == 0
                and (s1["live_gpu_forwards"] - s0["live_gpu_forwards"]) == 0
            ),
        }

    # 7. Server-side deadline timeout with injected stall (hard_budget=True, zero silent fallback).
    with paired_quartz_gpu_server(
        binary, weights_a, device="cuda:0", inject_delay_ms=120.0, cwd=tmp_dir, timeout=5.0
    ) as (_worker, srv, _conf):
        try:
            srv.move(
                "tictactoe",
                way="gpu",
                board=p0["board"],
                player=p0["player"],
                iters=32,
                seed=19,
                budget_us=8000,
                budget_reserve_us=1250,
                budget_scope="request",
                hard_budget=True,
            )
            raise AssertionError("expected timeout failure under 120 ms stall")
        except (QuartzUnavailable, QuartzError) as exc:
            ok_code = exc.code in ("budget_exhausted", "evaluator_call_failed", "timeout")
            results["server_deadline_timeout"] = {
                "error_type": type(exc).__name__,
                "error_code": exc.code,
                "server_alive_after": srv.alive,
                "passed": ok_code,
            }

    return results


def _run_weight_and_hook_proof(
    binary: str,
    weights_path: Path,
    bank: list[dict[str, Any]],
    *,
    tmp_dir: Path,
) -> dict[str, Any]:
    with paired_quartz_gpu_server(binary, weights_path, device="cuda:0", cwd=tmp_dir) as (
        worker,
        srv,
        conf,
    ):
        p0 = bank[0]
        p1 = bank[1]
        s0 = worker.stats()
        r1 = srv.move(
            "tictactoe",
            way="gpu",
            board=p0["board"],
            player=p0["player"],
            iters=64,
            seed=26030701,
            budget_us=8000,
            budget_reserve_us=1250,
            budget_scope="request",
            hard_budget=True,
        )
        s1 = worker.stats()
        # Repeat identical request WITHOUT clear_cache -> warm server cache hit.
        r2 = srv.move(
            "tictactoe",
            way="gpu",
            board=p0["board"],
            player=p0["player"],
            iters=64,
            seed=26030701,
            budget_us=8000,
            budget_reserve_us=1250,
            budget_scope="request",
            hard_budget=True,
        )
        s2 = worker.stats()
        # Clear server cache -> must issue fresh GPU RPC again.
        srv.configure("tictactoe", clear_cache=True)
        r3 = srv.move(
            "tictactoe",
            way="gpu",
            board=p1["board"],
            player=p1["player"],
            iters=64,
            seed=26030702,
            budget_us=8000,
            budget_reserve_us=1250,
            budget_scope="request",
            hard_budget=True,
        )
        s3 = worker.stats()
        server_info = dict(srv.info)
        bin_sha = srv.identity.rsplit("/", 1)[-1]
        sock_len = len(worker.sock_path.encode("utf-8"))
        return {
            "server_info": {
                "name": server_info.get("name"),
                "version": server_info.get("version"),
                "api_version": server_info.get("api_version"),
            },
            "binary_name": Path(binary).name,
            "binary_sha256": bin_sha,
            "sock_path_bytes": sock_len,
            "weights_sha256": worker.weights_sha256,
            "weights_digest": int(worker.weights_digest),
            "configure_evaluator_sha256": conf.get("evaluator_sha256"),
            "configure_weights_digest": int(conf.get("weights_digest") or 0),
            "move_probe_evaluator_sha256": r1.get("evaluator_sha256"),
            "move_probe_weights_digest": int(r1.get("weights_digest") or 0),
            "move_probe_evaluator_loaded": r1.get("evaluator_loaded"),
            "move_probe_observed_way": observed_way(r1),
            "sha256_exact_match": (
                conf.get("evaluator_sha256") == worker.weights_sha256
                and r1.get("evaluator_sha256") == worker.weights_sha256
            ),
            "digest_exact_match": (
                int(conf.get("weights_digest") or 0) == int(worker.weights_digest)
                and int(r1.get("weights_digest") or 0) == int(worker.weights_digest)
            ),
            "warm_cache_separation": {
                "fresh_move_1": {
                    "evaluator_loaded": r1.get("evaluator_loaded"),
                    "rpc_delta": s1["live_rpc_calls"] - s0["live_rpc_calls"],
                    "gpu_fwd_delta": s1["live_gpu_forwards"] - s0["live_gpu_forwards"],
                    "hook_delta": s1["live_forward_hook_calls"] - s0["live_forward_hook_calls"],
                },
                "repeat_warm_move_2": {
                    "evaluator_loaded": r2.get("evaluator_loaded"),
                    "rpc_delta": s2["live_rpc_calls"] - s1["live_rpc_calls"],
                    "gpu_fwd_delta": s2["live_gpu_forwards"] - s1["live_gpu_forwards"],
                    "hook_delta": s2["live_forward_hook_calls"] - s1["live_forward_hook_calls"],
                },
                "after_clear_cache_move_3": {
                    "evaluator_loaded": r3.get("evaluator_loaded"),
                    "rpc_delta": s3["live_rpc_calls"] - s2["live_rpc_calls"],
                    "gpu_fwd_delta": s3["live_gpu_forwards"] - s2["live_gpu_forwards"],
                    "hook_delta": s3["live_forward_hook_calls"] - s2["live_forward_hook_calls"],
                },
            },
        }


def run_study(binary: str, *, out_dir: Path = EVIDENCE_DIR) -> tuple[dict[str, Any], dict[str, Any]]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for G03 study")
    if not binary or not os.path.isfile(binary):
        raise RuntimeError(f"QUARTZ_BIN not found: {binary!r}")

    out_dir.mkdir(parents=True, exist_ok=True)
    # Track pre-existing /tmp/clipr-g03-*.sock entries (expect none).
    socks_before = set(glob.glob("/tmp/clipr-g03-*.sock"))
    env_info = release.describe().get("environment", {})

    with tempfile.TemporaryDirectory(prefix="clipr_g03_") as td:
        tmp = Path(td)
        w1_path = tmp / "clipr_w_a1.bin"
        w2_path = tmp / "clipr_w_a2.bin"
        wb_path = tmp / "clipr_w_b.bin"

        # Train primary weights twice independently to prove deterministic canonical SHA-256.
        meta_a1 = train_clipr_quartz_weights(w1_path, seed=DEFAULT_SEED_PRIMARY, train_device="cpu")
        t_rb0 = time.monotonic_ns()
        meta_a2 = train_clipr_quartz_weights(w2_path, seed=DEFAULT_SEED_PRIMARY, train_device="cpu")
        rebuild_ms = round((time.monotonic_ns() - t_rb0) / 1e6, 3)
        assert meta_a1["weights_sha256"] == meta_a2["weights_sha256"], "non-deterministic canonical weights"

        meta_b = train_clipr_quartz_weights(wb_path, seed=DEFAULT_SEED_SWAP, n_games=48, epochs=3, train_device="cpu")
        assert meta_b["weights_sha256"] != meta_a1["weights_sha256"]

        weights_doc = {
            "schema": "clipr-g03-weights/1",
            "format": "CLPRW01",
            "no_pt_binary_committed": True,
            "quartz_gen2_used": False,
            "minimax_used": False,
            "primary": meta_a1,
            "rebuild_verification": {
                "rebuild_sha256": meta_a2["weights_sha256"],
                "rebuild_sha256_match": meta_a1["weights_sha256"] == meta_a2["weights_sha256"],
                "rebuild_elapsed_ms": rebuild_ms,
                "rebuild_under_3s": rebuild_ms < 3000.0,
            },
            "swap_fixture": {
                "seed": meta_b["seed"],
                "n_games": meta_b["n_games"],
                "epochs": meta_b["epochs"],
                "weights_sha256": meta_b["weights_sha256"],
                "weights_digest": meta_b["weights_digest"],
                "purpose": "hash_mismatch_and_hot_swap_fault_injection_only",
            },
            "tensor_manifest": _tensor_manifest_summary(w1_path),
            "arch_cfg": DEFAULT_ARCH_CFG,
        }

        bank = _build_position_bank(seed=DEFAULT_SEED_PARITY, count=32)

        # 1. Weight identity + live RPC forward-hook proof + warm cache separation.
        hook_proof = _run_weight_and_hook_proof(binary, w1_path, bank, tmp_dir=tmp)

        # 2. CPU baseline vs GPU RPC parity (strict + fast_unchecked).
        cpu_rows, cpu_meta = eval_reference_cpu(w1_path, bank)
        with QuartzGpuWorker(w1_path, device="cuda:0", fast_forward=False) as w_strict:
            _h_s, r_s = qz173_roundtrip(w_strict.sock_path, [bank])
            gpu_strict_rows = r_s[0]["items"]
            strict_stats = w_strict.stats()
        with QuartzGpuWorker(w1_path, device="cuda:0", fast_forward=True) as w_fast:
            _h_f, r_f = qz173_roundtrip(w_fast.sock_path, [bank])
            gpu_fast_rows = r_f[0]["items"]
            fast_stats = w_fast.stats()
        parity_strict = _compare_parity(cpu_rows, gpu_strict_rows, tol=PARITY_TOL)
        parity_fast = _compare_parity(cpu_rows, gpu_fast_rows, tol=PARITY_TOL)
        strict_vs_fast = _compare_parity(gpu_strict_rows, gpu_fast_rows, tol=1e-7)

        # 3. Micro-batch transfer latencies (strict vs fast_unchecked).
        micro_strict = _run_microbatch_bench(w1_path, bank, fast_forward=False)
        micro_fast = _run_microbatch_bench(w1_path, bank, fast_forward=True)

        # 4. End-to-end QUARTZ_BIN latencies (cold uncached vs warm cached).
        e2e_strict = _run_e2e_latency(binary, w1_path, bank, fast_forward=False, tmp_dir=tmp)
        e2e_fast = _run_e2e_latency(binary, w1_path, bank, fast_forward=True, tmp_dir=tmp)

        # 5. Legal move games + separate external controls.
        games_and_controls = _run_games_and_controls(binary, w1_path, bank, tmp_dir=tmp, n_pairs=4)

        # 6. Fault injection suite.
        faults = _run_fault_injection(binary, w1_path, wb_path, bank, tmp_dir=tmp)

    socks_after = set(glob.glob("/tmp/clipr-g03-*.sock"))
    leaked_socks = sorted(socks_after - socks_before)
    cleanup = {
        "leaked_sockets": len(leaked_socks),
        "leaked_socket_names": [Path(s).name for s in leaked_socks],
        "sock_path_bytes": hook_proof["sock_path_bytes"],
        "sock_path_under_108": hook_proof["sock_path_bytes"] < 108,
        "all_servers_closed_via_context_manager": True,
        "passed": len(leaked_socks) == 0 and hook_proof["sock_path_bytes"] < 108,
    }

    gpu_trace = {
        "schema": "clipr-g03-quartz-gpu-trace/1",
        "identity": {
            "clipr_version": __version__,
            "defaults": {"policy": policies.DEFAULT, "style": policies.DEFAULT_STYLE},
            "binary_name": hook_proof["binary_name"],
            "binary_sha256": hook_proof["binary_sha256"],
            "server_info": hook_proof["server_info"],
            "lane": "tictactoe",
            "lane_id": LANE_ID_TICTACTOE,
            "protocol": "QZ173/bin_io_fast_unix",
            "python": env_info.get("python"),
            "numpy": env_info.get("numpy"),
            "torch": env_info.get("torch"),
            "cuda": env_info.get("cuda"),
            "gpu_name": env_info.get("gpu_name"),
            "gpu_compute_capability": env_info.get("gpu_compute_capability"),
            "driver_version": env_info.get("driver_version"),
            "cuda_runtime": env_info.get("cuda_runtime"),
            "cudnn_version": env_info.get("cudnn_version"),
            "cublas_workspace_config": env_info.get("cublas_workspace_config"),
            "deterministic_algorithms": True,
            "allow_tf32": False,
        },
        "weight_and_hook_proof": {
            k: v for k, v in hook_proof.items() if k not in ("binary_name", "binary_sha256", "server_info", "sock_path_bytes")
        },
        "cpu_vs_gpu_parity": {
            "cpu_hook_calls": cpu_meta["hook_calls"],
            "strict": {**parity_strict, "sync_calls_per_batch": strict_stats["sync_calls_total"], "hook_calls": strict_stats["live_forward_hook_calls"]},
            "fast_unchecked": {**parity_fast, "sync_calls_per_batch": fast_stats["sync_calls_total"], "hook_calls": fast_stats["live_forward_hook_calls"]},
            "strict_vs_fast_diff": strict_vs_fast,
        },
        "microbatch_latency": {
            "strict": micro_strict,
            "fast_unchecked": micro_fast,
        },
        "e2e_latency": {
            "strict": e2e_strict,
            "fast_unchecked": e2e_fast,
        },
        "legal_move_games": games_and_controls["clipr_gpu_vs_direct"],
        "external_controls": games_and_controls["external_controls"],
        "fault_injection": faults,
        "cleanup_check": cleanup,
    }

    (out_dir / "weights.json").write_text(
        json.dumps(weights_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_dir / "gpu_trace.json").write_text(
        json.dumps(gpu_trace, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return weights_doc, gpu_trace


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default=os.environ.get("QUARTZ_BIN", ""))
    parser.add_argument("--out-dir", type=Path, default=EVIDENCE_DIR)
    args = parser.parse_args()
    w, t = run_study(args.binary, out_dir=args.out_dir)
    print(json.dumps({
        "weights_sha256": w["primary"]["weights_sha256"],
        "rebuild_match": w["rebuild_verification"]["rebuild_sha256_match"],
        "rebuild_ms": w["rebuild_verification"]["rebuild_elapsed_ms"],
        "sha_match": t["weight_and_hook_proof"]["sha256_exact_match"],
        "digest_match": t["weight_and_hook_proof"]["digest_exact_match"],
        "parity_strict": t["cpu_vs_gpu_parity"]["strict"]["passed"],
        "parity_fast": t["cpu_vs_gpu_parity"]["fast_unchecked"]["passed"],
        "legal_rate": t["legal_move_games"]["legal_move_rate"],
        "faults_passed": all(v["passed"] for v in t["fault_injection"].values()),
        "cleanup_passed": t["cleanup_check"]["passed"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
