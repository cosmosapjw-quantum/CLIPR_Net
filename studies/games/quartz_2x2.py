"""G05 study: matched 2x2 device factorial against real QUARTZ 1.3.0.

Compares the four matched CLIPR x QUARTZ device cells on tictactoe (MNK(3,3,3)):
- ``direct``: pure QUARTZ baseline search (no CLIPR CPU controller, no GPU worker)
- ``cpu_only``: QUARTZ ``way='cpu'`` (``observer_kind='stat'``) + CLIPR G04 CPU controller
- ``gpu_only``: QUARTZ ``way='gpu'`` + CLIPR G03 PyTorch CUDA QZ173 pattern network
- ``cpu_plus_gpu``: QUARTZ ``way='gpu'`` + BOTH CLIPR G03 GPU worker AND CLIPR G04 CPU
  controller coupled cleanly in the CLIPR adapter layer (NOT native ``plastic_ctm``)

In addition to the default-safe ``observe_only`` CPU controller arms, runs clearly
labeled diagnostic ``active`` coupling probes (``cpu_only_diag_active``,
``cpu_plus_gpu_diag_active``) so actual interventions (``withdraw_to_direct`` and
``early_stop_low_iters``) are directly metered rather than inferred. Also runs
``quartz_gen2_ref`` strictly as an external reference baseline (never counted as a
CLIPR model).

Writes summaries and a replayable, compressed game/decision trace:
- ``.tmp/rc2/G05/four_way.csv``
- ``.tmp/rc2/G05/parity.json``
- ``.tmp/rc2/G05/games.json.gz``
"""

from __future__ import annotations

import argparse
import csv
import gc
import gzip
import json
import math
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clipr_net import __version__, policies
from clipr_net.games import MNK
from clipr_net.quartz import QuartzError, QuartzServer, QuartzUnavailable, observed_way
from clipr_net.quartz_cpu import (
    DEFAULT_AUTHORITY_MODE,
    QuartzCpuController,
    TelemetryRecord,
    load_controller_weights,
    save_controller_weights,
    train_cpu_controller,
    wilson_interval,
)
from clipr_net.quartz_gpu import (
    configure_deterministic_runtime,
    paired_quartz_gpu_server,
    sha256_file,
    train_clipr_quartz_weights,
    validate_unix_sock_path,
)

# Import G04's exact canonical data-collection helper so G05 rebuilds the exact G04 model version.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import quartz_cpu as g04_study  # noqa: E402

EVIDENCE_DIR = ROOT / ".tmp" / "rc2" / "G05"

# Cross-node model version anchors (verified after deterministic rebuild in temp dir; no .pt committed).
EXPECTED_BINARY_SHA256 = "09b2386a8388a69db069e0b10e6330c91f0c245d798044881b6e0794c8640400"
EXPECTED_G03_WEIGHTS_SHA256 = "bfe7a8f1050ce32e7bc02a5d3379b671359ebf4f2a98698560305a1d67c6f44a"
EXPECTED_G04_DATA_SHA256 = "6401d0c5cf6b47601d7f601173ab9261fbeb605d8183be47d2df0dc0801625ff"
EXPECTED_G04_WEIGHTS_SHA256 = "e53ec3b4ca26c371558c0bd151d51f261418b78903462aafd4e849352e61445d"
EXPECTED_GEN2_SHA256 = "a49e83e230a6ebec3e85d2c171d752e7c7a3494ef24243d0ffafdd2a1c42c7ca"

# Evaluation seeds (strictly disjoint from v1.0.0, R01-R06, J01-J08, A01-A06, G01-G04).
SEED_ARENA_BASE = 26050301
SEED_OPP_BASE = 26050401
SEED_PROBE_BASE = 26050501
SEED_BOOTSTRAP = 26050901

BUDGET_US = 8000
BUDGET_RESERVE_US = 1250
REQUESTED_ITERS = 64
LOW_ITERS = 16
OPP_ITERS = 64

# 16 deterministic legal MNK(3,3,3) openings (empty, all 9 1-ply, 6 distinct 2-ply).
OPENINGS: tuple[tuple[int, ...], ...] = (
    (),
    (0,), (1,), (2,), (3,), (4,), (5,), (6,), (7,), (8,),
    (0, 4), (4, 0), (0, 8), (2, 4), (1, 4), (4, 2),
)

TRANSPOSITION_PAIRS: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...] = g04_study.TRANSPOSITION_PAIRS

OPPONENTS: tuple[str, ...] = ("seeded_uniform_legal", "quartz_direct_opp")

CSV_COLUMNS = (
    "arm",
    "role",
    "is_clipr_model",
    "cpu_enabled",
    "gpu_enabled",
    "controller_mode",
    "observer_kind",
    "opponent",
    "games",
    "wins",
    "draws",
    "losses",
    "score_rate",
    "paired_delta_vs_direct",
    "ci95_low",
    "ci95_high",
    "legal_moves",
    "total_moves",
    "legal_move_rate",
    "fallbacks",
    "live_rpc_calls",
    "live_gpu_forwards",
    "live_forward_hook_calls",
    "cpu_controller_calls",
    "cpu_interventions",
    "withdraw_interventions",
    "early_stop_interventions",
    "advisory_would_intervene",
    "transposition_pairs",
    "transposition_move_diffs",
    "transposition_value_diffs",
    "transposition_max_rv_diff",
    "p50_ms",
    "p95_ms",
    "p99_ms",
    "max_ms",
    "budget_us",
    "hard_budget",
    "deadline_overruns",
    "deadline_overrun_rate",
    "peak_rss_mib",
    "child_hwm_mib",
    "peak_cuda_alloc_mib",
    "peak_cuda_reserved_mib",
    "model_sha256",
    "controller_sha256",
    "note",
)


def _proc_vm_mib(pid: int | None, field: str = "VmHWM") -> float | None:
    if pid is None or pid <= 0:
        return None
    status_path = Path(f"/proc/{int(pid)}/status")
    try:
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith(f"{field}:"):
                parts = line.split()
                if len(parts) >= 2:
                    return round(int(parts[1]) / 1024.0, 3)
    except OSError:
        return None
    return None


def _self_rss_hwm_mib() -> float:
    hwm = _proc_vm_mib(os.getpid(), "VmHWM")
    if hwm is not None:
        return hwm
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round((peak if sys.platform == "darwin" else peak / 1024.0), 3)


def _nvidia_smi_pid_mib(pid: int | None) -> float | None:
    if pid is None or pid <= 0:
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5.0,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return None
    target = int(pid)
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == target:
            try:
                return round(float(parts[1]), 3)
            except ValueError:
                return None
    return None


def _pcts_ms(values_ms: Sequence[float]) -> dict[str, float | int]:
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


def _paired_ci(deltas: Sequence[float], *, seed: int = SEED_BOOTSTRAP, n_boot: int = 2000) -> dict[str, float | int]:
    arr = np.asarray(deltas, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": 0.0, "se": 0.0, "t_low": 0.0, "t_high": 0.0, "boot_low": 0.0, "boot_high": 0.0}
    mean = float(np.mean(arr))
    if n == 1:
        r = round(mean, 6)
        return {"n": 1, "mean": r, "se": 0.0, "t_low": r, "t_high": r, "boot_low": r, "boot_high": r}
    se = float(np.std(arr, ddof=1) / math.sqrt(n))
    # Two-sided ~95% normal multiplier (exact t for df>=60 is ~2.00; bootstrap CI avoids normality).
    z = 1.9983 if n >= 60 else (2.04 if n >= 30 else 2.093)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = arr[idx].mean(axis=1)
    b_lo, b_hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n": n,
        "mean": round(mean, 6),
        "se": round(se, 6),
        "t_low": round(mean - z * se, 6),
        "t_high": round(mean + z * se, 6),
        "boot_low": round(float(b_lo), 6),
        "boot_high": round(float(b_hi), 6),
    }


def _make_telemetry(
    *,
    game_id: str,
    issued_tick: int,
    moves: Sequence[int],
    resp: dict[str, Any],
    wall_ms: float,
    requested_iters: int,
    chosen_move: int,
    delay: int = 1,
) -> TelemetryRecord:
    bkey, leg_cnt, _ = g04_study._board_key_from_moves(moves)
    sims = int(resp.get("sims_total") or resp.get("iters") or requested_iters)
    rv = float(resp.get("root_value", 0.0) or 0.0)
    if not math.isfinite(rv):
        rv = 0.0
    rv = max(-1.0, min(1.0, rv))
    return TelemetryRecord.from_mapping(
        {
            "game_id": game_id,
            "issued_tick": int(issued_tick),
            "ply": len(moves),
            "legal_count": leg_cnt,
            "root_value": rv,
            "sims_total": sims,
            "early_stopped": bool(resp.get("early_stopped", False)),
            "block0_overrun": bool(resp.get("block0_overrun", False)),
            "deadline_miss": bool(resp.get("deadline_miss", False)),
            "wall_ms": float(max(0.0, wall_ms)),
            "move_path": tuple(int(m) for m in moves),
            "board_key": bkey,
            "requested_iters": int(requested_iters),
            "chosen_move": int(chosen_move),
            "release_tick": int(issued_tick + max(1, int(delay))),
            "receipt_missing": False,
        }
    )


def _resolve_gen2_ref(quartz_bin: Path) -> tuple[Path | None, Path | None]:
    worker_env = os.environ.get("QUARTZ_GEN2_WORKER")
    model_env = os.environ.get("QUARTZ_GEN2_MODEL")
    worker = (
        Path(worker_env)
        if worker_env
        else (
            quartz_bin.parents[2] / "tools" / "v13" / "worker_v13.py"
            if len(quartz_bin.parents) >= 3
            else None
        )
    )
    model = (
        Path(model_env)
        if model_env
        else (
            quartz_bin.parents[3]
            / "quartz_v110_release_20261215_run"
            / "assets"
            / "models"
            / "fit174_gen2_s1941_mean.pt"
            if len(quartz_bin.parents) >= 4
            else None
        )
    )
    if worker is not None and not worker.is_file():
        worker = None
    if model is not None and not model.is_file():
        model = None
    return worker, model


def _start_external_gen2_worker(
    worker_script: Path,
    model_path: Path,
    *,
    startup_timeout_s: float = 90.0,
) -> tuple[subprocess.Popen[str], Path, dict[str, Any]]:
    """Launch the external QUARTZ Gen2 worker strictly read-only with a short /tmp socket dir."""
    td = Path(tempfile.mkdtemp(prefix="clipr-g05-g2-", dir="/tmp"))
    sdir = td / "s"
    ready = td / "r.json"
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    cmd = [
        sys.executable,
        "-B",
        str(worker_script),
        "--serve-multilane",
        "--ckpt",
        str(model_path),
        "--sock-dir",
        str(sdir),
        "--protocol",
        "v13",
        "--ready",
        str(ready),
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(worker_script.parents[2]),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    t0 = time.monotonic()
    while time.monotonic() - t0 < startup_timeout_s:
        if proc.poll() is not None:
            stderr = (proc.stderr.read() if proc.stderr else "")[-500:]
            shutil.rmtree(td, ignore_errors=True)
            raise RuntimeError(f"external Gen2 worker exited rc={proc.returncode}: {stderr}")
        if ready.is_file():
            info = json.loads(ready.read_text(encoding="utf-8"))
            sock_path = str(info["socks"]["tictactoe"])
            validate_unix_sock_path(sock_path)
            return proc, td, info
        time.sleep(0.1)
    proc.terminate()
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=3.0)
    shutil.rmtree(td, ignore_errors=True)
    raise TimeoutError(f"external Gen2 worker failed to become ready in {startup_timeout_s}s")


def _stop_external_gen2_worker(proc: subprocess.Popen[str] | None, td: Path | None) -> None:
    try:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=8.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3.0)
    finally:
        if proc is not None:
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
        if td is not None:
            shutil.rmtree(td, ignore_errors=True)


def _issue_move(
    server: QuartzServer,
    *,
    way: str,
    moves: list[int],
    seed: int,
    iters: int,
    budget_us: int | None,
    clear_cache: bool = False,
    fallback_server: QuartzServer | None = None,
    restart_server=None,
) -> tuple[QuartzServer, dict[str, Any], float, bool, bool, bool]:
    """Execute one move on ``server``.

    Returns ``(active_server, resp, wall_ms, server_miss, fell_back, restarted)``.
    If ``QuartzUnavailable`` stops ``server`` after an outer deadline overrun,
    routes the typed fallback ``direct`` move to ``fallback_server`` and uses
    ``restart_server`` (if provided) to reattach a fresh server to the same worker.
    """
    if clear_cache:
        server.configure("tictactoe", clear_cache=True)
    kwargs: dict[str, Any] = {"way": way, "moves": moves, "iters": int(iters), "seed": int(seed)}
    if budget_us is not None:
        kwargs["budget_us"] = int(budget_us)
        if way != "direct":
            kwargs["budget_reserve_us"] = min(BUDGET_RESERVE_US, max(0, int(budget_us) - 1))
            kwargs["budget_scope"] = "request"
            kwargs["hard_budget"] = True
    t0 = time.monotonic_ns()
    try:
        resp = server.move("tictactoe", **kwargs)
    except QuartzUnavailable as exc:
        elapsed_ms = (time.monotonic_ns() - t0) / 1e6
        if exc.code in ("budget_exhausted", "server_exited", "bad_response"):
            fb_srv = fallback_server if fallback_server is not None else server
            fb_resp = fb_srv.move("tictactoe", way="direct", moves=moves, iters=REQUESTED_ITERS, seed=int(seed))
            new_srv = server
            restarted = False
            if restart_server is not None:
                try:
                    server.close()
                except Exception:
                    pass
                new_srv = restart_server()
                restarted = True
            return new_srv, fb_resp, elapsed_ms, True, True, restarted
        raise
    except QuartzError as exc:
        elapsed_ms = (time.monotonic_ns() - t0) / 1e6
        if exc.code in ("budget_exhausted", "evaluator_call_failed", "evaluator_not_loaded"):
            fb_resp = server.move("tictactoe", way="direct", moves=moves, iters=REQUESTED_ITERS, seed=int(seed))
            return server, fb_resp, elapsed_ms, True, True, False
        raise
    elapsed_ms = (time.monotonic_ns() - t0) / 1e6
    server_miss = bool(resp.get("deadline_miss", False))
    return server, resp, elapsed_ms, server_miss, False, False


def _play_arm_suite(
    *,
    arm_name: str,
    role: str,
    is_clipr_model: bool,
    cpu_enabled: bool,
    gpu_enabled: bool,
    base_way: str,
    controller_mode: str,
    server: QuartzServer,
    opp_server: QuartzServer,
    worker: Any | None,
    controller: QuartzCpuController | None,
    model_sha256: str,
    controller_sha256: str,
    expected_eval_sha: str | None,
    restart_server=None,
    openings: Sequence[tuple[int, ...]] = OPENINGS,
    opponents: Sequence[str] = OPPONENTS,
    note: str = "",
) -> tuple[QuartzServer, dict[str, Any]]:
    """Run all matched games + 12 transposition probes for one arm."""
    game_api = MNK(3, 3, 3)
    hard_budget = base_way != "direct"
    # Single unmeasured warmup move per arm before resetting counters so initial AF_UNIX handshake
    # does not distort move 0 latency or trigger a spurious cold overrun.
    server, _, _, _, _, _ = _issue_move(
        server,
        way=base_way,
        moves=[],
        seed=SEED_ARENA_BASE - 1,
        iters=REQUESTED_ITERS,
        budget_us=None,
        clear_cache=True,
        fallback_server=opp_server,
        restart_server=restart_server,
    )
    server.configure("tictactoe", clear_cache=True)

    if worker is not None:
        w0 = worker.stats()
    else:
        w0 = None

    if gpu_enabled and worker is not None:
        import torch

        if torch.cuda.is_initialized():
            torch.cuda.reset_peak_memory_stats()

    slot_records: list[dict[str, Any]] = []
    move_latencies_ms: list[float] = []
    sims_totals: list[int] = []
    legal_moves = 0
    total_moves = 0
    fallbacks = 0
    server_restarts = 0
    server_deadline_misses = 0
    wall_deadline_overruns = 0
    combined_overruns = 0
    rv_present_moves = 0
    rv_missing_moves = 0
    sims_present_moves = 0
    sims_missing_moves = 0
    cpu_calls = 0
    cpu_interventions = 0
    withdraw_interventions = 0
    early_stop_interventions = 0
    early_stop_noop_under_budget = 0
    early_stop_exceeded_cap_observed = 0
    advisory_would_intervene = 0
    cpu_overruns = 0
    effective_way_counts: dict[str, int] = {}
    observer_kinds_seen: set[str] = set()
    eval_sha_mismatches = 0
    global_tick = 0
    first_move_trace: dict[str, dict[str, Any]] = {}
    opp_metrics: dict[str, dict[str, Any]] = {}
    slot_idx = 0

    for opp_name in opponents:
        ow0 = worker.stats() if worker is not None else None
        o_lat_ms: list[float] = []
        o_legal = 0
        o_total = 0
        o_fallbacks = 0
        o_srv_miss = 0
        o_wall_ov = 0
        o_overruns = 0
        o_cpu_calls = 0
        o_cpu_intv = 0
        o_wd_intv = 0
        o_es_intv = 0
        o_adv_intv = 0
        for oi, opening in enumerate(openings):
            for arm_color in (1, 2):  # alternating X (1) and O (2)
                gid = f"{arm_name}_{opp_name}_{oi:02d}_c{arm_color}"
                state = game_api.initial()
                moves = list(opening)
                for mv in moves:
                    state = game_api.play(state, int(mv))
                if controller is not None:
                    controller.reset_game(gid, reset_audit_state=True)
                prev_rec: TelemetryRecord | None = None
                opp_rng = np.random.default_rng(SEED_OPP_BASE + slot_idx * 31 + oi * 7 + arm_color)
                server.configure("tictactoe", clear_cache=True)
                if opp_name == "quartz_direct_opp":
                    opp_server.configure("tictactoe", clear_cache=True)

                arm_move_idx = 0
                while game_api.outcome(state) is None:
                    mover = game_api.mover(state)
                    leg_mask = game_api.legal(state)
                    leg_list = [int(a) for a in np.flatnonzero(leg_mask)]
                    if mover == arm_color:
                        mv_seed = SEED_ARENA_BASE + slot_idx * 101 + arm_move_idx
                        t_outer0 = time.monotonic_ns()
                        eff_way = base_way
                        eff_iters = REQUESTED_ITERS
                        dec = None
                        if controller is not None and prev_rec is not None:
                            dec = controller.step(prev_rec, requested_way=base_way)
                            cpu_calls += 1
                            o_cpu_calls += 1
                            if dec.bypass_reason == "cpu_budget_overrun":
                                cpu_overruns += 1
                            if dec.advisory_action in ("withdraw_to_direct", "early_stop_low_iters"):
                                advisory_would_intervene += 1
                                o_adv_intv += 1
                            if dec.applied_to_search:
                                eff_way = dec.effective_way
                                eff_iters = dec.effective_iters
                                if eff_way != base_way:
                                    withdraw_interventions += 1
                                    o_wd_intv += 1
                                    cpu_interventions += 1
                                    o_cpu_intv += 1
                                elif eff_iters != REQUESTED_ITERS:
                                    early_stop_interventions += 1
                                    o_es_intv += 1
                                    cpu_interventions += 1
                                    o_cpu_intv += 1
                                    early_stop_noop_under_budget += 1
                        server, resp, _srv_ms, srv_miss, fell_back, did_restart = _issue_move(
                            server,
                            way=eff_way,
                            moves=moves,
                            seed=mv_seed,
                            iters=eff_iters,
                            budget_us=BUDGET_US,
                            clear_cache=False,
                            fallback_server=opp_server,
                            restart_server=restart_server,
                        )
                        outer_ms = (time.monotonic_ns() - t_outer0) / 1e6
                        mv = int(resp["move"])
                        is_leg = 0 <= mv < 9 and bool(leg_mask[mv])
                        total_moves += 1
                        o_total += 1
                        if is_leg:
                            legal_moves += 1
                            o_legal += 1
                        else:
                            raise RuntimeError(f"{arm_name} produced illegal move {mv} at {moves}")
                        if fell_back:
                            fallbacks += 1
                            o_fallbacks += 1
                        if did_restart:
                            server_restarts += 1
                        wall_ov = outer_ms > (BUDGET_US / 1000.0)
                        if srv_miss:
                            server_deadline_misses += 1
                            o_srv_miss += 1
                        if wall_ov:
                            wall_deadline_overruns += 1
                            o_wall_ov += 1
                        if srv_miss or wall_ov or fell_back:
                            combined_overruns += 1
                            o_overruns += 1
                        move_latencies_ms.append(outer_ms)
                        o_lat_ms.append(outer_ms)
                        has_rv = "root_value" in resp and resp.get("root_value") is not None
                        if has_rv:
                            rv_present_moves += 1
                        else:
                            rv_missing_moves += 1
                        raw_sims = resp.get("sims_total")
                        if raw_sims is not None:
                            sims_present_moves += 1
                            sims_totals.append(int(raw_sims))
                            if eff_way == base_way and eff_way != "direct" and eff_iters < REQUESTED_ITERS and int(raw_sims) > eff_iters:
                                early_stop_exceeded_cap_observed += 1
                        else:
                            sims_missing_moves += 1
                        obs_w = observed_way(resp) or eff_way
                        effective_way_counts[obs_w] = effective_way_counts.get(obs_w, 0) + 1
                        ok = str(resp.get("observer_kind") or ("baseline" if obs_w == "direct" else "unknown"))
                        observer_kinds_seen.add(ok)
                        if expected_eval_sha is not None and obs_w != "direct" and not fell_back:
                            got_sha = str(resp.get("evaluator_sha256") or "")
                            if got_sha != expected_eval_sha:
                                eval_sha_mismatches += 1
                        slot_key = f"{opp_name}|{oi}|{arm_color}|{arm_move_idx}"
                        if slot_key not in first_move_trace:
                            first_move_trace[slot_key] = {
                                "move": mv,
                                "board_key": g04_study._board_key_from_moves(moves)[0],
                                "ply": len(moves),
                                "rv": float(resp["root_value"]) if has_rv else None,
                                "way": obs_w,
                                "iters": eff_iters,
                                "sims": int(raw_sims) if raw_sims is not None else None,
                                "wall_ms": outer_ms,
                                "server_deadline_miss": srv_miss,
                                "fallback": fell_back,
                                "seed": mv_seed,
                            }
                        if controller is not None:
                            prev_rec = _make_telemetry(
                                game_id=gid,
                                issued_tick=global_tick,
                                moves=moves,
                                resp=resp,
                                wall_ms=outer_ms,
                                requested_iters=REQUESTED_ITERS,
                                chosen_move=mv,
                            )
                        global_tick += 1
                        arm_move_idx += 1
                        moves.append(mv)
                        state = game_api.play(state, mv)
                    else:
                        if opp_name == "seeded_uniform_legal":
                            mv = int(leg_list[int(opp_rng.integers(0, len(leg_list)))])
                        else:
                            opp_server, opp_resp, _, _, _, _ = _issue_move(
                                opp_server,
                                way="direct",
                                moves=moves,
                                seed=SEED_OPP_BASE + slot_idx * 97 + len(moves),
                                iters=OPP_ITERS,
                                budget_us=None,
                                clear_cache=False,
                            )
                            mv = int(opp_resp["move"])
                        moves.append(mv)
                        state = game_api.play(state, mv)

                term = game_api.outcome(state)
                term_mover = game_api.mover(state)
                arm_val = float(term) if arm_color == term_mover else -float(term)
                if arm_val > 0:
                    res_lbl = "win"
                    score = 1.0
                elif arm_val < 0:
                    res_lbl = "loss"
                    score = 0.0
                else:
                    res_lbl = "draw"
                    score = 0.5
                slot_records.append(
                    {
                        "slot_idx": slot_idx,
                        "moves": list(moves),
                        "opponent": opp_name,
                        "opening_idx": oi,
                        "arm_color": arm_color,
                        "result": res_lbl,
                        "score": score,
                    }
                )
                slot_idx += 1
        ow1 = worker.stats() if worker is not None else None
        if worker is not None and ow0 is not None and ow1 is not None:
            o_rpc: int | None = int(ow1["live_rpc_calls"] - ow0["live_rpc_calls"])
            o_fwd: int | None = int(ow1["live_gpu_forwards"] - ow0["live_gpu_forwards"])
            o_hook: int | None = int(ow1["live_forward_hook_calls"] - ow0["live_forward_hook_calls"])
        else:
            o_rpc = None if (not is_clipr_model and gpu_enabled) else 0
            o_fwd = None if (not is_clipr_model and gpu_enabled) else 0
            o_hook = None if (not is_clipr_model and gpu_enabled) else 0
        opp_metrics[opp_name] = {
            "legal_moves": o_legal,
            "total_moves": o_total,
            "legal_move_rate": round(o_legal / max(1, o_total), 6),
            "fallbacks": o_fallbacks,
            "live_rpc_calls": o_rpc,
            "live_gpu_forwards": o_fwd,
            "live_forward_hook_calls": o_hook,
            "cpu_controller_calls": o_cpu_calls,
            "cpu_interventions": o_cpu_intv,
            "withdraw_interventions": o_wd_intv,
            "early_stop_interventions": o_es_intv,
            "advisory_would_intervene": o_adv_intv,
            "latency_ms": _pcts_ms(o_lat_ms),
            "server_deadline_misses": o_srv_miss,
            "wall_deadline_overruns": o_wall_ov,
            "deadline_overruns": o_overruns,
            "deadline_overrun_rate": round(o_overruns / max(1, o_total), 6),
        }

    # 12-pair move-order transposition probe (wall-clock budget mode).
    w_after_arena = worker.stats() if worker is not None else None
    server, tp_wall = _run_transposition_probe(
        arm_name=arm_name,
        base_way=base_way,
        server=server,
        opp_server=opp_server,
        restart_server=restart_server,
        controller=controller,
        budget_us=BUDGET_US,
        base_iters=REQUESTED_ITERS,
        probe_seed_base=SEED_PROBE_BASE,
    )
    server_restarts += int(tp_wall.pop("probe_server_restarts", 0))
    w_after_tp_wall = worker.stats() if worker is not None else None
    tp_iter = None
    if controller is not None and controller_mode == "active":
        # Separate iteration-bounded sensitivity probe where early_stop_low_iters changes sims_total.
        server, tp_iter = _run_transposition_probe(
            arm_name=f"{arm_name}_iter_mode",
            base_way=base_way,
            server=server,
            opp_server=opp_server,
            restart_server=restart_server,
            controller=controller,
            budget_us=None,
            base_iters=REQUESTED_ITERS,
            probe_seed_base=SEED_PROBE_BASE + 1000,
        )
        server_restarts += int(tp_iter.pop("probe_server_restarts", 0))

    if worker is not None and w0 is not None and w_after_arena is not None and w_after_tp_wall is not None:
        w1 = worker.stats()
        arena_gpu_fwd = int(w_after_arena["live_gpu_forwards"] - w0["live_gpu_forwards"])
        tp_wall_gpu_fwd = int(w_after_tp_wall["live_gpu_forwards"] - w_after_arena["live_gpu_forwards"])
        tp_iter_gpu_fwd = int(w1["live_gpu_forwards"] - w_after_tp_wall["live_gpu_forwards"])
        live_rpc = int(w_after_tp_wall["live_rpc_calls"] - w0["live_rpc_calls"])
        live_fwd = int(w_after_tp_wall["live_gpu_forwards"] - w0["live_gpu_forwards"])
        live_hook = int(w_after_tp_wall["live_forward_hook_calls"] - w0["live_forward_hook_calls"])
        expired_skips = int(w1["expired_skips"] - w0["expired_skips"])
    else:
        arena_gpu_fwd = None if (not is_clipr_model and gpu_enabled) else 0
        tp_wall_gpu_fwd = None if (not is_clipr_model and gpu_enabled) else 0
        tp_iter_gpu_fwd = None if (not is_clipr_model and gpu_enabled) else 0
        live_rpc = None if (not is_clipr_model and gpu_enabled) else 0
        live_fwd = None if (not is_clipr_model and gpu_enabled) else 0
        live_hook = None if (not is_clipr_model and gpu_enabled) else 0
        expired_skips = 0

    child_pid = getattr(getattr(server, "_proc", None), "pid", None)
    child_hwm_mib = _proc_vm_mib(child_pid, "VmHWM")
    peak_rss_mib = _self_rss_hwm_mib()
    peak_cuda_alloc_mib: float | None = 0.0
    peak_cuda_reserved_mib: float | None = 0.0
    if gpu_enabled and is_clipr_model:
        import torch

        if torch.cuda.is_initialized():
            peak_cuda_alloc_mib = round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 3)
            peak_cuda_reserved_mib = round(float(torch.cuda.max_memory_reserved()) / (1024.0 * 1024.0), 3)
    elif gpu_enabled and not is_clipr_model:
        peak_cuda_alloc_mib = None
        peak_cuda_reserved_mib = None

    arena_lat = _pcts_ms(move_latencies_ms)
    sims_summary: dict[str, Any] | None = None
    if sims_totals:
        arr_s = np.asarray(sims_totals, dtype=np.float64)
        sims_summary = {
            "n": int(arr_s.size),
            "min": int(arr_s.min()),
            "p50": round(float(np.percentile(arr_s, 50)), 2),
            "max": int(arr_s.max()),
            "mean": round(float(arr_s.mean()), 2),
        }

    by_opp: dict[str, dict[str, Any]] = {}
    for opp_name in (*opponents, "all_matched"):
        sub = slot_records if opp_name == "all_matched" else [r for r in slot_records if r["opponent"] == opp_name]
        w = sum(1 for r in sub if r["result"] == "win")
        d = sum(1 for r in sub if r["result"] == "draw")
        lo = sum(1 for r in sub if r["result"] == "loss")
        n = len(sub)
        if opp_name == "all_matched":
            m_dict: dict[str, Any] = {
                "legal_moves": legal_moves,
                "total_moves": total_moves,
                "legal_move_rate": round(legal_moves / max(1, total_moves), 6),
                "fallbacks": fallbacks,
                "live_rpc_calls": (
                    sum(int(opp_metrics[o]["live_rpc_calls"]) for o in opponents)
                    if worker is not None
                    else (None if (not is_clipr_model and gpu_enabled) else 0)
                ),
                "live_gpu_forwards": arena_gpu_fwd,
                "live_forward_hook_calls": (
                    sum(int(opp_metrics[o]["live_forward_hook_calls"]) for o in opponents)
                    if worker is not None
                    else (None if (not is_clipr_model and gpu_enabled) else 0)
                ),
                "cpu_controller_calls": cpu_calls,
                "cpu_interventions": cpu_interventions,
                "withdraw_interventions": withdraw_interventions,
                "early_stop_interventions": early_stop_interventions,
                "advisory_would_intervene": advisory_would_intervene,
                "latency_ms": arena_lat,
                "server_deadline_misses": server_deadline_misses,
                "wall_deadline_overruns": wall_deadline_overruns,
                "deadline_overruns": combined_overruns,
                "deadline_overrun_rate": round(combined_overruns / max(1, total_moves), 6),
            }
        else:
            m_dict = opp_metrics[opp_name]
        by_opp[opp_name] = {
            "games": n,
            "wins": w,
            "draws": d,
            "losses": lo,
            "score_rate": round((w + 0.5 * d) / max(1, n), 6),
            **m_dict,
        }

    # Include probe cpu_calls/interventions separately and keep arena totals clean.
    return server, {
        "arm": arm_name,
        "role": role,
        "is_clipr_model": bool(is_clipr_model),
        "cpu_enabled": bool(cpu_enabled),
        "gpu_enabled": bool(gpu_enabled),
        "controller_mode": controller_mode,
        "observer_kind": ",".join(sorted(observer_kinds_seen)) if observer_kinds_seen else "none",
        "budget_us": BUDGET_US,
        "hard_budget": hard_budget,
        "model_sha256": model_sha256,
        "controller_sha256": controller_sha256,
        "eval_sha_mismatches": eval_sha_mismatches,
        "by_opponent": by_opp,
        "slot_records": slot_records,
        "legal_moves": legal_moves,
        "total_moves": total_moves,
        "legal_move_rate": round(legal_moves / max(1, total_moves), 6),
        "fallbacks": fallbacks,
        "server_restarts": server_restarts,
        "root_value_present_moves": rv_present_moves,
        "root_value_missing_moves": rv_missing_moves,
        "root_value_always_present": (rv_missing_moves == 0 and rv_present_moves > 0),
        "sims_total_present_moves": sims_present_moves,
        "sims_total_missing_moves": sims_missing_moves,
        "sims_total_summary": sims_summary,
        "live_rpc_calls": live_rpc,
        "live_gpu_forwards": live_fwd,
        "live_forward_hook_calls": live_hook,
        "arena_live_gpu_forwards": arena_gpu_fwd,
        "tp_wall_live_gpu_forwards": tp_wall_gpu_fwd,
        "tp_iter_live_gpu_forwards": tp_iter_gpu_fwd,
        "expired_skips": expired_skips,
        "cpu_controller_calls": cpu_calls,
        "cpu_interventions": cpu_interventions,
        "withdraw_interventions": withdraw_interventions,
        "early_stop_interventions": early_stop_interventions,
        "early_stop_noop_under_budget": early_stop_noop_under_budget,
        "early_stop_exceeded_cap_observed": early_stop_exceeded_cap_observed,
        "effective_search_path_interventions": withdraw_interventions,
        "advisory_would_intervene": advisory_would_intervene,
        "cpu_overruns": cpu_overruns,
        "effective_way_counts": effective_way_counts,
        "latency_ms": arena_lat,
        "server_deadline_misses": server_deadline_misses,
        "wall_deadline_overruns": wall_deadline_overruns,
        "deadline_overruns": combined_overruns,
        "deadline_overrun_rate": round(combined_overruns / max(1, total_moves), 6),
        "peak_rss_mib": peak_rss_mib,
        "child_hwm_mib": child_hwm_mib,
        "peak_cuda_alloc_mib": peak_cuda_alloc_mib,
        "peak_cuda_reserved_mib": peak_cuda_reserved_mib,
        "transposition_wall": tp_wall,
        "transposition_iter_sensitivity": tp_iter,
        "move_trace": first_move_trace,
        "note": note,
    }


def _run_transposition_probe(
    *,
    arm_name: str,
    base_way: str,
    server: QuartzServer,
    opp_server: QuartzServer,
    restart_server,
    controller: QuartzCpuController | None,
    budget_us: int | None,
    base_iters: int,
    probe_seed_base: int,
) -> tuple[QuartzServer, dict[str, Any]]:
    """Probe 12 same-position different-move-order pairs for invariance and interventions."""
    move_diffs = 0
    value_diffs = 0
    adj_value_diffs = 0
    way_or_iters_diffs = 0
    max_rv_diff = 0.0
    max_adj_diff = 0.0
    probe_cpu_calls = 0
    probe_cpu_interventions = 0
    probe_withdraw_interventions = 0
    probe_early_stop_interventions = 0
    probe_server_restarts = 0
    rv_missing_count = 0
    pair_rows: list[dict[str, Any]] = []
    tick = 0

    for pi, (path_a, path_b) in enumerate(TRANSPOSITION_PAIRS):
        outs: list[dict[str, Any]] = []
        for label, path in (("a", path_a), ("b", path_b)):
            if controller is not None:
                controller.reset_game(f"tp_{arm_name}_{pi}_{label}", reset_audit_state=True)
            prev_rec: TelemetryRecord | None = None
            # Build causal prefix history along path[0..k-1] before probing final position.
            for k in range(1, len(path)):
                prefix = list(path[:k])
                if controller is not None and prev_rec is not None:
                    controller.step(prev_rec, requested_way=base_way)
                    probe_cpu_calls += 1
                server, p_resp, p_ms, _, _, did_r = _issue_move(
                    server,
                    way=base_way,
                    moves=prefix,
                    seed=probe_seed_base + pi * 13 + k,
                    iters=base_iters,
                    budget_us=budget_us,
                    clear_cache=True,
                    fallback_server=opp_server,
                    restart_server=restart_server,
                )
                if did_r:
                    probe_server_restarts += 1
                if controller is not None:
                    prev_rec = _make_telemetry(
                        game_id=f"tp_{arm_name}_{pi}_{label}",
                        issued_tick=tick,
                        moves=prefix,
                        resp=p_resp,
                        wall_ms=p_ms,
                        requested_iters=base_iters,
                        chosen_move=int(p_resp["move"]),
                    )
                tick += 1

            eff_way = base_way
            eff_iters = base_iters
            dec = None
            if controller is not None and prev_rec is not None:
                dec = controller.step(prev_rec, requested_way=base_way)
                probe_cpu_calls += 1
                if dec.applied_to_search:
                    eff_way = dec.effective_way
                    eff_iters = dec.effective_iters
                    if eff_way != base_way:
                        probe_cpu_interventions += 1
                        probe_withdraw_interventions += 1
                    elif eff_iters != base_iters:
                        probe_cpu_interventions += 1
                        probe_early_stop_interventions += 1

            server, resp, _, _, _, did_r = _issue_move(
                server,
                way=eff_way,
                moves=list(path),
                seed=probe_seed_base + 500 + pi,
                iters=eff_iters,
                budget_us=budget_us,
                clear_cache=True,
                fallback_server=opp_server,
                restart_server=restart_server,
            )
            if did_r:
                probe_server_restarts += 1
            if "root_value" not in resp or resp.get("root_value") is None:
                rv_missing_count += 1
            rv = float(resp.get("root_value", 0.0) or 0.0)
            adj = float(dec.adjusted_root_value) if dec is not None else rv
            outs.append(
                {
                    "move": int(resp["move"]),
                    "rv": rv,
                    "adj": adj,
                    "way": eff_way,
                    "iters": eff_iters,
                    "sims": int(resp.get("sims_total") or resp.get("iters") or eff_iters),
                }
            )
            tick += 1

        oa, ob = outs[0], outs[1]
        m_diff = oa["move"] != ob["move"]
        rv_diff = abs(oa["rv"] - ob["rv"])
        a_diff = abs(oa["adj"] - ob["adj"])
        wi_diff = (oa["way"], oa["iters"]) != (ob["way"], ob["iters"])
        if m_diff:
            move_diffs += 1
        if rv_diff > 1e-6:
            value_diffs += 1
        if a_diff > 1e-6:
            adj_value_diffs += 1
        if wi_diff:
            way_or_iters_diffs += 1
        max_rv_diff = max(max_rv_diff, rv_diff)
        max_adj_diff = max(max_adj_diff, a_diff)
        pair_rows.append(
            {
                "pair": pi,
                "move_a": oa["move"],
                "move_b": ob["move"],
                "move_diff": m_diff,
                "rv_diff": round(rv_diff, 6),
                "adj_diff": round(a_diff, 6),
                "way_iters_a": [oa["way"], oa["iters"], oa["sims"]],
                "way_iters_b": [ob["way"], ob["iters"], ob["sims"]],
            }
        )

    return server, {
        "n_pairs": len(TRANSPOSITION_PAIRS),
        "budget_us": budget_us,
        "base_iters": base_iters,
        "move_diffs": move_diffs,
        "value_diffs": value_diffs,
        "adj_value_diffs": adj_value_diffs,
        "way_or_iters_diffs": way_or_iters_diffs,
        "max_rv_diff": round(max_rv_diff, 6),
        "max_adj_diff": round(max_adj_diff, 6),
        "probe_cpu_calls": probe_cpu_calls,
        "probe_cpu_interventions": probe_cpu_interventions,
        "probe_withdraw_interventions": probe_withdraw_interventions,
        "probe_early_stop_interventions": probe_early_stop_interventions,
        "probe_server_restarts": probe_server_restarts,
        "rv_missing_count": rv_missing_count,
        "pairs": pair_rows,
    }


def _slot_deltas(arm_a: dict[str, Any], arm_b: dict[str, Any], opponent: str = "all_matched") -> list[float]:
    if opponent == "all_matched":
        sa = arm_a["slot_records"]
        sb = arm_b["slot_records"]
    else:
        sa = [r for r in arm_a["slot_records"] if r["opponent"] == opponent]
        sb = [r for r in arm_b["slot_records"] if r["opponent"] == opponent]
    def index(records: list[dict[str, Any]]) -> dict[tuple, float]:
        scores = {(r["opponent"], r["opening_idx"], r["arm_color"]): float(r["score"]) for r in records}
        if len(scores) != len(records):
            raise ValueError("duplicate game slot")
        return scores
    left, right = index(sa), index(sb)
    if not left or left.keys() != right.keys():
        raise ValueError("unmatched or empty game slots")
    return [left[key] - right[key] for key in sorted(left)]


def _trace_agreement(arm_a: dict[str, Any], arm_b: dict[str, Any]) -> dict[str, Any]:
    # An opening/colour/ply tuple pairs opportunities, not states.
    left, right = arm_a["move_trace"], arm_b["move_trace"]
    paired = sorted(left.keys() & right.keys())
    common = [k for k in paired if left[k].get("board_key")
              and left[k]["board_key"] == right[k].get("board_key")]
    m_eq = 0
    rv_pairs = 0
    wi_eq = 0
    max_rv = 0.0
    for k in common:
        ta, tb = arm_a["move_trace"][k], arm_b["move_trace"][k]
        if ta["move"] == tb["move"]:
            m_eq += 1
        if (ta["way"], ta["iters"]) == (tb["way"], tb["iters"]):
            wi_eq += 1
        if ta.get("rv") is not None and tb.get("rv") is not None:
            max_rv = max(max_rv, abs(float(ta["rv"]) - float(tb["rv"])))
            rv_pairs += 1
    n = len(common)
    return {
        "paired_slots": len(paired),
        "unmatched_slots": len(left.keys() ^ right.keys()),
        "different_or_missing_board": len(paired) - n,
        "common_states": n,
        "full_state_coverage": n > 0 and n == len(left) == len(right),
        "move_match_rate": round(m_eq / n, 6) if n else None,
        "move_diffs": n - m_eq,
        "exact_way_iters_match_rate": round(wi_eq / n, 6) if n else None,
        "rv_pairs": rv_pairs,
        "max_rv_diff": round(max_rv, 6) if rv_pairs else None,
    }


def _deterministic_seed_tag(arm_name: str, opp: str) -> int:
    # Avoid Python's randomized hash() so CSV CIs are deterministic across processes.
    acc = 0
    for ch in f"{arm_name}|{opp}":
        acc = (acc * 131 + ord(ch)) % 100003
    return SEED_BOOTSTRAP + acc


def _check_children_reaped(procs: Sequence[Any]) -> dict[str, Any]:
    """Verify every tracked child subprocess exited via ``poll() is not None``."""
    unique: list[Any] = []
    seen_ids: set[int] = set()
    for p in procs:
        if p is None:
            continue
        oid = id(p)
        if oid not in seen_ids:
            seen_ids.add(oid)
            unique.append(p)
    unreaped: list[int] = []
    for p in unique:
        if p.poll() is None:
            pid = getattr(p, "pid", None)
            unreaped.append(-1 if pid is None else int(pid))
    return {
        "tracked_children": len(unique),
        "unreaped_child_pids": unreaped,
        "all_children_reaped": bool(unique) and len(unreaped) == 0,
    }


def run_study(out_dir: Path = EVIDENCE_DIR) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    quartz_bin_str = os.environ.get("QUARTZ_BIN", "")
    if not quartz_bin_str:
        raise RuntimeError("QUARTZ_BIN environment variable is required")
    quartz_bin = Path(quartz_bin_str)
    if not (quartz_bin.is_file() and os.access(quartz_bin, os.X_OK)):
        raise RuntimeError(f"QUARTZ_BIN not executable: {quartz_bin}")
    bin_sha = sha256_file(quartz_bin)
    if bin_sha != EXPECTED_BINARY_SHA256:
        raise RuntimeError(f"unexpected QUARTZ_BIN sha256: {bin_sha} != {EXPECTED_BINARY_SHA256}")

    if out_dir.resolve().is_relative_to((ROOT / "production" / "evidence").resolve()):
        raise ValueError("G05 is frozen. Use a separate output directory.")
    out_dir.mkdir(parents=True, exist_ok=True)
    server_env = dict(os.environ)
    server_env.setdefault("OMP_NUM_THREADS", "1")
    server_env.setdefault("RAYON_NUM_THREADS", "1")
    server_env["Q170_CACHE_FAST"] = "1"
    server_env["QUARTZ173_PROD"] = "1"

    t_study0 = time.monotonic_ns()
    tmp_root = Path(tempfile.mkdtemp(prefix="clipr-g05-w-", dir="/tmp"))
    arms: list[dict[str, Any]] = []
    sock_paths_used: list[str] = []
    spawned_procs: list[Any] = []
    ext_worker_hwm_mib: float | None = None
    ext_gpu_mib: float | None = None
    ext_gen2_info: dict[str, Any] = {"present": False, "is_clipr_model": False, "role": "external_reference_baseline"}

    def _track_proc(proc: Any) -> None:
        if proc is not None:
            spawned_procs.append(proc)

    def _track_server(srv: Any) -> None:
        _track_proc(getattr(srv, "_proc", None))

    try:
        # 1. Deterministically rebuild exact G03 CLPRW01 & G04 CLPRCPU01 model versions in temp dir.
        g03_weights = tmp_root / "clipr_g03.clprw"
        g03_meta = train_clipr_quartz_weights(
            g03_weights,
            seed=26030101,
            n_games=64,
            epochs=4,
            batch_size=64,
            lr=2e-3,
            train_device="cpu",
        )
        if g03_meta["weights_sha256"] != EXPECTED_G03_WEIGHTS_SHA256:
            raise RuntimeError(f"G03 weights mismatch: {g03_meta['weights_sha256']}")

        with QuartzServer(quartz_bin, env=server_env, cwd=tmp_root, timeout=15.0) as collect_srv:
            _track_server(collect_srv)
            server_info = collect_srv.request({"cmd": "version"})
            raw_recs, _, _ = g04_study._collect_quartz_games(
                collect_srv,
                n_games=32,
                seed=g04_study.SEED_DATA,
                iters=64,
            )
        cutoff_tick = int(len(raw_recs) * 0.7)
        g04_arch, g04_tensors, g04_meta = train_cpu_controller(
            raw_recs,
            cutoff_tick=cutoff_tick,
            seed=g04_study.SEED_TRAIN,
            epochs=40,
            lr=0.03,
            hidden_dim=24,
            history_mode="trajectory",
        )
        g04_weights = tmp_root / "clipr_g04.clprcpu"
        save_controller_weights(g04_weights, g04_arch, g04_tensors)
        g04_arch, g04_tensors, g04_sha = load_controller_weights(g04_weights)
        if g04_meta["training_data"]["dataset_sha256"] != EXPECTED_G04_DATA_SHA256:
            raise RuntimeError("G04 corrected player-frame training dataset mismatch")
        if g04_sha != EXPECTED_G04_WEIGHTS_SHA256:
            raise RuntimeError(f"G04 controller weights mismatch: {g04_sha}")

        # 2. Run CPU-only arms BEFORE initializing CUDA for clean per-arm memory isolation.
        def _spawn_plain_srv() -> QuartzServer:
            s = QuartzServer(quartz_bin, env=server_env, cwd=tmp_root, timeout=15.0)
            _track_server(s)
            s.configure("tictactoe", clear_cache=True)
            return s

        def _make_gpu_spawner(sock_p: str, eval_p: Path):
            def _spawn() -> QuartzServer:
                s = QuartzServer(quartz_bin, env=server_env, cwd=tmp_root, timeout=15.0)
                _track_server(s)
                s.configure(
                    "tictactoe",
                    gpu_spec=f"bin_io_fast_unix:{sock_p}",
                    evaluator_path=str(eval_p),
                    require_evaluator=True,
                    clear_cache=True,
                )
                return s
            return _spawn

        with QuartzServer(quartz_bin, env=server_env, cwd=tmp_root, timeout=15.0) as opp_srv:
            _track_server(opp_srv)
            srv_d = _spawn_plain_srv()
            try:
                srv_d, arm_d = _play_arm_suite(
                    arm_name="direct",
                    role="factorial_2x2_cell",
                    is_clipr_model=True,
                    cpu_enabled=False,
                    gpu_enabled=False,
                    base_way="direct",
                    controller_mode="none",
                    server=srv_d,
                    opp_server=opp_srv,
                    worker=None,
                    controller=None,
                    model_sha256="",
                    controller_sha256="",
                    expected_eval_sha=None,
                    restart_server=_spawn_plain_srv,
                    note="baseline fixed iters=64; ignores budget_us=8000, hard_budget=false, omits root_value (defaulted 0.0)",
                )
                arms.append(arm_d)
            finally:
                srv_d.close()

            srv_c = _spawn_plain_srv()
            try:
                ctrl_obs = QuartzCpuController(
                    g04_arch,
                    g04_tensors,
                    mode=DEFAULT_AUTHORITY_MODE,
                    cpu_budget_us=2000,
                    low_iters=LOW_ITERS,
                    rng_seed=26050311,
                )
                srv_c, arm_c = _play_arm_suite(
                    arm_name="cpu_only",
                    role="factorial_2x2_cell",
                    is_clipr_model=True,
                    cpu_enabled=True,
                    gpu_enabled=False,
                    base_way="cpu",
                    controller_mode="observe_only",
                    server=srv_c,
                    opp_server=opp_srv,
                    worker=None,
                    controller=ctrl_obs,
                    model_sha256="",
                    controller_sha256=g04_sha,
                    expected_eval_sha=None,
                    restart_server=_spawn_plain_srv,
                    note="G04 safe default observe_only; observer_kind=stat (no plastic_ctm)",
                )
                arms.append(arm_c)
            finally:
                srv_c.close()

            srv_ca = _spawn_plain_srv()
            try:
                ctrl_act = QuartzCpuController(
                    g04_arch,
                    g04_tensors,
                    mode="active",
                    cpu_budget_us=2000,
                    low_iters=LOW_ITERS,
                    rng_seed=26050312,
                )
                srv_ca, arm_ca = _play_arm_suite(
                    arm_name="cpu_only_diag_active",
                    role="diagnostic_active_probe",
                    is_clipr_model=True,
                    cpu_enabled=True,
                    gpu_enabled=False,
                    base_way="cpu",
                    controller_mode="active",
                    server=srv_ca,
                    opp_server=opp_srv,
                    worker=None,
                    controller=ctrl_act,
                    model_sha256="",
                    controller_sha256=g04_sha,
                    expected_eval_sha=None,
                    restart_server=_spawn_plain_srv,
                    note="diagnostic only (not default); adapter-layer coupling, no plastic_ctm",
                )
                arms.append(arm_ca)
            finally:
                srv_ca.close()

            # 3. Initialize deterministic CUDA and run GPU + coupled CPU+GPU arms.
            import torch

            configure_deterministic_runtime(26050321, use_cuda=True)
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA required for G05 gpu_only and cpu_plus_gpu arms")
            cuda_meta = {
                "torch": torch.__version__,
                "cuda_runtime": torch.version.cuda,
                "cudnn_version": torch.backends.cudnn.version(),
                "gpu_name": torch.cuda.get_device_name(0),
                "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
                "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
                "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG", ""),
            }

            with paired_quartz_gpu_server(
                quartz_bin,
                g03_weights,
                device="cuda:0",
                fast_forward=False,
                cwd=tmp_root,
                timeout=15.0,
            ) as (worker_g, srv_g, _conf_g):
                _track_server(srv_g)
                sock_paths_used.append(worker_g.sock_path)
                cur_g = srv_g
                try:
                    cur_g, arm_g = _play_arm_suite(
                        arm_name="gpu_only",
                        role="factorial_2x2_cell",
                        is_clipr_model=True,
                        cpu_enabled=False,
                        gpu_enabled=True,
                        base_way="gpu",
                        controller_mode="none",
                        server=cur_g,
                        opp_server=opp_srv,
                        worker=worker_g,
                        controller=None,
                        model_sha256=g03_meta["weights_sha256"],
                        controller_sha256="",
                        expected_eval_sha=g03_meta["weights_sha256"],
                        restart_server=_make_gpu_spawner(worker_g.sock_path, g03_weights),
                        note="G03 strict CLPRW01 QZ173 worker; observer_kind=stat",
                    )
                    arms.append(arm_g)
                finally:
                    if cur_g is not srv_g:
                        cur_g.close()

            with paired_quartz_gpu_server(
                quartz_bin,
                g03_weights,
                device="cuda:0",
                fast_forward=False,
                cwd=tmp_root,
                timeout=15.0,
            ) as (worker_cg, srv_cg, _conf_cg):
                _track_server(srv_cg)
                sock_paths_used.append(worker_cg.sock_path)
                ctrl_cg_obs = QuartzCpuController(
                    g04_arch,
                    g04_tensors,
                    mode=DEFAULT_AUTHORITY_MODE,
                    cpu_budget_us=2000,
                    low_iters=LOW_ITERS,
                    rng_seed=26050322,
                )
                cur_cg = srv_cg
                try:
                    cur_cg, arm_cg = _play_arm_suite(
                        arm_name="cpu_plus_gpu",
                        role="factorial_2x2_cell",
                        is_clipr_model=True,
                        cpu_enabled=True,
                        gpu_enabled=True,
                        base_way="gpu",
                        controller_mode="observe_only",
                        server=cur_cg,
                        opp_server=opp_srv,
                        worker=worker_cg,
                        controller=ctrl_cg_obs,
                        model_sha256=g03_meta["weights_sha256"],
                        controller_sha256=g04_sha,
                        expected_eval_sha=g03_meta["weights_sha256"],
                        restart_server=_make_gpu_spawner(worker_cg.sock_path, g03_weights),
                        note="G03 GPU + G04 observe_only coupled in CLIPR adapter (no plastic_ctm)",
                    )
                    arms.append(arm_cg)
                finally:
                    if cur_cg is not srv_cg:
                        cur_cg.close()

            with paired_quartz_gpu_server(
                quartz_bin,
                g03_weights,
                device="cuda:0",
                fast_forward=False,
                cwd=tmp_root,
                timeout=15.0,
            ) as (worker_cga, srv_cga, _conf_cga):
                _track_server(srv_cga)
                sock_paths_used.append(worker_cga.sock_path)
                ctrl_cg_act = QuartzCpuController(
                    g04_arch,
                    g04_tensors,
                    mode="active",
                    cpu_budget_us=2000,
                    low_iters=LOW_ITERS,
                    rng_seed=26050323,
                )
                cur_cga = srv_cga
                try:
                    cur_cga, arm_cga = _play_arm_suite(
                        arm_name="cpu_plus_gpu_diag_active",
                        role="diagnostic_active_probe",
                        is_clipr_model=True,
                        cpu_enabled=True,
                        gpu_enabled=True,
                        base_way="gpu",
                        controller_mode="active",
                        server=cur_cga,
                        opp_server=opp_srv,
                        worker=worker_cga,
                        controller=ctrl_cg_act,
                        model_sha256=g03_meta["weights_sha256"],
                        controller_sha256=g04_sha,
                        expected_eval_sha=g03_meta["weights_sha256"],
                        restart_server=_make_gpu_spawner(worker_cga.sock_path, g03_weights),
                        note="diagnostic only (not default); adapter-layer coupling, no plastic_ctm",
                    )
                    arms.append(arm_cga)
                finally:
                    if cur_cga is not srv_cga:
                        cur_cga.close()

            # Release CLIPR CUDA allocator cache before spawning external reference worker.
            gc.collect()
            torch.cuda.empty_cache()

            # 4. External reference baseline: QUARTZ Gen2 (NEVER counted as a CLIPR model).
            gen2_worker, gen2_model = _resolve_gen2_ref(quartz_bin)
            if gen2_worker is not None and gen2_model is not None:
                gen2_sha = sha256_file(gen2_model)
                ext_proc: subprocess.Popen[str] | None = None
                ext_td: Path | None = None
                try:
                    ext_proc, ext_td, ext_ready = _start_external_gen2_worker(gen2_worker, gen2_model)
                    _track_proc(ext_proc)
                    ext_sock = str(ext_ready["socks"]["tictactoe"])
                    sock_paths_used.append(ext_sock)
                    ext_spawner = _make_gpu_spawner(ext_sock, gen2_model)
                    srv_g2 = ext_spawner()
                    try:
                        srv_g2, ext_arm = _play_arm_suite(
                            arm_name="quartz_gen2_ref",
                            role="external_reference_baseline",
                            is_clipr_model=False,
                            cpu_enabled=False,
                            gpu_enabled=True,
                            base_way="gpu",
                            controller_mode="none",
                            server=srv_g2,
                            opp_server=opp_srv,
                            worker=None,
                            controller=None,
                            model_sha256=gen2_sha,
                            controller_sha256="",
                            expected_eval_sha=gen2_sha,
                            restart_server=ext_spawner,
                            note="external QUARTZ Gen2 ref only (NOT a CLIPR model); uninstrumented RPC hooks",
                        )
                    finally:
                        srv_g2.close()
                    ext_worker_hwm_mib = _proc_vm_mib(ext_proc.pid, "VmHWM")
                    ext_gpu_mib = _nvidia_smi_pid_mib(ext_proc.pid)
                    ext_arm["external_worker_hwm_mib"] = ext_worker_hwm_mib
                    ext_arm["external_worker_gpu_mib"] = ext_gpu_mib
                    arms.append(ext_arm)
                    ext_gen2_info = {
                        "present": True,
                        "is_clipr_model": False,
                        "role": "external_reference_baseline",
                        "worker_basename": gen2_worker.name,
                        "model_basename": gen2_model.name,
                        "model_sha256": gen2_sha,
                        "matches_expected_sha256": gen2_sha == EXPECTED_GEN2_SHA256,
                            "rpc_hook_instrumentation": "uninstrumented_external_subprocess",
                            "external_worker_hwm_mib": ext_worker_hwm_mib,
                            "external_worker_gpu_mib": ext_gpu_mib,
                        }
                finally:
                    _stop_external_gen2_worker(ext_proc, ext_td)

        # Compute paired factorial contrasts and G05 fail-rule verdict.
        by_name = {a["arm"]: a for a in arms}
        d_arm = by_name["direct"]
        c_arm = by_name["cpu_only"]
        ca_arm = by_name["cpu_only_diag_active"]
        g_arm = by_name["gpu_only"]
        cg_arm = by_name["cpu_plus_gpu"]
        cga_arm = by_name["cpu_plus_gpu_diag_active"]

        def _contrast(
            a: dict[str, Any],
            b: dict[str, Any],
            tag: str,
            *,
            confounded_with_direct_budget: bool = False,
        ) -> dict[str, Any]:
            deltas = _slot_deltas(a, b, opponent="all_matched")
            ci = _paired_ci(deltas, seed=_deterministic_seed_tag(tag, "all_matched"))
            out: dict[str, Any] = {
                "contrast": f"{a['arm']} - {b['arm']}",
                "bootstrap_seed_tag": f"{tag}|all_matched",
                "paired_score_delta": ci,
                "p50_ms_delta": round(float(a["latency_ms"]["p50_ms"]) - float(b["latency_ms"]["p50_ms"]), 4),
                "p99_ms_delta": round(float(a["latency_ms"]["p99_ms"]) - float(b["latency_ms"]["p99_ms"]), 4),
                "overrun_rate_delta": round(float(a["deadline_overrun_rate"]) - float(b["deadline_overrun_rate"]), 6),
                "agreement": _trace_agreement(a, b),
            }
            if confounded_with_direct_budget:
                out["confound_warning"] = (
                    "Confounded: direct ignores budget_us=8000, rejects hard_budget=True, runs fixed "
                    "iters=64, and omits root_value, while quartz_prod ignores iters=64 "
                    "under budget_us=8000 and runs time-bounded sims_total=1024 with hard_budget=True."
                )
            return out

        def _interaction(cg: dict[str, Any], g: dict[str, Any], c: dict[str, Any], d: dict[str, Any], tag: str) -> dict[str, Any]:
            d_cg_g = _slot_deltas(cg, g, "all_matched")
            d_c_d = _slot_deltas(c, d, "all_matched")
            inter = [x - y for x, y in zip(d_cg_g, d_c_d)]
            return _paired_ci(inter, seed=_deterministic_seed_tag(tag, "inter"))

        # Seed tags for *_vs_direct contrasts match arm["arm"] used in four_way.csv.
        factorial_effects = {
            "gpu_main_effect": _contrast(g_arm, d_arm, g_arm["arm"], confounded_with_direct_budget=True),
            "cpu_main_observe_only": _contrast(c_arm, d_arm, c_arm["arm"], confounded_with_direct_budget=True),
            "cpu_cond_gpu_observe_only": _contrast(cg_arm, g_arm, "cpu_obs_cond_gpu"),
            "interaction_observe_only": _interaction(cg_arm, g_arm, c_arm, d_arm, "inter_obs"),
            "cpu_main_diag_active": _contrast(ca_arm, d_arm, ca_arm["arm"], confounded_with_direct_budget=True),
            "cpu_cond_gpu_diag_active": _contrast(cga_arm, g_arm, "cpu_act_cond_gpu"),
            "interaction_diag_active": _interaction(cga_arm, g_arm, ca_arm, d_arm, "inter_act"),
        }
        if "quartz_gen2_ref" in by_name:
            g2 = by_name["quartz_gen2_ref"]
            factorial_effects["external_gen2_vs_direct"] = _contrast(
                g2, d_arm, g2["arm"], confounded_with_direct_budget=True
            )
            factorial_effects["external_gen2_vs_gpu_only"] = _contrast(g2, g_arm, "g2_vs_g")

        obs_ag = factorial_effects["cpu_cond_gpu_observe_only"]["agreement"]
        act_ci = factorial_effects["cpu_cond_gpu_diag_active"]["paired_score_delta"]
        act_tp = cga_arm["transposition_wall"]
        g_tp = g_arm["transposition_wall"]
        observe_only_matches_gpu = bool(obs_ag["full_state_coverage"] and obs_ag["move_diffs"] == 0)
        diag_active_intervened = bool(cga_arm["cpu_interventions"] > 0)
        diag_active_beneficial = bool(
            diag_active_intervened
            and float(act_ci["boot_low"]) > 0.0
            and int(act_tp["move_diffs"]) <= int(g_tp["move_diffs"])
            and float(cga_arm["deadline_overrun_rate"]) <= float(g_arm["deadline_overrun_rate"])
        )
        g05_fail_rule = {
            "observe_only_gpu_eq_cpu_plus_gpu": observe_only_matches_gpu,
            "observe_only_move_match_rate": obs_ag["move_match_rate"],
            "observe_only_cpu_interventions": int(cg_arm["cpu_interventions"]),
            "observe_only_advisory_would_intervene": int(cg_arm["advisory_would_intervene"]),
            "diag_active_controller_intervened": diag_active_intervened,
            "diag_active_cpu_interventions": int(cga_arm["cpu_interventions"]),
            "diag_active_withdraw_interventions": int(cga_arm["withdraw_interventions"]),
            "diag_active_early_stop_interventions": int(cga_arm["early_stop_interventions"]),
            "diag_active_early_stop_noop_under_budget": int(cga_arm["early_stop_noop_under_budget"]),
            "diag_active_early_stop_exceeded_cap_observed": int(cga_arm["early_stop_exceeded_cap_observed"]),
            "diag_active_effective_search_path_interventions": int(cga_arm["effective_search_path_interventions"]),
            "diag_active_score_delta_vs_gpu": act_ci,
            "diag_active_screen_passed": diag_active_beneficial,
            "diag_active_beneficial_proven": False,
            "matched_total_cost": False,
            "active_controller_default_allowed": False,
            "keep_unverified_paths_off": True,
            "reason": (
                "Diagnostic only. No matched end-to-end training and inference budget. "
                "Active withdrawal can switch to fixed-iteration direct search. "
                "No active controller or combined path is promoted."
            ),
        }

        # Deterministic CSV rows (avoid randomized hash()).
        # Per-opponent rows contain strictly per-opponent arena metrics; arm-only probe/peak columns
        # are populated on all_matched only to avoid duplicating arm aggregates into opponent rows.
        csv_rows: list[dict[str, Any]] = []
        for arm in arms:
            tp = arm["transposition_wall"]
            for opp in (*OPPONENTS, "all_matched"):
                s = arm["by_opponent"][opp]
                lat = s["latency_ms"]
                is_all = opp == "all_matched"
                deltas = _slot_deltas(arm, d_arm, opponent=opp)
                ci = _paired_ci(deltas, seed=_deterministic_seed_tag(arm["arm"], opp))
                csv_rows.append(
                    {
                        "arm": arm["arm"],
                        "role": arm["role"],
                        "is_clipr_model": str(arm["is_clipr_model"]).lower(),
                        "cpu_enabled": str(arm["cpu_enabled"]).lower(),
                        "gpu_enabled": str(arm["gpu_enabled"]).lower(),
                        "controller_mode": arm["controller_mode"],
                        "observer_kind": arm["observer_kind"],
                        "opponent": opp,
                        "games": s["games"],
                        "wins": s["wins"],
                        "draws": s["draws"],
                        "losses": s["losses"],
                        "score_rate": s["score_rate"],
                        "paired_delta_vs_direct": ci["mean"],
                        "ci95_low": ci["boot_low"],
                        "ci95_high": ci["boot_high"],
                        "legal_moves": s["legal_moves"],
                        "total_moves": s["total_moves"],
                        "legal_move_rate": s["legal_move_rate"],
                        "fallbacks": s["fallbacks"],
                        "live_rpc_calls": "" if s["live_rpc_calls"] is None else s["live_rpc_calls"],
                        "live_gpu_forwards": "" if s["live_gpu_forwards"] is None else s["live_gpu_forwards"],
                        "live_forward_hook_calls": "" if s["live_forward_hook_calls"] is None else s["live_forward_hook_calls"],
                        "cpu_controller_calls": s["cpu_controller_calls"],
                        "cpu_interventions": s["cpu_interventions"],
                        "withdraw_interventions": s["withdraw_interventions"],
                        "early_stop_interventions": s["early_stop_interventions"],
                        "advisory_would_intervene": s["advisory_would_intervene"],
                        "transposition_pairs": tp["n_pairs"] if is_all else "",
                        "transposition_move_diffs": tp["move_diffs"] if is_all else "",
                        "transposition_value_diffs": tp["value_diffs"] if is_all else "",
                        "transposition_max_rv_diff": tp["max_rv_diff"] if is_all else "",
                        "p50_ms": lat["p50_ms"],
                        "p95_ms": lat["p95_ms"],
                        "p99_ms": lat["p99_ms"],
                        "max_ms": lat["max_ms"],
                        "budget_us": arm["budget_us"],
                        "hard_budget": str(arm["hard_budget"]).lower(),
                        "deadline_overruns": s["deadline_overruns"],
                        "deadline_overrun_rate": s["deadline_overrun_rate"],
                        "peak_rss_mib": arm["peak_rss_mib"] if is_all else "",
                        "child_hwm_mib": ("" if arm["child_hwm_mib"] is None else arm["child_hwm_mib"]) if is_all else "",
                        "peak_cuda_alloc_mib": ("" if arm["peak_cuda_alloc_mib"] is None else arm["peak_cuda_alloc_mib"]) if is_all else "",
                        "peak_cuda_reserved_mib": ("" if arm["peak_cuda_reserved_mib"] is None else arm["peak_cuda_reserved_mib"]) if is_all else "",
                        "model_sha256": arm["model_sha256"],
                        "controller_sha256": arm["controller_sha256"],
                        "note": arm["note"],
                    }
                )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    # Check zero leaked /tmp/clipr-g05-* sockets/dirs and verify every child subprocess exited.
    leaked = sorted(p.name for p in Path("/tmp").glob("clipr-g05-*"))
    max_sock_bytes = max((len(s.encode("utf-8")) for s in sock_paths_used), default=0)
    reap_info = _check_children_reaped(spawned_procs)
    cleanup_check = {
        "sock_path_max_bytes": max_sock_bytes,
        "sock_path_under_108": max_sock_bytes < 108,
        "leaked_socket_names": leaked,
        "leaked_sockets": len(leaked),
        **reap_info,
        "passed": (max_sock_bytes < 108) and (len(leaked) == 0) and bool(reap_info["all_children_reaped"]),
    }

    # Store per-game denominators and action evidence separately for independent replay.
    replay_path = out_dir / "games.json.gz"
    replay = {a["arm"]: {k: a[k] for k in ("slot_records", "move_trace")} for a in arms}
    replay_path.write_bytes(gzip.compress(
        json.dumps(replay, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(), mtime=0
    ))
    arm_summaries: dict[str, Any] = {}
    for arm in arms:
        entry = {k: v for k, v in arm.items() if k not in ("slot_records", "move_trace")}
        arm_summaries[arm["arm"]] = entry

    parity_payload: dict[str, Any] = {
        "schema": "clipr-g05-parity/2",
        "replay": {"file": replay_path.name, "sha256": sha256_file(replay_path)},
        "node": "G05",
        "clipr_version": __version__,
        "defaults": {"policy": policies.DEFAULT, "style": policies.DEFAULT_STYLE},
        "total_study_wall_ms": round((time.monotonic_ns() - t_study0) / 1e6, 3),
        "identity": {
            "binary_name": quartz_bin.name,
            "binary_sha256": bin_sha,
            "server_info": server_info,
            "lane": "tictactoe",
            "protocol": "QZ173/bin_io_fast_unix",
            "native_plastic_ctm_used": False,
            "d8b_06_compliant": True,
            "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            "numpy": np.__version__,
            "host_load_avg": [round(x, 2) for x in os.getloadavg()] if hasattr(os, "getloadavg") else None,
            **cuda_meta,
        },
        "model_versions": {
            "clipr_g03_gpu": {
                "format": "CLPRW01",
                "weights_sha256": g03_meta["weights_sha256"],
                "weights_digest": g03_meta["weights_digest"],
                "param_count": g03_meta["param_count"],
                "matches_g03_sha256": g03_meta["weights_sha256"] == EXPECTED_G03_WEIGHTS_SHA256,
                "origin": "deterministic_rebuild_from_G03_seed_26030101",
            },
            "clipr_g04_cpu": {
                "format": "CLPRCPU01",
                "weights_sha256": g04_sha,
                "param_count": g04_meta["param_count"],
                "matches_g04_sha256": g04_sha == EXPECTED_G04_WEIGHTS_SHA256,
                "origin": "player_to_move_at_issue_uniform_rollout_26040101_26040201",
                "training_data_sha256": g04_meta["training_data"]["dataset_sha256"],
            },
            "external_quartz_gen2_ref": ext_gen2_info,
        },
        "protocol": {
            "game": "mnk_3x3_3_tictactoe",
            "n_openings": len(OPENINGS),
            "openings": [list(o) for o in OPENINGS],
            "opponents": list(OPPONENTS),
            "colors_alternated": True,
            "games_per_arm": len(OPENINGS) * len(OPPONENTS) * 2,
            "budget_us": BUDGET_US,
            "budget_reserve_us": BUDGET_RESERVE_US,
            "requested_iters": REQUESTED_ITERS,
            "low_iters": LOW_ITERS,
            "opp_iters": OPP_ITERS,
            "direct_hard_budget_note": (
                "QUARTZ baseline search (way='direct') ignores budget_us=8000, rejects "
                "budget_scope/budget_reserve_us/hard_budget per clipr_net.quartz contract, runs "
                "fixed iters=64, and omits root_value/sims_total/deadline_miss/early_stopped "
                "(missing trace values are excluded from value comparisons)."
            ),
            "iters_under_budget_note": (
                "QUARTZ quartz_prod ignores iters (64 or 16) when budget_us=8000 is supplied "
                "(runs time-bounded sims_total=1024); therefore early_stop_low_iters interventions "
                "are no-ops on sims_total in wall-clock mode, and only withdraw_to_direct changes "
                "the search path under budget_us=8000. A separate iteration-bounded transposition "
                "sub-probe verifies early_stop_low_iters (64 -> 16 sims) on active arms."
            ),
            "confound_disclosure": (
                "cpu_main_*, gpu_main_effect, and external_gen2_vs_direct confound device/controller "
                "presence with a 16x simulation budget gap (quartz_prod time-bounded sims_total=1024 "
                "vs direct fixed iters=64), hard_budget=True vs False, and root_value omission on "
                "direct. Conditional GPU contrasts start with the same requested budget, "
                "but active withdrawal can switch to the fixed-iteration direct path."
            ),
            "four_way_csv_scope_note": (
                "four_way.csv reports strictly arena-scoped per-opponent move/hook/controller/latency/"
                "overrun metrics (summed in all_matched). Arm-only transposition probe and process "
                "peak memory columns are populated on all_matched only. Separate tp_wall and tp_iter "
                "live GPU forward counts are recorded in parity.json."
            ),
            "seeds": {
                "arena_base": SEED_ARENA_BASE,
                "opponent_base": SEED_OPP_BASE,
                "probe_base": SEED_PROBE_BASE,
                "bootstrap": SEED_BOOTSTRAP,
                "g03_model_rebuild": 26030101,
                "g04_model_rebuild_data": g04_study.SEED_DATA,
                "g04_model_rebuild_train": g04_study.SEED_TRAIN,
            },
        },
        "factorial_effects": factorial_effects,
        "g05_fail_rule": g05_fail_rule,
        "cleanup_check": cleanup_check,
        "arms": arm_summaries,
    }

    csv_path = out_dir / "four_way.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        writer.writerows(csv_rows)

    json_path = out_dir / "parity.json"
    json_path.write_text(json.dumps(parity_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return csv_rows, parity_payload


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=EVIDENCE_DIR)
    args = ap.parse_args()
    rows, parity = run_study(args.out_dir)
    csv_b = (args.out_dir / "four_way.csv").stat().st_size
    json_b = (args.out_dir / "parity.json").stat().st_size
    print(
        json.dumps(
            {
                "four_way_csv_rows": len(rows),
                "four_way_csv_bytes": csv_b,
                "parity_json_bytes": json_b,
                "cleanup_passed": parity["cleanup_check"]["passed"],
                "active_default_allowed": parity["g05_fail_rule"]["active_controller_default_allowed"],
                "total_study_wall_ms": parity["total_study_wall_ms"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
