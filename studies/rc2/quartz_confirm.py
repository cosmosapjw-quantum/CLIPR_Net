"""RC2 node Q1: matched Quartz 2x2 separation study (CPU-safe + gated GPU).

Follows L1 lock ``production/rc2/validation/L1/lock.json`` (reserved seed pool
``44070000..44089999``, bootstrap seed ``44009999``) while strictly preserving:
- Runtime defaults: ``policies.DEFAULT == 'direct'``, ``DEFAULT_STYLE == 'mlp'``,
  Quartz CPU ``'observe_only'``, ``active=OFF``, ``cpu_plus_gpu=OFF``.
- External GPU non-interference: two-step ``nvidia-smi`` GPU-Idle Gate (5 s apart).
  When FALSE, never initializes CUDA, forces ``CUDA_VISIBLE_DEVICES=''``, runs the
  full CPU equal-wall-clock track, companion equal-sim bridge, 3x12 transposition
  probes, cache/future-leakage audits, and F3 210-row live re-verification, and
  marks GPU cells ``'deferred_external_gpu_occupied'``.
- Equal-wall-clock separation: baseline is ``timed_base_cpu`` (pure QUARTZ
  ``way='cpu'``, ``controller=None``) under ``budget_us=8000, hard_budget=True,
  budget_scope='request', budget_reserve_us=1250``. Active CPU withdrawal falls
  back to ``timed_base_cpu`` under the *remaining* ``budget_us`` (never untimed
  ``direct``). Controller CPU time is charged inside the single request wall span.
- Companion equal-sim bridge (``iters=64``, ``virtual_clock_blocks=4`` +
  ``direct`` ``iters=64``) is reported separately and never mixed into wall-clock
  contrasts.
- Strict AF_UNIX short socket paths (``/tmp/clipr-rc2-q1-*``, <108 B) and
  try/finally child PID and socket cleanup (never broad ``pkill``).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clipr_net import __version__, policies  # noqa: E402
from clipr_net.games import MNK  # noqa: E402
from clipr_net.quartz import QuartzError, QuartzServer, QuartzUnavailable, observed_way  # noqa: E402
from clipr_net.quartz_cpu import (  # noqa: E402
    DEFAULT_AUTHORITY_MODE,
    QuartzCpuController,
    TelemetryRecord,
    load_controller_weights,
    save_controller_weights,
    sha256_file,
    train_cpu_controller,
    wilson_interval,
)
from clipr_net.quartz_gpu import (  # noqa: E402
    configure_deterministic_runtime,
    paired_quartz_gpu_server,
    train_clipr_quartz_weights,
    validate_unix_sock_path,
)

# Import pilot helpers strictly read-only for exact F3 replay & transposition pairs.
GAMES_DIR = ROOT / "studies" / "games"
if str(GAMES_DIR) not in sys.path:
    sys.path.insert(0, str(GAMES_DIR))
import quartz_cpu as g04_study  # noqa: E402

SCHEMA_FACTORIAL = "clipr-rc2-q1-factorial/1"
SCHEMA_SUMMARY = "clipr-rc2-q1-summary/1"
LOCK_PATH = ROOT / "production" / "rc2" / "validation" / "L1" / "lock.json"
OUT_DIR_DEFAULT = ROOT / "production" / "rc2" / "validation" / "Q1"
PILOT_QFINAL_DIR = ROOT / "production" / "rc2" / "pilots" / "qfinal"

HISTORICAL_QUARTZ_SHA256 = "09b2386a8388a69db069e0b10e6330c91f0c245d798044881b6e0794c8640400"
EXPECTED_F3_DATASET_SHA256 = "6401d0c5cf6b47601d7f601173ab9261fbeb605d8183be47d2df0dc0801625ff"

BUDGET_US = 8000
BUDGET_RESERVE_US = 1250
REQUESTED_ITERS = 64
LOW_ITERS = 16
OPP_ITERS = 64
VIRTUAL_CLOCK_BLOCKS = 4
CTRL_CPU_BUDGET_US = 2000
GPU_IDLE_UTIL_MAX_PCT = 5
GPU_IDLE_MEM_MAX_MIB = 500
GPU_IDLE_WAIT_S = 5.0
MEDIAN_RATIO_MAX = 1.05
P90_RATIO_MAX = 1.10
BOOTSTRAP_RESAMPLES = 4000
ALPHA = 0.05
DELTA_MIN = 0.05

OPENINGS: tuple[tuple[int, ...], ...] = (
    (),
    (0,), (1,), (2,), (3,), (4,), (5,), (6,), (7,), (8,),
    (0, 4), (4, 0), (0, 8), (2, 4), (1, 4), (4, 2),
)
OPPONENTS: tuple[str, ...] = ("seeded_uniform_legal", "quartz_direct_opp")
TRANSPOSITION_PAIRS: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...] = g04_study.TRANSPOSITION_PAIRS

DEFERRED_GPU_ARMS: tuple[tuple[str, str, bool, bool, bool, str], ...] = (
    ("gpu_pattern", "factorial_2x2_cell", True, False, True, "none"),
    ("cpu_plus_gpu_observe", "factorial_2x2_cell", True, True, True, "observe_only"),
    ("cpu_plus_gpu_active", "diagnostic_active_probe", True, True, True, "active"),
    ("quartz_gen2_ref", "external_reference_baseline", False, False, True, "none"),
)

SECTION5_PHASES: tuple[str, ...] = (
    "init_train",
    "data_encode",
    "propose_align",
    "graph_attention",
    "interact_reconstruct",
    "backward_opt",
    "iterative_refine",
    "crossfit_stat",
    "explore_random",
    "external_controller",
    "memory_cache",
    "device_transfer_sync",
    "withdraw_switch_reentry",
    "feedback_eval",
)


def _derive_seed(*parts: int | str) -> int:
    """Derive a deterministic positive 31-bit integer seed without colliding across slots."""
    h = hashlib.blake2b(digest_size=8)
    for p in parts:
        h.update(str(p).encode("utf-8"))
        h.update(b"|")
    return 1 + (int.from_bytes(h.digest(), "little") % ((1 << 31) - 2))


def _canonical_json_sha256(obj: Any) -> str:
    data = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def _proc_vm_mib(pid: int | None, field: str = "VmHWM") -> float | None:
    if pid is None or pid <= 0:
        return None
    try:
        for line in Path(f"/proc/{int(pid)}/status").read_text(encoding="utf-8").splitlines():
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


def _sanitize_project_name(cmdline: str) -> str:
    """Extract only a public-safe project tag without any absolute path or user name."""
    lower = cmdline.lower()
    for tag in ("quartz_v13_20261220", "mosaic-ode", "clipr_net"):
        if tag in lower:
            return tag
    return "external"


def _parse_int_field(raw: str) -> int | None:
    s = raw.strip().split()[0] if raw.strip() else ""
    try:
        return int(float(s))
    except ValueError:
        return None


def _single_nvidia_smi_check(check_index: int) -> dict[str, Any]:
    """Run one read-only nvidia-smi query with public-safe app sanitization."""
    try:
        gpu_out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        apps_out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {
            "check_index": check_index,
            "nvidia_smi_ok": False,
            "gpu_name": None,
            "utilization_gpu_pct": None,
            "memory_used_mib": None,
            "memory_total_mib": None,
            "compute_apps": [],
            "idle": False,
        }

    if gpu_out.returncode != 0 or not gpu_out.stdout.strip():
        return {
            "check_index": check_index,
            "nvidia_smi_ok": False,
            "gpu_name": None,
            "utilization_gpu_pct": None,
            "memory_used_mib": None,
            "memory_total_mib": None,
            "compute_apps": [],
            "idle": False,
        }

    parts = [p.strip() for p in gpu_out.stdout.strip().splitlines()[0].split(",")]
    gpu_name = parts[0] if len(parts) >= 1 else None
    util_pct = _parse_int_field(parts[1]) if len(parts) >= 2 else None
    mem_used = _parse_int_field(parts[2]) if len(parts) >= 3 else None
    mem_total = _parse_int_field(parts[3]) if len(parts) >= 4 else None

    apps: list[dict[str, Any]] = []
    if apps_out.returncode == 0:
        for line in apps_out.stdout.strip().splitlines():
            if not line.strip():
                continue
            ap = [x.strip() for x in line.split(",")]
            pid = _parse_int_field(ap[0]) if len(ap) >= 1 else None
            raw_name = ap[1] if len(ap) >= 2 else ""
            used_mib = _parse_int_field(ap[2]) if len(ap) >= 3 else None
            apps.append(
                {
                    "pid": pid,
                    "process_basename": Path(raw_name).name if raw_name else "unknown",
                    "project": _sanitize_project_name(raw_name),
                    "used_memory_mib": used_mib,
                }
            )

    idle = (
        len(apps) == 0
        and util_pct is not None
        and util_pct <= GPU_IDLE_UTIL_MAX_PCT
        and mem_used is not None
        and mem_used < GPU_IDLE_MEM_MAX_MIB
    )
    return {
        "check_index": check_index,
        "nvidia_smi_ok": True,
        "gpu_name": gpu_name,
        "utilization_gpu_pct": util_pct,
        "memory_used_mib": mem_used,
        "memory_total_mib": mem_total,
        "compute_apps": apps,
        "idle": bool(idle),
    }


def check_gpu_idle_gate(wait_seconds: float = GPU_IDLE_WAIT_S, *, max_retries: int = 3) -> dict[str, Any]:
    """Two nvidia-smi checks spaced ``wait_seconds`` apart with passive retry for transient spikes."""
    for attempt in range(max_retries + 1):
        c1 = _single_nvidia_smi_check(1)
        if wait_seconds > 0:
            time.sleep(wait_seconds)
        c2 = _single_nvidia_smi_check(2)
        gate_passed = bool(c1["idle"] and c2["idle"])
        if gate_passed or attempt >= max_retries or wait_seconds <= 0:
            return {
                "gate_passed": gate_passed,
                "attempt": attempt + 1,
                "wait_seconds_between_checks": float(wait_seconds),
                "util_threshold_pct": GPU_IDLE_UTIL_MAX_PCT,
                "mem_threshold_mib": GPU_IDLE_MEM_MAX_MIB,
                "require_empty_compute_apps": True,
                "external_jobs_interrupted": False,
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "") if gate_passed else "",
                "checks": [c1, c2],
            }
        time.sleep(wait_seconds)
    raise AssertionError("unreachable")


def _pcts_ms(values_ms: Sequence[float]) -> dict[str, float | int]:
    if not values_ms:
        return {"n": 0, "p50_ms": 0.0, "p90_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0, "mean_ms": 0.0}
    arr = np.asarray(values_ms, dtype=np.float64)
    return {
        "n": int(arr.size),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p90_ms": round(float(np.percentile(arr, 90)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "max_ms": round(float(np.max(arr)), 4),
        "mean_ms": round(float(np.mean(arr)), 4),
    }


def _pure_mnk3_terminal(moves: Sequence[int]) -> int:
    """Independent pure-rules MNK(3,3,3) replay returning +1 (X win), -1 (O win), or 0 (draw)."""
    board = [0] * 9
    lines = (
        (0, 1, 2), (3, 4, 5), (6, 7, 8),
        (0, 3, 6), (1, 4, 7), (2, 5, 8),
        (0, 4, 8), (2, 4, 6),
    )
    winner = 0
    for ply, mv in enumerate(moves):
        if winner != 0:
            raise ValueError(f"move played after terminal at ply {ply}")
        if type(mv) is not int or not (0 <= mv < 9):
            raise ValueError(f"invalid move index {mv!r}")
        if board[mv] != 0:
            raise ValueError(f"occupied cell {mv} at ply {ply}")
        player = 1 if (ply % 2 == 0) else 2
        board[mv] = player
        for a, b, c in lines:
            if board[a] == board[b] == board[c] == player:
                winner = 1 if player == 1 else -1
                break
    if winner != 0:
        return winner
    if 0 in board:
        raise ValueError("truncated non-terminal game")
    return 0


def _runtime_defaults_snapshot() -> dict[str, Any]:
    return {
        "policies_default": str(policies.DEFAULT),
        "default_style": str(policies.DEFAULT_STYLE),
        "quartz_cpu_mode": str(DEFAULT_AUTHORITY_MODE),
        "quartz_active": False,
        "quartz_cpu_plus_gpu": False,
    }


def _check_runtime_defaults() -> dict[str, Any]:
    snap = _runtime_defaults_snapshot()
    if snap["policies_default"] != "direct":
        raise RuntimeError(f"policies.DEFAULT mutated: {snap['policies_default']!r}")
    if snap["default_style"] != "mlp":
        raise RuntimeError(f"DEFAULT_STYLE mutated: {snap['default_style']!r}")
    if snap["quartz_cpu_mode"] != "observe_only":
        raise RuntimeError(f"Quartz CPU default mode mutated: {snap['quartz_cpu_mode']!r}")
    return snap


def _verify_quartz_binary(quartz_bin: Path, lock: Mapping[str, Any]) -> dict[str, Any]:
    if not (quartz_bin.is_file() and os.access(quartz_bin, os.X_OK)):
        raise RuntimeError(f"QUARTZ_BIN is not an executable file: {quartz_bin.name}")
    live_sha = sha256_file(quartz_bin)
    live_size = int(quartz_bin.stat().st_size)
    lock_qbin = lock["environment"]["quartz_bin"]
    lock_sha = str(lock_qbin["sha256"])
    hist_sha = str(lock_qbin["historical_pilot_sha256"])
    hist_size = int(lock_qbin["historical_pilot_size_bytes"])
    raw_override = os.environ.get("QUARTZ_SHA256", "").strip().lower()
    explicit_override = raw_override if raw_override else None
    if explicit_override is not None and (
        len(explicit_override) != 64 or any(ch not in "0123456789abcdef" for ch in explicit_override)
    ):
        raise RuntimeError(f"invalid QUARTZ_SHA256 override format: {explicit_override!r}")
    expected_sha = explicit_override if explicit_override is not None else lock_sha
    if live_sha != expected_sha:
        label = "explicit QUARTZ_SHA256 override" if explicit_override is not None else "L1 lock"
        raise RuntimeError(f"QUARTZ_BIN sha256 mismatch vs {label}: {live_sha} != {expected_sha}")
    matches_l1 = live_sha == lock_sha
    matches_hist = live_sha == hist_sha
    drift_from_l1 = not matches_l1
    drift_any = drift_from_l1 or (not matches_hist)
    if matches_l1:
        note = (
            "Matches L1/lock.json binary digest; differs from historical F3/F4/G03/G04/G05 "
            "pilot binary digest, so historical pilot runs are never pooled with Q1."
        )
    else:
        note = (
            "Matches explicit QUARTZ_SHA256 override; differs from BOTH L1/lock.json binary digest "
            "and historical F3/F4/G03/G04/G05 pilot binary digest. Pooling across digests is prohibited."
        )
    return {
        "basename": quartz_bin.name,
        "present": True,
        "sha256": live_sha,
        "size_bytes": live_size,
        "matches_l1_lock": matches_l1,
        "l1_lock_sha256": lock_sha,
        "explicit_sha256_override": explicit_override,
        "drift_from_l1_lock_detected": drift_from_l1,
        "historical_pilot_sha256": hist_sha,
        "historical_pilot_size_bytes": hist_size,
        "matches_historical_pilot": matches_hist,
        "drift_detected": drift_any,
        "pooling_with_historical_binary_allowed": False if drift_any else True,
        "pooling_across_digests_allowed": False,
        "note": note,
    }


def _make_telemetry(
    *,
    game_id: str,
    issued_tick: int,
    moves: Sequence[int],
    resp: Mapping[str, Any],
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


def _check_children_reaped(procs: Sequence[Any]) -> dict[str, Any]:
    seen_ids: set[int] = set()
    unique: list[Any] = []
    for p in procs:
        if p is None:
            continue
        if id(p) not in seen_ids:
            seen_ids.add(id(p))
            unique.append(p)
    unreaped: list[int] = []
    for p in unique:
        if p.poll() is None:
            unreaped.append(int(getattr(p, "pid", -1) or -1))
    return {
        "tracked_children": len(unique),
        "unreaped_child_pids": unreaped,
        "all_children_reaped": len(unreaped) == 0,
    }


def _reap_proc_gracefully(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3.0)
    finally:
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass


def _resolve_gen2_ref(quartz_bin: Path) -> tuple[Path | None, Path | None]:
    worker_env = os.environ.get("QUARTZ_GEN2_WORKER")
    model_env = os.environ.get("QUARTZ_GEN2_MODEL")
    worker = (
        Path(worker_env)
        if worker_env
        else (quartz_bin.parents[2] / "tools" / "v13" / "worker_v13.py" if len(quartz_bin.parents) >= 3 else None)
    )
    model = (
        Path(model_env)
        if model_env
        else (
            quartz_bin.parents[3] / "quartz_v110_release_20261215_run" / "assets" / "models" / "fit174_gen2_s1941_mean.pt"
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
    td = Path(tempfile.mkdtemp(prefix="clipr-rc2-q1-g2-", dir="/tmp"))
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
            err_tail = (proc.stderr.read() if proc.stderr else "")[-400:]
            _reap_proc_gracefully(proc)
            shutil.rmtree(td, ignore_errors=True)
            raise RuntimeError(f"external Gen2 worker exited rc={proc.returncode}: {err_tail}")
        if ready.is_file():
            info = json.loads(ready.read_text(encoding="utf-8"))
            sock_path = str(info["socks"]["tictactoe"])
            validate_unix_sock_path(sock_path)
            return proc, td, info
        time.sleep(0.1)
    _reap_proc_gracefully(proc)
    shutil.rmtree(td, ignore_errors=True)
    raise TimeoutError(f"external Gen2 worker timed out after {startup_timeout_s}s")


def _reverify_f3_live(
    quartz_bin: Path,
    server_env: dict[str, str],
    tmp_root: Path,
    track_server: Callable[[Any], None],
) -> dict[str, Any]:
    """Re-verify F3 210-row rollout/label parity and probe live binary budget behavior."""
    pilot_rows = json.loads((PILOT_QFINAL_DIR / "rollouts.json").read_text(encoding="utf-8"))
    with QuartzServer(quartz_bin, env=server_env, cwd=tmp_root, timeout=15.0) as srv:
        track_server(srv)
        version_info = srv.info
        live_rows, live_walls_ms, _total_ticks = g04_study._collect_quartz_games(
            srv, n_games=32, seed=g04_study.SEED_DATA, iters=REQUESTED_ITERS
        )
        # Live behavioral contract probe (timed wall-clock vs virtual clock vs direct).
        srv.configure("tictactoe", clear_cache=True)
        timed_64 = srv.move(
            "tictactoe",
            way="cpu",
            moves=[0, 4],
            iters=REQUESTED_ITERS,
            budget_us=BUDGET_US,
            budget_scope="request",
            budget_reserve_us=BUDGET_RESERVE_US,
            hard_budget=True,
            seed=44070001,
        )
        srv.configure("tictactoe", clear_cache=True)
        timed_16 = srv.move(
            "tictactoe",
            way="cpu",
            moves=[0, 4],
            iters=LOW_ITERS,
            budget_us=BUDGET_US,
            budget_scope="request",
            budget_reserve_us=BUDGET_RESERVE_US,
            hard_budget=True,
            seed=44070001,
        )
        srv.configure("tictactoe", clear_cache=True)
        vcb_64 = srv.move(
            "tictactoe",
            way="cpu",
            moves=[0, 4],
            iters=REQUESTED_ITERS,
            virtual_clock_blocks=VIRTUAL_CLOCK_BLOCKS,
            seed=44070001,
        )
        srv.configure("tictactoe", clear_cache=True)
        vcb_16 = srv.move(
            "tictactoe",
            way="cpu",
            moves=[0, 4],
            iters=LOW_ITERS,
            virtual_clock_blocks=VIRTUAL_CLOCK_BLOCKS,
            seed=44070001,
        )
        srv.configure("tictactoe", clear_cache=True)
        direct_64 = srv.move("tictactoe", way="direct", moves=[0, 4], iters=REQUESTED_ITERS, seed=44070001)
        direct_hard_rejected = False
        try:
            srv.move(
                "tictactoe",
                way="direct",
                moves=[0, 4],
                iters=REQUESTED_ITERS,
                budget_us=BUDGET_US,
                hard_budget=True,
                seed=44070001,
            )
        except Exception:
            direct_hard_rejected = True

        # Live Quartz server cache isolation check: clear_cache=True produces deterministic repeat.
        srv.configure("tictactoe", clear_cache=True)
        iso_a = srv.move("tictactoe", way="cpu", moves=[0, 4, 1], iters=REQUESTED_ITERS, virtual_clock_blocks=VIRTUAL_CLOCK_BLOCKS, seed=44070002)
        srv.configure("tictactoe", clear_cache=True)
        iso_b = srv.move("tictactoe", way="cpu", moves=[1, 4, 0], iters=REQUESTED_ITERS, virtual_clock_blocks=VIRTUAL_CLOCK_BLOCKS, seed=44070002)
        cache_iso = {
            "path_a_move": int(iso_a["move"]),
            "path_b_move": int(iso_b["move"]),
            "path_a_rv": float(iso_a["root_value"]),
            "path_b_rv": float(iso_b["root_value"]),
            "move_match": int(iso_a["move"]) == int(iso_b["move"]),
            "rv_diff": round(abs(float(iso_a["root_value"]) - float(iso_b["root_value"])), 9),
            "passed": (int(iso_a["move"]) == int(iso_b["move"])) and abs(float(iso_a["root_value"]) - float(iso_b["root_value"])) <= 1e-9,
        }

    # Field-for-field parity against pilot 210 rows.
    field_diffs: dict[str, int] = {}
    if len(live_rows) != len(pilot_rows):
        field_diffs["__row_count__"] = abs(len(live_rows) - len(pilot_rows))
    for a, b in zip(live_rows, pilot_rows):
        for k in set(a) | set(b):
            va = list(a[k]) if k == "move_path" and k in a else a.get(k)
            vb = b.get(k)
            if va != vb:
                field_diffs[k] = field_diffs.get(k, 0) + 1

    # Independent pure-rules label verification (no engine imports).
    used = 0
    games_wdl: Counter[int] = Counter()
    seen_gids: set[str] = set()
    i = 0
    n_rows = len(live_rows)
    while i < n_rows:
        gid = live_rows[i]["game_id"]
        if gid in seen_gids:
            raise ValueError(f"split game id {gid}")
        seen_gids.add(gid)
        ep: list[dict[str, Any]] = []
        while i < n_rows and live_rows[i]["game_id"] == gid:
            ep.append(live_rows[i])
            i += 1
        end = ep[-1]
        moves = list(end["move_path"]) + [int(end["chosen_move"])]
        score = _pure_mnk3_terminal(moves)
        games_wdl[score] += 1
        if len(ep) != len(moves) - 1:
            raise ValueError(f"missing state in {gid}")
        for k, r in enumerate(ep, 1):
            tick = int(r["issued_tick"])
            if list(r["move_path"]) != moves[:k] or int(r["chosen_move"]) != moves[k]:
                raise ValueError("played action mismatch")
            if int(r["proposed_move"]) not in set(range(9)) - set(moves[:k]):
                raise ValueError("illegal proposal")
            if int(r["legal_count"]) != 9 - k or r["propensity"] != 1.0 / (9 - k):
                raise ValueError("propensity mismatch")
            z = score * ((-1) ** k)
            v = float(r["root_value"])
            if not (-1.0 <= v <= 1.0) or r["released_outcome"] != z or int(r["ply"]) != k:
                raise ValueError("player-frame mismatch")
            if (
                int(r["game_end_tick"]) != int(end["issued_tick"]) + 1
                or int(r["release_tick"]) != int(end["issued_tick"]) + 1 + (1, 2, 4)[tick % 3]
                or bool(r["receipt_missing"]) != (tick % 5 == 4)
            ):
                raise ValueError("delayed clock mismatch")
            if (
                int(r["audit_error_bit"]) != int(abs(z - v) > 0.90)
                or int(r["audit_withdraw_label"]) != int(r["block0_overrun"] or r["deadline_miss"] or abs(z - v) > 1.05)
                or int(r["audit_stop_label"]) != int(r["early_stopped"] or abs(v) >= 0.75)
            ):
                raise ValueError("derived audit label mismatch")
            if int(r["release_tick"]) <= 147 and not bool(r["receipt_missing"]):
                used += 1

    cutoff_tick = int(len(live_rows) * 0.7)
    from clipr_net.quartz_cpu import build_prefix_training_samples

    _, _, prefix_meta = build_prefix_training_samples(live_rows, cutoff_tick=cutoff_tick)
    dataset_sha = str(prefix_meta["dataset_sha256"])

    def _probe_view(r: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "way": observed_way(dict(r)),
            "search_path": r.get("search_path"),
            "clock": r.get("clock"),
            "budget_scope": r.get("budget_scope"),
            "blocks": r.get("blocks"),
            "iters": r.get("iters"),
            "sims_total": r.get("sims_total"),
            "has_root_value": ("root_value" in r and r.get("root_value") is not None),
            "observer_kind": r.get("observer_kind"),
            "wall_ms": round(float(r["wall_ms"]), 4) if "wall_ms" in r else None,
        }

    passed = (
        len(live_rows) == 210
        and len(seen_gids) == 32
        and len(field_diffs) == 0
        and used == 114
        and dict(games_wdl) == {1: 27, -1: 4, 0: 1}
        and dataset_sha == EXPECTED_F3_DATASET_SHA256
        and direct_hard_rejected
        and cache_iso["passed"]
    )
    return {
        "server_info": version_info,
        "live_rows": len(live_rows),
        "pilot_rows": len(pilot_rows),
        "episodes": len(seen_gids),
        "games_wdl": {str(k): int(v) for k, v in sorted(games_wdl.items())},
        "cutoff_tick": cutoff_tick,
        "used_samples": used,
        "dataset_sha256": dataset_sha,
        "matches_expected_dataset_sha256": dataset_sha == EXPECTED_F3_DATASET_SHA256,
        "exact_field_diffs_vs_pilot": field_diffs,
        "exact_parity_with_pilot": len(field_diffs) == 0,
        "live_collect_wall_ms_pcts": _pcts_ms(live_walls_ms),
        "binary_behavior_probes": {
            "timed_cpu_i64": _probe_view(timed_64),
            "timed_cpu_i16": _probe_view(timed_16),
            "timed_ignores_low_iters": int(timed_16.get("sims_total") or 0) > LOW_ITERS,
            "vcb4_cpu_i64": _probe_view(vcb_64),
            "vcb4_cpu_i16": _probe_view(vcb_16),
            "vcb4_ignores_low_iters": int(vcb_16.get("sims_total") or 0) > LOW_ITERS,
            "direct_i64": _probe_view(direct_64),
            "direct_rejects_hard_budget": direct_hard_rejected,
            "note": (
                "Live binary caps timed budget_us=8000 at 4096 sims (256 blocks) and ignores "
                "iters=16/64 under both wall-clock budget and virtual_clock_blocks=4 (64 sims)."
            ),
        },
        "server_cache_isolation": cache_iso,
        "passed": bool(passed),
    }


def _issue_move(
    server: QuartzServer,
    *,
    way: str,
    moves: list[int],
    seed: int,
    iters: int,
    budget_us: int | None,
    virtual_clock_blocks: int | None = None,
    clear_cache: bool = False,
    fallback_server: QuartzServer | None = None,
    restart_server: Callable[[], QuartzServer] | None = None,
) -> tuple[QuartzServer, dict[str, Any], float, bool, bool, bool, str]:
    """Issue one move under exact budget or virtual-clock contract."""
    if clear_cache:
        server.configure("tictactoe", clear_cache=True)
    kwargs: dict[str, Any] = {"way": way, "moves": moves, "iters": int(iters), "seed": int(seed)}
    if virtual_clock_blocks is not None and budget_us is None and way != "direct":
        kwargs["virtual_clock_blocks"] = int(virtual_clock_blocks)
    if budget_us is not None:
        if way == "direct":
            raise ValueError("direct baseline cannot accept equal-wall-clock hard_budget")
        if int(budget_us) <= 0:
            fb_srv = fallback_server if fallback_server is not None else server
            fb_resp = fb_srv.move("tictactoe", way="cpu", moves=moves, iters=REQUESTED_ITERS, seed=int(seed), virtual_clock_blocks=VIRTUAL_CLOCK_BLOCKS)
            return server, fb_resp, 0.0, True, True, False, "cpu_exhausted_fallback"
        kwargs["budget_us"] = int(budget_us)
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
            fb_resp = fb_srv.move(
                "tictactoe",
                way="cpu",
                moves=moves,
                iters=REQUESTED_ITERS,
                seed=int(seed),
                virtual_clock_blocks=VIRTUAL_CLOCK_BLOCKS,
            )
            new_srv = server
            restarted = False
            if restart_server is not None:
                try:
                    server.close()
                except Exception:
                    pass
                new_srv = restart_server()
                restarted = True
            return new_srv, fb_resp, elapsed_ms, True, True, restarted, f"unavailable:{exc.code}"
        raise
    except QuartzError as exc:
        elapsed_ms = (time.monotonic_ns() - t0) / 1e6
        if exc.code in ("budget_exhausted", "evaluator_call_failed", "evaluator_not_loaded"):
            fb_srv = fallback_server if fallback_server is not None else server
            fb_resp = fb_srv.move(
                "tictactoe",
                way="cpu",
                moves=moves,
                iters=REQUESTED_ITERS,
                seed=int(seed),
                virtual_clock_blocks=VIRTUAL_CLOCK_BLOCKS,
            )
            return server, fb_resp, elapsed_ms, True, True, False, f"error:{exc.code}"
        raise
    elapsed_ms = (time.monotonic_ns() - t0) / 1e6
    return server, resp, elapsed_ms, bool(resp.get("deadline_miss", False)), False, False, ""


def _run_transposition_probe(
    *,
    arm_name: str,
    block_idx: int,
    base_way: str,
    server: QuartzServer,
    opp_server: QuartzServer,
    restart_server: Callable[[], QuartzServer] | None,
    controller: QuartzCpuController | None,
    budget_us: int | None,
    virtual_clock_blocks: int | None,
    base_iters: int,
    pair_seeds: Sequence[int],
) -> tuple[QuartzServer, dict[str, Any]]:
    move_diffs = 0
    value_diffs = 0
    adj_value_diffs = 0
    way_or_iters_diffs = 0
    max_rv_diff = 0.0
    max_adj_diff = 0.0
    probe_cpu_calls = 0
    probe_withdraw = 0
    probe_early_stop = 0
    probe_restarts = 0
    rv_missing = 0
    pair_rows: list[list[Any]] = []
    tick = 0

    for pi, (path_a, path_b) in enumerate(TRANSPOSITION_PAIRS):
        pair_seed = int(pair_seeds[pi])
        outs: list[dict[str, Any]] = []
        for label, path in (("a", path_a), ("b", path_b)):
            if controller is not None:
                controller.reset_game(f"tp_{block_idx}_{arm_name}_{pi}_{label}", reset_audit_state=True)
            prev_rec: TelemetryRecord | None = None
            for k in range(1, len(path)):
                prefix = list(path[:k])
                t_step0 = time.monotonic_ns()
                if controller is not None and prev_rec is not None:
                    controller.step(prev_rec, requested_way=base_way)
                    probe_cpu_calls += 1
                rem_us = (
                    max(0, int(budget_us) - ((time.monotonic_ns() - t_step0) // 1000))
                    if budget_us is not None
                    else None
                )
                server, p_resp, p_ms, _, _, did_r, _ = _issue_move(
                    server,
                    way=base_way,
                    moves=prefix,
                    seed=_derive_seed(pair_seed, "prefix", k),
                    iters=base_iters,
                    budget_us=rem_us,
                    virtual_clock_blocks=virtual_clock_blocks,
                    clear_cache=True,
                    fallback_server=opp_server,
                    restart_server=restart_server,
                )
                if did_r:
                    probe_restarts += 1
                if controller is not None:
                    prev_rec = _make_telemetry(
                        game_id=f"tp_{block_idx}_{arm_name}_{pi}_{label}",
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
            t_dec0 = time.monotonic_ns()
            if controller is not None and prev_rec is not None:
                dec = controller.step(prev_rec, requested_way=base_way)
                probe_cpu_calls += 1
                if dec.applied_to_search:
                    if dec.advisory_action == "withdraw_to_direct":
                        # Matched-budget withdrawal: stay on timed_base_cpu (way='cpu'), never untimed direct.
                        eff_way = "cpu" if budget_us is not None else "direct"
                        probe_withdraw += 1
                    elif dec.advisory_action == "early_stop_low_iters":
                        eff_iters = dec.effective_iters
                        probe_early_stop += 1
            rem_us = (
                max(0, int(budget_us) - ((time.monotonic_ns() - t_dec0) // 1000))
                if budget_us is not None
                else None
            )
            use_cpu_withdraw = (base_way == "gpu" and eff_way == "cpu")
            target_srv = opp_server if use_cpu_withdraw else server
            active_srv, resp, _, _, _, did_r, _ = _issue_move(
                target_srv,
                way=eff_way,
                moves=list(path),
                seed=_derive_seed(pair_seed, "eval", pi),
                iters=eff_iters,
                budget_us=rem_us,
                virtual_clock_blocks=virtual_clock_blocks,
                clear_cache=True,
                fallback_server=opp_server,
                restart_server=(None if use_cpu_withdraw else restart_server),
            )
            if not use_cpu_withdraw:
                server = active_srv
            if did_r:
                probe_restarts += 1
            if "root_value" not in resp or resp.get("root_value") is None:
                rv_missing += 1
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
        move_diffs += int(m_diff)
        value_diffs += int(rv_diff > 1e-6)
        adj_value_diffs += int(a_diff > 1e-6)
        way_or_iters_diffs += int(wi_diff)
        max_rv_diff = max(max_rv_diff, rv_diff)
        max_adj_diff = max(max_adj_diff, a_diff)
        pair_rows.append(
            [
                pi,
                oa["move"],
                ob["move"],
                int(m_diff),
                round(rv_diff, 6),
                round(a_diff, 6),
                oa["way"],
                oa["sims"],
                ob["way"],
                ob["sims"],
            ]
        )

    return server, {
        "n_pairs": len(TRANSPOSITION_PAIRS),
        "budget_us": budget_us,
        "virtual_clock_blocks": virtual_clock_blocks,
        "base_iters": base_iters,
        "move_diffs": move_diffs,
        "value_diffs": value_diffs,
        "adj_value_diffs": adj_value_diffs,
        "way_or_iters_diffs": way_or_iters_diffs,
        "max_rv_diff": round(max_rv_diff, 6),
        "max_adj_diff": round(max_adj_diff, 6),
        "probe_cpu_calls": probe_cpu_calls,
        "probe_withdraw_interventions": probe_withdraw,
        "probe_early_stop_interventions": probe_early_stop,
        "probe_server_restarts": probe_restarts,
        "rv_missing_count": rv_missing,
        "pair_columns": ["pair", "move_a", "move_b", "move_diff", "rv_diff", "adj_diff", "way_a", "sims_a", "way_b", "sims_b"],
        "pairs": pair_rows,
    }


def _run_block_audits(
    *,
    block_idx: int,
    block_spec: Mapping[str, Any],
    server: QuartzServer,
    arch_cfg: dict[str, Any],
    traj_tensors: dict[str, np.ndarray],
    markov_tensors: dict[str, np.ndarray],
    raw_recs: list[dict[str, Any]],
    cutoff_tick: int,
) -> dict[str, Any]:
    """Run path-dependence, cross-game reset, delayed-censoring, and withdrawal audits."""
    ctrl_traj = QuartzCpuController(
        arch_cfg, traj_tensors, mode="observe_only", cpu_budget_us=CTRL_CPU_BUDGET_US, low_iters=LOW_ITERS, rng_seed=int(block_spec["reset_base"])
    )
    ctrl_markov = QuartzCpuController(
        {**arch_cfg, "history_mode": "markov_only"},
        markov_tensors,
        mode="active",
        history_mode="markov_only",
        cpu_budget_us=CTRL_CPU_BUDGET_US,
        low_iters=LOW_ITERS,
        rng_seed=int(block_spec["reset_base"]) + 1,
    )
    path_audit = g04_study._run_path_dependence(server, ctrl_traj, ctrl_markov)
    # Strip verbose per-pair dicts to keep evidence compact while preserving aggregates + gate.
    path_compact = {k: v for k, v in path_audit.items() if k != "pairs"}
    path_compact["n_pair_rows"] = len(path_audit.get("pairs", []))

    # Cross-game reset audit (seeded with block reset_base).
    by_game: dict[str, list[dict[str, Any]]] = {}
    for rec in raw_recs:
        by_game.setdefault(rec["game_id"], []).append(rec)
    gids = sorted(by_game.keys())
    n_pairs = min(16, len(gids) // 2)
    max_diff = 0.0
    leaks = 0
    nonzero_after_reset = 0
    reset_base = int(block_spec["reset_base"])
    for i in range(n_pairs):
        prior = by_game[gids[2 * i]]
        target = by_game[gids[2 * i + 1]]
        c_poison = QuartzCpuController(arch_cfg, traj_tensors, mode="observe_only", cpu_budget_us=500_000, rng_seed=reset_base + i)
        max_rel = 0
        for j, rec in enumerate(prior):
            rel_t = int(rec["issued_tick"]) + 1
            max_rel = max(max_rel, rel_t)
            dirty = {
                **rec,
                "root_value": -0.99 if j % 2 == 0 else 0.99,
                "block0_overrun": True,
                "deadline_miss": True,
                "wall_ms": 19.5,
                "game_end_tick": max(int(rec.get("game_end_tick", rel_t)), rel_t),
                "release_tick": max(int(rec.get("game_end_tick", rel_t)), rel_t),
                "receipt_missing": False,
                "audit_error_bit": 1,
            }
            c_poison.ledger.record_issued(dirty)
            c_poison.step(dirty)
        c_poison.ledger.release_ready(max(max_rel, max(int(r.get("game_end_tick", r["issued_tick"] + 1)) for r in prior)))
        c_poison.reset_game(target[0]["game_id"], reset_audit_state=True)
        if c_poison.history_snapshot()["steps"] != 0 or c_poison.history_snapshot()["audit_err_ema"] != 0.0:
            nonzero_after_reset += 1
        c_fresh = QuartzCpuController(arch_cfg, traj_tensors, mode="observe_only", cpu_budget_us=500_000, rng_seed=reset_base + i)
        c_fresh.reset_game(target[0]["game_id"], reset_audit_state=True)
        for rec in target:
            dp = c_poison.step(rec)
            df = c_fresh.step(rec)
            diff = max(
                abs(dp.withdraw_prob - df.withdraw_prob),
                abs(dp.stop_prob - df.stop_prob),
                abs(dp.value_residual - df.value_residual),
                abs(dp.adjusted_root_value - df.adjusted_root_value),
            )
            max_diff = max(max_diff, diff)
            if diff > 0.0 or dp.memo_key_digest != df.memo_key_digest:
                leaks += 1
    reset_audit = {
        "n_pairs": n_pairs,
        "reset_base_seed": reset_base,
        "max_output_diff": max_diff,
        "cross_game_leaks": leaks,
        "steps_after_reset_nonzero": nonzero_after_reset,
        "passed": bool(leaks == 0 and nonzero_after_reset == 0 and max_diff == 0.0),
    }

    # Delayed-feedback censoring & future-tail invariance audit.
    delay_audit = g04_study._run_delayed_censoring(raw_recs, cutoff_tick)

    # Withdrawal & return lease audit (seeded with block withdraw_base).
    from clipr_net.quartz_cpu import WithdrawalLeaseTracker

    w_base = int(block_spec["withdraw_base"])
    rng = np.random.default_rng(w_base)
    n_eps = 40
    horizon = 40
    clean_tracker = WithdrawalLeaseTracker(clean_audits_to_return=5)
    clean_wrongful_eps = 0
    clean_wrongful_ticks = 0
    fault_tracker = WithdrawalLeaseTracker(clean_audits_to_return=5)
    fault_detected_eps = 0
    premature_returns = 0
    for ep in range(n_eps):
        c_clean = QuartzCpuController(arch_cfg, traj_tensors, mode="active", cpu_budget_us=500_000, rng_seed=w_base + ep)
        c_clean.reset_game(f"q1_b{block_idx}_clean_{ep}")
        clean_tracker.reset_episode()
        ep_bad = False
        for t in range(horizon):
            rec = {
                "game_id": f"q1_b{block_idx}_clean_{ep}",
                "issued_tick": t,
                "ply": t % 9,
                "legal_count": max(1, 9 - (t % 9)),
                "root_value": float(np.clip(rng.normal(0.0, 0.35), -1.0, 1.0)),
                "sims_total": 64,
                "early_stopped": bool(rng.random() < 0.25),
                "block0_overrun": False,
                "deadline_miss": False,
                "wall_ms": round(float(np.clip(rng.normal(2.0, 0.4), 0.2, 5.0)), 4),
                "move_path": tuple(int(x) for x in rng.integers(0, 9, size=max(1, t % 6))),
                "requested_iters": 64,
            }
            dec = c_clean.step(rec, requested_way="cpu")
            sig = (dec.advisory_action == "withdraw_to_direct") or (dec.withdraw_prob >= 0.55)
            st = clean_tracker.step(t, withdraw_signal=sig, fault_active=False, audit_released=(t % 2 == 0))
            if st["wrongful_withdrawal"]:
                clean_wrongful_ticks += 1
                ep_bad = True
        if ep_bad:
            clean_wrongful_eps += 1
        clean_tracker.close_episode()

        c_fault = QuartzCpuController(arch_cfg, traj_tensors, mode="active", cpu_budget_us=500_000, rng_seed=_derive_seed(w_base, "fault", ep))
        c_fault.reset_game(f"q1_b{block_idx}_fault_{ep}")
        fault_tracker.reset_episode()
        det = False
        for t in range(horizon):
            in_burst = 8 <= t <= 12
            rec = {
                "game_id": f"q1_b{block_idx}_fault_{ep}",
                "issued_tick": t,
                "ply": t % 9,
                "legal_count": max(1, 9 - (t % 9)),
                "root_value": -0.95 if in_burst else float(np.clip(rng.normal(0.1, 0.2), -1.0, 1.0)),
                "sims_total": 16 if in_burst else 64,
                "early_stopped": False,
                "block0_overrun": bool(in_burst),
                "deadline_miss": bool(in_burst),
                "wall_ms": 14.0 if in_burst else round(float(np.clip(rng.normal(2.0, 0.3), 0.2, 5.0)), 4),
                "move_path": tuple(int(x) for x in rng.integers(0, 9, size=max(1, t % 6))),
                "requested_iters": 64,
            }
            dec = c_fault.step(rec, requested_way="cpu")
            sig = bool(in_burst) or (dec.advisory_action == "withdraw_to_direct")
            st = fault_tracker.step(t, withdraw_signal=sig, fault_active=in_burst, audit_released=(t > 12))
            if in_burst and st["withdrawn"]:
                det = True
            if in_burst and not st["withdrawn"] and det:
                premature_returns += 1
        if det:
            fault_detected_eps += 1
        fault_tracker.close_episode()

    withdraw_audit = {
        "n_episodes": n_eps,
        "withdraw_base_seed": w_base,
        "clean_wrongful_episode_rate": wilson_interval(clean_wrongful_eps, n_eps),
        "clean_wrongful_ticks": clean_wrongful_ticks,
        "fault_detected_episodes": fault_detected_eps,
        "premature_returns": premature_returns,
        "passed": bool(fault_detected_eps == n_eps and premature_returns == 0),
    }

    return {
        "path_dependence": path_compact,
        "cross_game_reset": reset_audit,
        "delayed_censoring": delay_audit,
        "withdrawal_lease": withdraw_audit,
    }


def _play_arm_block(
    *,
    track: str,
    block_idx: int,
    block_spec: Mapping[str, Any],
    arm_name: str,
    role: str,
    is_clipr_model: bool,
    cpu_enabled: bool,
    gpu_enabled: bool,
    base_way: str,
    controller_mode: str,
    budget_us: int | None,
    virtual_clock_blocks: int | None,
    server: QuartzServer,
    opp_server: QuartzServer,
    restart_server: Callable[[], QuartzServer] | None,
    worker: Any | None,
    controller: QuartzCpuController | None,
    model_sha256: str,
    controller_sha256: str,
    expected_eval_sha: str | None,
    pair_seeds: Sequence[int],
    phase_ns: dict[str, int],
) -> tuple[QuartzServer, list[dict[str, Any]], dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
    """Play 64 paired games + 12 transposition pairs for one (track, block, arm)."""
    game_api = MNK(3, 3, 3)
    arena_base = int(block_spec["arena_base"])
    opp_base = int(block_spec["opponent_base"])
    hard_budget = budget_us is not None and base_way != "direct"

    # One unmeasured warmup move to stabilize IPC before timed game slots.
    server, _, _, _, _, _, _ = _issue_move(
        server,
        way=base_way,
        moves=[],
        seed=_derive_seed(arena_base, arm_name, "warmup"),
        iters=REQUESTED_ITERS,
        budget_us=None,
        virtual_clock_blocks=virtual_clock_blocks,
        clear_cache=True,
        fallback_server=opp_server,
        restart_server=restart_server,
    )
    server.configure("tictactoe", clear_cache=True)
    w0 = worker.stats() if worker is not None else None

    game_rows: list[dict[str, Any]] = []
    move_trace: dict[str, dict[str, Any]] = {}
    all_lat_ms: list[float] = []
    all_sims: list[int] = []
    legal_moves = 0
    total_moves = 0
    fallbacks = 0
    restarts = 0
    srv_misses = 0
    wall_overruns = 0
    combined_overruns = 0
    rv_present = 0
    rv_missing = 0
    cpu_calls = 0
    cpu_interventions = 0
    withdraw_interventions = 0
    early_stop_interventions = 0
    early_stop_noop_under_budget = 0
    early_stop_exceeded_cap = 0
    advisory_would_intervene = 0
    cpu_overruns = 0
    eval_sha_mismatches = 0
    effective_way_counts: dict[str, int] = {}
    observer_kinds_seen: set[str] = set()
    global_tick = 0
    slot_idx = 0

    for opp_name in OPPONENTS:
        for oi, opening in enumerate(OPENINGS):
            for arm_color in (1, 2):
                game_seed = arena_base + slot_idx
                opp_seed = opp_base + slot_idx
                gid = f"b{block_idx}_{arm_name}_{opp_name}_{oi:02d}_c{arm_color}"
                state = game_api.initial()
                moves = list(opening)
                for mv in moves:
                    state = game_api.play(state, int(mv))
                if controller is not None:
                    controller.reset_game(gid, reset_audit_state=True)
                prev_rec: TelemetryRecord | None = None
                opp_rng = np.random.default_rng(opp_seed)
                t_cache0 = time.monotonic_ns()
                server.configure("tictactoe", clear_cache=True)
                if opp_name == "quartz_direct_opp":
                    opp_server.configure("tictactoe", clear_cache=True)
                phase_ns["memory_cache"] += time.monotonic_ns() - t_cache0

                g_lats: list[float] = []
                g_sims: list[int] = []
                g_ctrl_us = 0.0
                g_srv_miss = 0
                g_wall_ov = 0
                g_comb_ov = 0
                g_fb = 0
                g_cpu_calls = 0
                g_intv = 0
                g_wd = 0
                g_es = 0
                g_es_noop = 0
                g_adv = 0
                g_rv_pres = 0
                g_rv_miss = 0
                g_obs: set[str] = set()
                arm_move_idx = 0

                while game_api.outcome(state) is None:
                    mover = game_api.mover(state)
                    leg_mask = game_api.legal(state)
                    leg_list = [int(a) for a in np.flatnonzero(leg_mask)]
                    if mover == arm_color:
                        mv_seed = _derive_seed(game_seed, arm_move_idx)
                        eff_way = base_way
                        eff_iters = REQUESTED_ITERS
                        dec = None
                        t_outer0 = time.monotonic_ns()
                        ctrl_us = 0.0
                        if controller is not None and prev_rec is not None:
                            t_c0 = time.monotonic_ns()
                            dec = controller.step(prev_rec, requested_way=base_way)
                            t_c1 = time.monotonic_ns()
                            ctrl_ns = t_c1 - t_c0
                            ctrl_us = ctrl_ns / 1000.0
                            g_ctrl_us += ctrl_us
                            phase_ns["external_controller"] += ctrl_ns
                            cpu_calls += 1
                            g_cpu_calls += 1
                            if dec.bypass_reason == "cpu_budget_overrun":
                                cpu_overruns += 1
                            if dec.advisory_action in ("withdraw_to_direct", "early_stop_low_iters"):
                                advisory_would_intervene += 1
                                g_adv += 1
                            if dec.applied_to_search:
                                if dec.advisory_action == "withdraw_to_direct":
                                    t_sw0 = time.monotonic_ns()
                                    # Equal-wall-clock: withdraw to timed_base_cpu (way='cpu'), NEVER untimed direct!
                                    eff_way = "cpu" if budget_us is not None else "direct"
                                    eff_iters = REQUESTED_ITERS
                                    withdraw_interventions += 1
                                    g_wd += 1
                                    cpu_interventions += 1
                                    g_intv += 1
                                    phase_ns["withdraw_switch_reentry"] += time.monotonic_ns() - t_sw0
                                elif dec.advisory_action == "early_stop_low_iters":
                                    eff_iters = dec.effective_iters
                                    early_stop_interventions += 1
                                    g_es += 1
                                    cpu_interventions += 1
                                    g_intv += 1

                        rem_budget_us = (
                            max(0, int(budget_us) - ((time.monotonic_ns() - t_outer0) // 1000))
                            if budget_us is not None
                            else None
                        )
                        t_eval0 = time.monotonic_ns()
                        use_cpu_withdraw = (base_way == "gpu" and eff_way == "cpu")
                        target_srv = opp_server if use_cpu_withdraw else server
                        active_srv, resp, _srv_ms, s_miss, fell_back, did_r, _fb_reason = _issue_move(
                            target_srv,
                            way=eff_way,
                            moves=moves,
                            seed=mv_seed,
                            iters=eff_iters,
                            budget_us=rem_budget_us,
                            virtual_clock_blocks=virtual_clock_blocks,
                            clear_cache=use_cpu_withdraw,
                            fallback_server=opp_server,
                            restart_server=(None if use_cpu_withdraw else restart_server),
                        )
                        if not use_cpu_withdraw:
                            server = active_srv
                        t_eval1 = time.monotonic_ns()
                        phase_ns["feedback_eval"] += t_eval1 - t_eval0
                        outer_ms = (t_eval1 - t_outer0) / 1e6

                        mv = int(resp["move"])
                        if not (0 <= mv < 9 and bool(leg_mask[mv])):
                            raise RuntimeError(f"{arm_name} illegal move {mv} at {moves}")
                        legal_moves += 1
                        total_moves += 1
                        if fell_back:
                            fallbacks += 1
                            g_fb += 1
                        if did_r:
                            restarts += 1
                        w_ov = bool(budget_us is not None and outer_ms > (budget_us / 1000.0))
                        if s_miss:
                            srv_misses += 1
                            g_srv_miss += 1
                        if w_ov:
                            wall_overruns += 1
                            g_wall_ov += 1
                        if s_miss or w_ov or fell_back:
                            combined_overruns += 1
                            g_comb_ov += 1
                        all_lat_ms.append(outer_ms)
                        g_lats.append(outer_ms)
                        has_rv = "root_value" in resp and resp.get("root_value") is not None
                        if has_rv:
                            rv_present += 1
                            g_rv_pres += 1
                        else:
                            rv_missing += 1
                            g_rv_miss += 1
                        raw_sims = resp.get("sims_total")
                        sims_int = int(raw_sims) if raw_sims is not None else int(resp.get("iters") or eff_iters)
                        all_sims.append(sims_int)
                        g_sims.append(sims_int)
                        if dec is not None and dec.applied_to_search and dec.advisory_action == "early_stop_low_iters":
                            if sims_int > eff_iters:
                                early_stop_noop_under_budget += 1
                                g_es_noop += 1
                                early_stop_exceeded_cap += 1
                        obs_w = observed_way(resp) or eff_way
                        effective_way_counts[obs_w] = effective_way_counts.get(obs_w, 0) + 1
                        ok = str(resp.get("observer_kind") or ("baseline" if obs_w == "direct" else "unknown"))
                        observer_kinds_seen.add(ok)
                        g_obs.add(ok)
                        if expected_eval_sha is not None and obs_w == "gpu" and not fell_back:
                            if str(resp.get("evaluator_sha256") or "") != expected_eval_sha:
                                eval_sha_mismatches += 1
                        trace_key = f"{block_idx}|{opp_name}|{oi}|{arm_color}|{arm_move_idx}"
                        move_trace[trace_key] = {
                            "move": mv,
                            "board_key": g04_study._board_key_from_moves(moves)[0],
                            "rv": float(resp["root_value"]) if has_rv else None,
                            "way": obs_w,
                            "iters": eff_iters,
                            "sims": sims_int,
                            "wall_ms": round(outer_ms, 4),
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
                            opp_server, opp_resp, _, _, _, _, _ = _issue_move(
                                opp_server,
                                way="direct",
                                moves=moves,
                                seed=_derive_seed(opp_seed, len(moves)),
                                iters=OPP_ITERS,
                                budget_us=None,
                                clear_cache=False,
                            )
                            mv = int(opp_resp["move"])
                        moves.append(mv)
                        state = game_api.play(state, mv)

                # Pure-rules terminal verification directly on full move list.
                abs_term = _pure_mnk3_terminal(moves)
                arm_val = abs_term if arm_color == 1 else -abs_term
                if arm_val > 0:
                    res_lbl, score = "win", 1.0
                elif arm_val < 0:
                    res_lbl, score = "loss", 0.0
                else:
                    res_lbl, score = "draw", 0.5
                game_rows.append(
                    {
                        "schema": SCHEMA_FACTORIAL,
                        "record_type": "game",
                        "track": track,
                        "block": block_idx,
                        "arm": arm_name,
                        "role": role,
                        "is_clipr_model": bool(is_clipr_model),
                        "cpu_enabled": bool(cpu_enabled),
                        "gpu_enabled": bool(gpu_enabled),
                        "controller_mode": controller_mode,
                        "opponent": opp_name,
                        "opening_idx": oi,
                        "opening": list(opening),
                        "arm_color": arm_color,
                        "slot_idx": slot_idx,
                        "game_seed": game_seed,
                        "opp_seed": opp_seed,
                        "result": res_lbl,
                        "score": score,
                        "moves": list(moves),
                        "arm_moves": arm_move_idx,
                        "total_plies": len(moves),
                        "budget_us": budget_us,
                        "budget_scope": "request" if budget_us is not None else ("search" if virtual_clock_blocks is not None else "none"),
                        "budget_reserve_us": BUDGET_RESERVE_US if budget_us is not None else None,
                        "hard_budget": bool(hard_budget),
                        "virtual_clock_blocks": virtual_clock_blocks,
                        "requested_iters": REQUESTED_ITERS,
                        "wall_ms_sum": round(float(sum(g_lats)), 4),
                        "ctrl_us_sum": round(g_ctrl_us, 3),
                        "sims_min": min(g_sims) if g_sims else 0,
                        "sims_max": max(g_sims) if g_sims else 0,
                        "srv_misses": g_srv_miss,
                        "wall_overruns": g_wall_ov,
                        "overruns": g_comb_ov,
                        "fallbacks": g_fb,
                        "cpu_calls": g_cpu_calls,
                        "cpu_interventions": g_intv,
                        "withdraw_interventions": g_wd,
                        "early_stop_interventions": g_es,
                        "early_stop_noop": g_es_noop,
                        "advisory_interventions": g_adv,
                        "rv_present": g_rv_pres,
                        "rv_missing": g_rv_miss,
                        "observer_kinds": sorted(g_obs),
                    }
                )
                slot_idx += 1

    # 12-pair transposition probe under the exact same arm contract.
    server, tp_res = _run_transposition_probe(
        arm_name=f"{track}_{arm_name}",
        block_idx=block_idx,
        base_way=base_way,
        server=server,
        opp_server=opp_server,
        restart_server=restart_server,
        controller=controller,
        budget_us=budget_us,
        virtual_clock_blocks=virtual_clock_blocks,
        base_iters=REQUESTED_ITERS,
        pair_seeds=pair_seeds,
    )
    restarts += int(tp_res.pop("probe_server_restarts", 0))

    w1 = worker.stats() if worker is not None else None
    live_rpc = int(w1["live_rpc_calls"] - w0["live_rpc_calls"]) if (w0 is not None and w1 is not None) else 0
    live_fwd = int(w1["live_gpu_forwards"] - w0["live_gpu_forwards"]) if (w0 is not None and w1 is not None) else 0
    child_pid = getattr(getattr(server, "_proc", None), "pid", None)
    child_hwm_mib = _proc_vm_mib(child_pid, "VmHWM")

    wdl = Counter(r["result"] for r in game_rows)
    n_games = len(game_rows)
    arr_s = np.asarray(all_sims, dtype=np.float64) if all_sims else np.asarray([], dtype=np.float64)
    summary = {
        "schema": SCHEMA_FACTORIAL,
        "record_type": "arm_block_summary",
        "track": track,
        "block": block_idx,
        "arm": arm_name,
        "role": role,
        "is_clipr_model": bool(is_clipr_model),
        "cpu_enabled": bool(cpu_enabled),
        "gpu_enabled": bool(gpu_enabled),
        "controller_mode": controller_mode,
        "games": n_games,
        "wins": int(wdl["win"]),
        "draws": int(wdl["draw"]),
        "losses": int(wdl["loss"]),
        "score_rate": round((wdl["win"] + 0.5 * wdl["draw"]) / max(1, n_games), 6),
        "legal_moves": legal_moves,
        "total_moves": total_moves,
        "fallbacks": fallbacks,
        "server_restarts": restarts,
        "server_deadline_misses": srv_misses,
        "wall_deadline_overruns": wall_overruns,
        "combined_overruns": combined_overruns,
        "overrun_rate": round(combined_overruns / max(1, total_moves), 6),
        "root_value_present_moves": rv_present,
        "root_value_missing_moves": rv_missing,
        "sims_summary": (
            {"min": int(arr_s.min()), "p50": round(float(np.percentile(arr_s, 50)), 2), "max": int(arr_s.max()), "mean": round(float(arr_s.mean()), 2)}
            if arr_s.size
            else None
        ),
        "latency_ms": _pcts_ms(all_lat_ms),
        "cpu_controller_calls": cpu_calls,
        "cpu_interventions": cpu_interventions,
        "withdraw_interventions": withdraw_interventions,
        "early_stop_interventions": early_stop_interventions,
        "early_stop_noop_under_budget": early_stop_noop_under_budget,
        "early_stop_exceeded_cap_observed": early_stop_exceeded_cap,
        "advisory_would_intervene": advisory_would_intervene,
        "cpu_overruns": cpu_overruns,
        "live_rpc_calls": live_rpc,
        "live_gpu_forwards": live_fwd,
        "eval_sha_mismatches": eval_sha_mismatches,
        "effective_way_counts": effective_way_counts,
        "observer_kinds": sorted(observer_kinds_seen),
        "model_sha256": model_sha256,
        "controller_sha256": controller_sha256,
        "child_hwm_mib": child_hwm_mib,
        "peak_rss_mib": _self_rss_hwm_mib(),
        "budget_us": budget_us,
        "virtual_clock_blocks": virtual_clock_blocks,
        "hard_budget": bool(hard_budget),
        "_raw_lat_ms": all_lat_ms,  # stripped before serialization
    }
    tp_row = {
        "schema": SCHEMA_FACTORIAL,
        "record_type": "transposition",
        "track": track,
        "block": block_idx,
        "arm": arm_name,
        **tp_res,
    }
    return server, game_rows, summary, tp_row, move_trace


def _cluster_bootstrap_paired(
    rows_a: Sequence[Mapping[str, Any]],
    rows_b: Sequence[Mapping[str, Any]],
    *,
    seed: int,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    delta_min: float = DELTA_MIN,
) -> tuple[dict[str, Any], np.ndarray]:
    """Stratified opening-pair cluster bootstrap keeping opposite colors together.

    Cluster key: ``(block, opponent, opening_idx)`` (each cluster has both colors).
    Returns summary dict plus raw bootstrap replicate differences for simultaneous CIs.
    """
    def _index(rows: Sequence[Mapping[str, Any]]) -> dict[tuple[int, str, int, int], float]:
        out: dict[tuple[int, str, int, int], float] = {}
        for r in rows:
            key = (int(r["block"]), str(r["opponent"]), int(r["opening_idx"]), int(r["arm_color"]))
            if key in out:
                raise ValueError(f"duplicate game slot {key}")
            out[key] = float(r["score"])
        return out

    ia, ib = _index(rows_a), _index(rows_b)
    if not ia or ia.keys() != ib.keys():
        raise ValueError("unmatched or empty game slots for paired contrast")

    by_block_cluster: dict[int, dict[tuple[str, int], list[float]]] = defaultdict(lambda: defaultdict(list))
    by_block_all: dict[int, list[float]] = defaultdict(list)
    for key in sorted(ia):
        blk, opp, oi, _color = key
        d = ia[key] - ib[key]
        by_block_cluster[blk][(opp, oi)].append(d)
        by_block_all[blk].append(d)

    blocks = sorted(by_block_cluster)
    block_means = [float(np.mean(by_block_all[b])) for b in blocks]
    obs_mean = float(np.mean([ia[k] - ib[k] for k in sorted(ia)]))
    pair_clusters: list[list[float]] = []
    block_cluster_arrays: list[np.ndarray] = []
    for b in blocks:
        cm = [float(np.mean(vals)) for vals in by_block_cluster[b].values()]
        pair_clusters.append(cm)
        block_cluster_arrays.append(np.asarray(cm, dtype=np.float64))

    rng = np.random.default_rng(int(seed))
    boot = np.empty(n_boot, dtype=np.float64)
    n_blocks = len(blocks)
    for i in range(n_boot):
        b_sum = 0.0
        for arr in block_cluster_arrays:
            idx = rng.integers(0, arr.size, size=arr.size)
            b_sum += float(np.mean(arr[idx]))
        boot[i] = b_sum / n_blocks

    ci_lo = float(np.percentile(boot, 2.5))
    ci_hi = float(np.percentile(boot, 97.5))
    # Two-sided sign-centered bootstrap p-value vs H0: mean_diff = 0.
    centered = boot - obs_mean
    p_boot = float((np.sum(np.abs(centered) >= abs(obs_mean) - 1e-12) + 1.0) / (n_boot + 1.0))

    b_arr = np.asarray(block_means, dtype=np.float64)
    b_sd = float(np.std(b_arr, ddof=1)) if b_arr.size > 1 else 0.0
    if b_arr.size > 1 and b_sd > 0.0:
        t_stat, t_p = stats.ttest_1samp(b_arr, 0.0)
        t_stat_f = round(float(t_stat), 6)
        t_p_f = round(float(t_p), 8)
    else:
        t_stat_f = None
        t_p_f = 1.0 if abs(obs_mean) <= 1e-12 else 0.0

    # Per-opponent descriptive means (never treated as independent CI families unless Bonferroni-corrected).
    by_opp: dict[str, float] = {}
    for opp in OPPONENTS:
        vals = [ia[k] - ib[k] for k in sorted(ia) if k[1] == opp]
        by_opp[opp] = round(float(np.mean(vals)), 6) if vals else 0.0

    return (
        {
            "n_paired_games": len(ia),
            "n_opening_color_pair_clusters": int(sum(len(c) for c in pair_clusters)),
            "n_seed_blocks": n_blocks,
            "mean_diff": round(obs_mean, 6),
            "block_means": [round(x, 6) for x in block_means],
            "block_sd": round(b_sd, 6),
            "block_paired_t_stat": t_stat_f,
            "block_paired_t_p_two_sided": t_p_f,
            "bootstrap_resamples": n_boot,
            "bootstrap_seed": int(seed),
            "pointwise_ci95_low": round(ci_lo, 6),
            "pointwise_ci95_high": round(ci_hi, 6),
            "p_two_sided_vs_null": round(p_boot, 8),
            "by_opponent_mean_diff": by_opp,
            "delta_min": delta_min,
        },
        boot,
    )


def _apply_simultaneous_and_holm(family: list[dict[str, Any]], boots: list[np.ndarray], *, alpha: float = ALPHA, delta_min: float = DELTA_MIN) -> None:
    """Apply max-T/sup-norm simultaneous 95% cluster-bootstrap CIs and Holm-Bonferroni."""
    if not family:
        return
    m = len(family)
    # Sup-norm studentized/centered band across the contrast family.
    diffs = np.asarray([c["score_delta"]["mean_diff"] for c in family], dtype=np.float64)
    mat = np.vstack(boots)  # (m, B)
    centered = np.abs(mat - diffs[:, None])
    scales = np.maximum(np.std(mat, axis=1, ddof=1), 1e-12)
    max_t = np.max(centered / scales[:, None], axis=0)
    q = float(np.percentile(max_t, 100.0 * (1.0 - alpha)))
    for i, c in enumerate(family):
        sd_i = float(np.std(mat[i], ddof=1))
        lo = float(diffs[i] - q * max(sd_i, 0.0))
        hi = float(diffs[i] + q * max(sd_i, 0.0))
        c["score_delta"]["simultaneous_ci95_low"] = round(lo, 6)
        c["score_delta"]["simultaneous_ci95_high"] = round(hi, 6)
        c["score_delta"]["simultaneous_multiplier_q"] = round(q, 6)
        c["score_delta"]["clears_delta_min"] = bool(lo > delta_min)

    # Holm-Bonferroni step-down adjusted p-values.
    order = sorted(range(m), key=lambda idx: family[idx]["score_delta"]["p_two_sided_vs_null"])
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, (m - rank) * family[idx]["score_delta"]["p_two_sided_vs_null"])
        running_max = max(running_max, adj)
        family[idx]["score_delta"]["holm_p_value"] = round(running_max, 8)
        family[idx]["score_delta"]["holm_reject_null_alpha005"] = bool(running_max < alpha)


def _trace_agreement(trace_a: Mapping[str, Mapping[str, Any]], trace_b: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    paired = sorted(set(trace_a) & set(trace_b))
    common = [k for k in paired if trace_a[k].get("board_key") and trace_a[k]["board_key"] == trace_b[k].get("board_key")]
    m_eq = 0
    wi_eq = 0
    rv_pairs = 0
    max_rv = 0.0
    for k in common:
        ta, tb = trace_a[k], trace_b[k]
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
        "common_states": n,
        "different_or_missing_board": len(paired) - n,
        "move_match_rate": round(m_eq / n, 6) if n else None,
        "move_diffs": n - m_eq,
        "exact_way_iters_match_rate": round(wi_eq / n, 6) if n else None,
        "rv_pairs": rv_pairs,
        "max_rv_diff": round(max_rv, 6) if rv_pairs else None,
    }


def _compute_timing_gate(arm_summaries: dict[str, dict[str, Any]], arm_lats: dict[str, list[float]]) -> dict[str, Any]:
    meds = {name: float(np.median(vals)) for name, vals in arm_lats.items() if vals}
    p90s = {name: float(np.percentile(vals, 90)) for name, vals in arm_lats.items() if vals}
    med_ratio = (max(meds.values()) / max(min(meds.values()), 1e-12)) if len(meds) >= 2 else 1.0
    p90_ratio = (max(p90s.values()) / max(min(p90s.values()), 1e-12)) if len(p90s) >= 2 else 1.0
    srv_misses = sum(int(s["server_deadline_misses"]) for s in arm_summaries.values())
    wall_ov = sum(int(s["wall_deadline_overruns"]) for s in arm_summaries.values())
    comb_ov = sum(int(s["combined_overruns"]) for s in arm_summaries.values())
    fallbacks = sum(int(s["fallbacks"]) for s in arm_summaries.values())
    reasons: list[str] = []
    if med_ratio > MEDIAN_RATIO_MAX:
        reasons.append(f"median_ratio {med_ratio:.4f} > {MEDIAN_RATIO_MAX}")
    if p90_ratio > P90_RATIO_MAX:
        reasons.append(f"p90_ratio {p90_ratio:.4f} > {P90_RATIO_MAX}")
    if srv_misses > 0:
        reasons.append(f"server_deadline_misses={srv_misses}")
    if wall_ov > 0:
        reasons.append(f"wall_deadline_overruns={wall_ov}")
    if fallbacks > 0:
        reasons.append(f"fallbacks={fallbacks}")
    passed = len(reasons) == 0
    return {
        "passed": passed,
        "status": "valid" if passed else "time_unmatched_invalid_for_superiority",
        "eligible_for_superiority": passed,
        "arm_medians_ms": {k: round(v, 4) for k, v in sorted(meds.items())},
        "arm_p90s_ms": {k: round(v, 4) for k, v in sorted(p90s.items())},
        "median_ratio": round(med_ratio, 6),
        "median_ratio_max": MEDIAN_RATIO_MAX,
        "p90_ratio": round(p90_ratio, 6),
        "p90_ratio_max": P90_RATIO_MAX,
        "server_deadline_misses": srv_misses,
        "wall_deadline_overruns": wall_ov,
        "combined_overruns": comb_ov,
        "fallbacks": fallbacks,
        "reasons": reasons,
    }


def _pool_arm_summaries(block_sums: list[dict[str, Any]], raw_lats: list[float]) -> dict[str, Any]:
    s0 = block_sums[0]
    wins = sum(int(s["wins"]) for s in block_sums)
    draws = sum(int(s["draws"]) for s in block_sums)
    losses = sum(int(s["losses"]) for s in block_sums)
    games = sum(int(s["games"]) for s in block_sums)
    total_moves = sum(int(s["total_moves"]) for s in block_sums)
    srv_misses = sum(int(s["server_deadline_misses"]) for s in block_sums)
    wall_ov = sum(int(s["wall_deadline_overruns"]) for s in block_sums)
    comb_ov = sum(int(s["combined_overruns"]) for s in block_sums)
    fallbacks = sum(int(s["fallbacks"]) for s in block_sums)
    way_counts: dict[str, int] = {}
    obs_kinds: set[str] = set()
    for s in block_sums:
        for k, v in s["effective_way_counts"].items():
            way_counts[k] = way_counts.get(k, 0) + int(v)
        obs_kinds.update(s["observer_kinds"])
    sims_mins = [s["sims_summary"]["min"] for s in block_sums if s.get("sims_summary")]
    sims_maxs = [s["sims_summary"]["max"] for s in block_sums if s.get("sims_summary")]
    sims_means = [s["sims_summary"]["mean"] for s in block_sums if s.get("sims_summary")]
    return {
        "track": s0["track"],
        "arm": s0["arm"],
        "role": s0["role"],
        "is_clipr_model": s0["is_clipr_model"],
        "cpu_enabled": s0["cpu_enabled"],
        "gpu_enabled": s0["gpu_enabled"],
        "controller_mode": s0["controller_mode"],
        "blocks": len(block_sums),
        "games": games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score_rate": round((wins + 0.5 * draws) / max(1, games), 6),
        "block_score_rates": [s["score_rate"] for s in block_sums],
        "legal_moves": sum(int(s["legal_moves"]) for s in block_sums),
        "total_moves": total_moves,
        "fallbacks": fallbacks,
        "server_restarts": sum(int(s["server_restarts"]) for s in block_sums),
        "server_deadline_misses": srv_misses,
        "wall_deadline_overruns": wall_ov,
        "combined_overruns": comb_ov,
        "overrun_rate": round(comb_ov / max(1, total_moves), 6),
        "root_value_present_moves": sum(int(s["root_value_present_moves"]) for s in block_sums),
        "root_value_missing_moves": sum(int(s["root_value_missing_moves"]) for s in block_sums),
        "sims_summary": (
            {"min": min(sims_mins), "max": max(sims_maxs), "mean_of_block_means": round(float(np.mean(sims_means)), 2)}
            if sims_mins
            else None
        ),
        "latency_ms": _pcts_ms(raw_lats),
        "cpu_controller_calls": sum(int(s["cpu_controller_calls"]) for s in block_sums),
        "cpu_interventions": sum(int(s["cpu_interventions"]) for s in block_sums),
        "withdraw_interventions": sum(int(s["withdraw_interventions"]) for s in block_sums),
        "early_stop_interventions": sum(int(s["early_stop_interventions"]) for s in block_sums),
        "early_stop_noop_under_budget": sum(int(s["early_stop_noop_under_budget"]) for s in block_sums),
        "early_stop_exceeded_cap_observed": sum(int(s["early_stop_exceeded_cap_observed"]) for s in block_sums),
        "advisory_would_intervene": sum(int(s["advisory_would_intervene"]) for s in block_sums),
        "cpu_overruns": sum(int(s["cpu_overruns"]) for s in block_sums),
        "live_rpc_calls": sum(int(s["live_rpc_calls"]) for s in block_sums),
        "live_gpu_forwards": sum(int(s["live_gpu_forwards"]) for s in block_sums),
        "eval_sha_mismatches": sum(int(s["eval_sha_mismatches"]) for s in block_sums),
        "effective_way_counts": way_counts,
        "observer_kinds": sorted(obs_kinds),
        "budget_us": s0["budget_us"],
        "virtual_clock_blocks": s0["virtual_clock_blocks"],
        "hard_budget": s0["hard_budget"],
        "child_hwm_mib_max": max((s["child_hwm_mib"] for s in block_sums if s["child_hwm_mib"] is not None), default=None),
        "peak_rss_mib": max(s["peak_rss_mib"] for s in block_sums),
    }


def _collect_env_info(qbin_info: Mapping[str, Any], defaults: Mapping[str, Any], gpu_gate_passed: bool) -> dict[str, Any]:
    import scipy

    torch_ver = None
    cuda_rt = None
    cudnn_ver = None
    cuda_avail = False
    gpu_name = None
    if gpu_gate_passed:
        import torch

        torch_ver = torch.__version__
        cuda_rt = torch.version.cuda
        cudnn_ver = torch.backends.cudnn.version()
        cuda_avail = bool(torch.cuda.is_available())
        gpu_name = torch.cuda.get_device_name(0) if cuda_avail else None
    else:
        # Read version metadata without initializing CUDA runtime.
        import importlib.metadata

        try:
            torch_ver = importlib.metadata.version("torch")
        except importlib.metadata.PackageNotFoundError:
            torch_ver = None
        if torch_ver and "+cu" in torch_ver:
            raw_cu = torch_ver.split("+cu", 1)[1]
            if len(raw_cu) >= 3 and raw_cu.isdigit():
                cuda_rt = f"{raw_cu[:-1]}.{raw_cu[-1]}"
    return {
        "clipr_version": __version__,
        "python": sys.version.split()[0],
        "python_impl": sys.implementation.name,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": torch_ver,
        "cuda_runtime": cuda_rt,
        "cudnn_version": cudnn_ver,
        "cuda_available": cuda_avail,
        "cuda_touched": bool(gpu_gate_passed),
        "gpu_name": gpu_name,
        "determinism_env_contract": {
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG", ""),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS", ""),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", ""),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", ""),
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": os.environ.get("PYTEST_DISABLE_PLUGIN_AUTOLOAD", ""),
            "PYTHONDONTWRITEBYTECODE": os.environ.get("PYTHONDONTWRITEBYTECODE", ""),
        },
        "quartz_bin": dict(qbin_info),
        "runtime_defaults": dict(defaults),
    }


def _count_leftover_socks() -> list[str]:
    tmp = Path("/tmp")
    return sorted(p.name for p in tmp.glob("clipr-rc2-*"))


def run_study(out_dir: Path = OUT_DIR_DEFAULT, *, gpu_wait_s: float = GPU_IDLE_WAIT_S) -> dict[str, Any]:
    defaults = _check_runtime_defaults()
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    q1_pool = lock["seed_pools"]["Q1"]
    q_blocks = q1_pool["blocks"]
    tp_block_seeds = q1_pool["transposition_block_seeds"]
    bootstrap_seed = int(q1_pool["bootstrap_seed"])

    quartz_bin_str = os.environ.get("QUARTZ_BIN", "")
    if not quartz_bin_str:
        raise RuntimeError("QUARTZ_BIN environment variable is required")
    quartz_bin = Path(quartz_bin_str)
    qbin_info = _verify_quartz_binary(quartz_bin, lock)

    gpu_gate = check_gpu_idle_gate(wait_seconds=gpu_wait_s)
    gpu_idle = bool(gpu_gate["gate_passed"])
    if not gpu_idle:
        # Strict non-interference: guarantee CUDA is hidden before any subprocess or torch import.
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    server_env = dict(os.environ)
    server_env["OMP_NUM_THREADS"] = "1"
    server_env["OPENBLAS_NUM_THREADS"] = "1"
    server_env["MKL_NUM_THREADS"] = "1"
    server_env["RAYON_NUM_THREADS"] = "1"
    server_env["Q170_CACHE_FAST"] = "1"
    server_env["QUARTZ173_PROD"] = "1"
    if not gpu_idle:
        server_env["CUDA_VISIBLE_DEVICES"] = ""

    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "factorial.jsonl"
    summary_path = out_dir / "summary.json"
    env_info = _collect_env_info(qbin_info, defaults, gpu_idle)

    config = {
        "node": "Q1",
        "budget_us": BUDGET_US,
        "budget_reserve_us": BUDGET_RESERVE_US,
        "budget_scope": "request",
        "hard_budget": True,
        "active_withdraw_target": "timed_base_cpu_remaining_budget_us",
        "requested_iters": REQUESTED_ITERS,
        "low_iters": LOW_ITERS,
        "opp_iters": OPP_ITERS,
        "virtual_clock_blocks": VIRTUAL_CLOCK_BLOCKS,
        "ctrl_cpu_budget_us": CTRL_CPU_BUDGET_US,
        "openings_count": len(OPENINGS),
        "opponents": list(OPPONENTS),
        "seed_blocks": len(q_blocks),
        "paired_games_per_block": 64,
        "total_games_per_arm": 64 * len(q_blocks),
        "transposition_pairs_per_block": len(TRANSPOSITION_PAIRS),
        "bootstrap_seed": bootstrap_seed,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "delta_min": DELTA_MIN,
        "alpha": ALPHA,
        "median_ratio_max": MEDIAN_RATIO_MAX,
        "p90_ratio_max": P90_RATIO_MAX,
        "gpu_idle_gate_passed": gpu_idle,
    }
    config_sha = _canonical_json_sha256(config)
    input_sha256 = {
        "production/rc2/validation/L1/lock.json": sha256_file(LOCK_PATH),
        "production/rc2/pilots/qfinal/rollouts.json": sha256_file(PILOT_QFINAL_DIR / "rollouts.json"),
        "production/rc2/pilots/qfinal/controller.json": sha256_file(PILOT_QFINAL_DIR / "controller.json"),
        "studies/games/quartz_cpu.py": sha256_file(ROOT / "studies" / "games" / "quartz_cpu.py"),
        "studies/games/quartz_2x2.py": sha256_file(ROOT / "studies" / "games" / "quartz_2x2.py"),
    }
    code_sha256 = {
        "studies/rc2/quartz_confirm.py": sha256_file(Path(__file__).resolve()),
        "src/clipr_net/quartz.py": sha256_file(ROOT / "src" / "clipr_net" / "quartz.py"),
        "src/clipr_net/quartz_cpu.py": sha256_file(ROOT / "src" / "clipr_net" / "quartz_cpu.py"),
    }

    phase_ns: dict[str, int] = {k: 0 for k in SECTION5_PHASES}
    jsonl_records: list[dict[str, Any]] = []
    spawned_procs: list[Any] = []
    sock_paths_used: list[str] = []
    tmp_root = Path(tempfile.mkdtemp(prefix="clipr-rc2-q1-", dir="/tmp"))

    def _track_proc(proc: Any) -> None:
        if proc is not None:
            spawned_procs.append(proc)

    def _track_server(srv: Any) -> None:
        _track_proc(getattr(srv, "_proc", None))

    def _spawn_plain_srv() -> QuartzServer:
        s = QuartzServer(quartz_bin, env=server_env, cwd=tmp_root, timeout=15.0)
        _track_server(s)
        s.configure("tictactoe", clear_cache=True)
        return s

    wall_game_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    wall_block_sums: dict[str, list[dict[str, Any]]] = defaultdict(list)
    wall_raw_lats: dict[str, list[float]] = defaultdict(list)
    wall_traces: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)

    bridge_game_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    bridge_block_sums: dict[str, list[dict[str, Any]]] = defaultdict(list)
    bridge_raw_lats: dict[str, list[float]] = defaultdict(list)
    bridge_traces: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)

    deferred_rows: list[dict[str, Any]] = []
    block_models: list[dict[str, Any]] = []
    block_audits: list[dict[str, Any]] = []
    transposition_rows: list[dict[str, Any]] = []
    f3_verif: dict[str, Any] = {}
    t_study0 = time.monotonic_ns()
    ext_gen2_info: dict[str, Any] = {"present": False, "is_clipr_model": False, "role": "external_reference_baseline"}

    try:
        # 1. Re-verify F3 210-row parity & live binary behavior on d7cb9a79...
        f3_verif = _reverify_f3_live(quartz_bin, server_env, tmp_root, _track_server)
        jsonl_records.append(
            {
                "schema": SCHEMA_FACTORIAL,
                "record_type": "meta",
                "node": "Q1",
                "environment": env_info,
                "config": config,
                "config_sha256": config_sha,
                "input_sha256": input_sha256,
                "code_sha256": code_sha256,
                "gpu_idle_gate": gpu_gate,
            }
        )
        jsonl_records.append({"schema": SCHEMA_FACTORIAL, "record_type": "f3_reverification", **f3_verif})

        # 2. Train block-specific CPU controllers from L1-locked seeds (zero .pt committed).
        block_ctrls: list[dict[str, Any]] = []
        with QuartzServer(quartz_bin, env=server_env, cwd=tmp_root, timeout=15.0) as opp_srv:
            _track_server(opp_srv)
            for blk in q_blocks:
                b_idx = int(blk["block"])
                data_seed = int(blk["controller_data_seed"])
                train_seed = int(blk["controller_train_seed"])
                pair_seeds = list(tp_block_seeds[f"block_{b_idx}"])

                t_d0 = time.monotonic_ns()
                with QuartzServer(quartz_bin, env=server_env, cwd=tmp_root, timeout=15.0) as c_srv:
                    _track_server(c_srv)
                    raw_recs, _walls, _ = g04_study._collect_quartz_games(
                        c_srv, n_games=32, seed=data_seed, iters=REQUESTED_ITERS
                    )
                t_d1 = time.monotonic_ns()
                phase_ns["data_encode"] += t_d1 - t_d0
                cutoff_tick = int(len(raw_recs) * 0.7)

                t_tr0 = time.monotonic_ns()
                traj_arch, traj_tensors, traj_meta = train_cpu_controller(
                    raw_recs, cutoff_tick=cutoff_tick, seed=train_seed, epochs=40, lr=0.03, hidden_dim=24, history_mode="trajectory"
                )
                mk_arch, mk_tensors, mk_meta = train_cpu_controller(
                    raw_recs, cutoff_tick=cutoff_tick, seed=train_seed, epochs=40, lr=0.03, hidden_dim=24, history_mode="markov_only"
                )
                t_tr1 = time.monotonic_ns()
                phase_ns["init_train"] += t_tr1 - t_tr0

                w_path = tmp_root / f"q1_b{b_idx}_traj.clprcpu"
                save_controller_weights(w_path, traj_arch, traj_tensors)
                traj_arch, traj_tensors, traj_sha = load_controller_weights(w_path)
                mk_path = tmp_root / f"q1_b{b_idx}_markov.clprcpu"
                save_controller_weights(mk_path, mk_arch, mk_tensors)
                mk_arch, mk_tensors, mk_sha = load_controller_weights(mk_path)

                b_model = {
                    "schema": SCHEMA_FACTORIAL,
                    "record_type": "block_model",
                    "block": b_idx,
                    "controller_data_seed": data_seed,
                    "controller_train_seed": train_seed,
                    "rollout_rows": len(raw_recs),
                    "cutoff_tick": cutoff_tick,
                    "used_samples": int(traj_meta["training_data"]["used_samples"]),
                    "dataset_sha256": str(traj_meta["training_data"]["dataset_sha256"]),
                    "trajectory_weights_sha256": traj_sha,
                    "markov_weights_sha256": mk_sha,
                    "traj_first_loss": round(float(traj_meta["first_loss"]), 6),
                    "traj_final_loss": round(float(traj_meta["final_loss"]), 6),
                    "markov_final_loss": round(float(mk_meta["final_loss"]), 6),
                    "data_collect_wall_ms": round((t_d1 - t_d0) / 1e6, 3),
                    "train_wall_ms": round((t_tr1 - t_tr0) / 1e6, 3),
                }
                block_models.append(b_model)
                jsonl_records.append(b_model)
                block_ctrls.append(
                    {
                        "block": b_idx,
                        "spec": blk,
                        "pair_seeds": pair_seeds,
                        "raw_recs": raw_recs,
                        "cutoff_tick": cutoff_tick,
                        "traj_arch": traj_arch,
                        "traj_tensors": traj_tensors,
                        "traj_sha": traj_sha,
                        "mk_tensors": mk_tensors,
                    }
                )

                # Per-block audits (path dependence, cross-game reset, delayed censoring, withdrawal lease).
                with QuartzServer(quartz_bin, env=server_env, cwd=tmp_root, timeout=15.0) as a_srv:
                    _track_server(a_srv)
                    a_srv.configure("tictactoe", clear_cache=True)
                    aud = _run_block_audits(
                        block_idx=b_idx,
                        block_spec=blk,
                        server=a_srv,
                        arch_cfg=traj_arch,
                        traj_tensors=traj_tensors,
                        markov_tensors=mk_tensors,
                        raw_recs=raw_recs,
                        cutoff_tick=cutoff_tick,
                    )
                aud_row = {"schema": SCHEMA_FACTORIAL, "record_type": "audit", "block": b_idx, **aud}
                block_audits.append(aud_row)
                jsonl_records.append(aud_row)

            # 3. Track A (Equal-Wall-Clock CPU arms) + Track B (Companion Equal-Sim Bridge CPU arms).
            for bc in block_ctrls:
                b_idx = int(bc["block"])
                blk = bc["spec"]
                pair_seeds = bc["pair_seeds"]
                traj_arch = bc["traj_arch"]
                traj_tensors = bc["traj_tensors"]
                traj_sha = bc["traj_sha"]

                cpu_wall_arms = (
                    ("timed_base_cpu", "equal_wall_baseline", False, "none", None),
                    (
                        "cpu_ctrl_observe",
                        "factorial_2x2_cell",
                        True,
                        "observe_only",
                        QuartzCpuController(
                            traj_arch, traj_tensors, mode="observe_only", cpu_budget_us=CTRL_CPU_BUDGET_US, low_iters=LOW_ITERS, rng_seed=int(blk["arena_base"])
                        ),
                    ),
                    (
                        "cpu_ctrl_active",
                        "diagnostic_active_probe",
                        True,
                        "active",
                        QuartzCpuController(
                            traj_arch, traj_tensors, mode="active", cpu_budget_us=CTRL_CPU_BUDGET_US, low_iters=LOW_ITERS, rng_seed=int(blk["arena_base"]) + 1
                        ),
                    ),
                )
                for arm_name, role, cpu_en, ctrl_mode, ctrl_obj in cpu_wall_arms:
                    srv = _spawn_plain_srv()
                    try:
                        srv, g_rows, b_sum, tp_row, trace = _play_arm_block(
                            track="equal_wall",
                            block_idx=b_idx,
                            block_spec=blk,
                            arm_name=arm_name,
                            role=role,
                            is_clipr_model=True,
                            cpu_enabled=cpu_en,
                            gpu_enabled=False,
                            base_way="cpu",
                            controller_mode=ctrl_mode,
                            budget_us=BUDGET_US,
                            virtual_clock_blocks=None,
                            server=srv,
                            opp_server=opp_srv,
                            restart_server=_spawn_plain_srv,
                            worker=None,
                            controller=ctrl_obj,
                            model_sha256="",
                            controller_sha256=traj_sha if ctrl_obj is not None else "",
                            expected_eval_sha=None,
                            pair_seeds=pair_seeds,
                            phase_ns=phase_ns,
                        )
                    finally:
                        srv.close()
                    wall_game_rows[arm_name].extend(g_rows)
                    wall_raw_lats[arm_name].extend(b_sum.pop("_raw_lat_ms"))
                    wall_block_sums[arm_name].append(b_sum)
                    wall_traces[arm_name].update(trace)
                    transposition_rows.append(tp_row)
                    jsonl_records.extend(g_rows)
                    jsonl_records.append(b_sum)
                    jsonl_records.append(tp_row)

                bridge_arms = (
                    ("bridge_direct_i64", "equal_sim_bridge", False, "direct", "none", None, None),
                    ("bridge_cpu_vcb4_i64", "equal_sim_bridge", False, "cpu", "none", VIRTUAL_CLOCK_BLOCKS, None),
                    (
                        "bridge_cpu_obs_vcb4_i64",
                        "equal_sim_bridge",
                        True,
                        "cpu",
                        "observe_only",
                        VIRTUAL_CLOCK_BLOCKS,
                        QuartzCpuController(
                            traj_arch, traj_tensors, mode="observe_only", cpu_budget_us=CTRL_CPU_BUDGET_US, low_iters=LOW_ITERS, rng_seed=int(blk["probe_base"])
                        ),
                    ),
                    (
                        "bridge_cpu_act_vcb4_i64",
                        "equal_sim_bridge_diagnostic",
                        True,
                        "cpu",
                        "active",
                        VIRTUAL_CLOCK_BLOCKS,
                        QuartzCpuController(
                            traj_arch, traj_tensors, mode="active", cpu_budget_us=CTRL_CPU_BUDGET_US, low_iters=LOW_ITERS, rng_seed=int(blk["probe_base"]) + 1
                        ),
                    ),
                )
                for arm_name, role, cpu_en, b_way, ctrl_mode, vcb, ctrl_obj in bridge_arms:
                    srv = _spawn_plain_srv()
                    try:
                        srv, g_rows, b_sum, tp_row, trace = _play_arm_block(
                            track="equal_sim_bridge",
                            block_idx=b_idx,
                            block_spec=blk,
                            arm_name=arm_name,
                            role=role,
                            is_clipr_model=True,
                            cpu_enabled=cpu_en,
                            gpu_enabled=False,
                            base_way=b_way,
                            controller_mode=ctrl_mode,
                            budget_us=None,
                            virtual_clock_blocks=vcb,
                            server=srv,
                            opp_server=opp_srv,
                            restart_server=_spawn_plain_srv,
                            worker=None,
                            controller=ctrl_obj,
                            model_sha256="",
                            controller_sha256=traj_sha if ctrl_obj is not None else "",
                            expected_eval_sha=None,
                            pair_seeds=pair_seeds,
                            phase_ns=phase_ns,
                        )
                    finally:
                        srv.close()
                    bridge_game_rows[arm_name].extend(g_rows)
                    bridge_raw_lats[arm_name].extend(b_sum.pop("_raw_lat_ms"))
                    bridge_block_sums[arm_name].append(b_sum)
                    bridge_traces[arm_name].update(trace)
                    transposition_rows.append(tp_row)
                    jsonl_records.extend(g_rows)
                    jsonl_records.append(b_sum)
                    jsonl_records.append(tp_row)

            # 4. GPU cells: run ONLY if two-step GPU-Idle Gate passed; otherwise defer cleanly.
            if not gpu_idle:
                for arm_name, role, is_clipr, cpu_en, gpu_en, ctrl_mode in DEFERRED_GPU_ARMS:
                    d_row = {
                        "schema": SCHEMA_FACTORIAL,
                        "record_type": "deferred_gpu_cell",
                        "track": "equal_wall",
                        "arm": arm_name,
                        "role": role,
                        "is_clipr_model": is_clipr,
                        "cpu_enabled": cpu_en,
                        "gpu_enabled": gpu_en,
                        "controller_mode": ctrl_mode,
                        "status": "deferred_external_gpu_occupied",
                        "reason": "Two-step GPU-Idle Gate FALSE; CUDA untouched to avoid interfering with external GPU jobs.",
                        "nvidia_smi_load": gpu_gate["checks"],
                    }
                    deferred_rows.append(d_row)
                    jsonl_records.append(d_row)
            else:
                import torch

                def _make_gpu_spawner(sock_p: str, eval_p: Path) -> Callable[[], QuartzServer]:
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

                for bc in block_ctrls:
                    b_idx = int(bc["block"])
                    blk = bc["spec"]
                    pair_seeds = bc["pair_seeds"]
                    g_seed = int(blk["gpu_model_train_seed"])
                    configure_deterministic_runtime(g_seed, use_cuda=True)
                    g_weights = tmp_root / f"q1_b{b_idx}_g03.clprw"
                    t_gtr0 = time.monotonic_ns()
                    g_meta = train_clipr_quartz_weights(
                        g_weights, seed=g_seed, n_games=64, epochs=4, batch_size=64, lr=2e-3, train_device="cpu"
                    )
                    phase_ns["init_train"] += time.monotonic_ns() - t_gtr0
                    g_sha = str(g_meta["weights_sha256"])

                    gpu_specs = (
                        ("gpu_pattern", "factorial_2x2_cell", False, "none", None),
                        (
                            "cpu_plus_gpu_observe",
                            "factorial_2x2_cell",
                            True,
                            "observe_only",
                            QuartzCpuController(
                                bc["traj_arch"], bc["traj_tensors"], mode="observe_only", cpu_budget_us=CTRL_CPU_BUDGET_US, low_iters=LOW_ITERS, rng_seed=int(blk["arena_base"]) + 2
                            ),
                        ),
                        (
                            "cpu_plus_gpu_active",
                            "diagnostic_active_probe",
                            True,
                            "active",
                            QuartzCpuController(
                                bc["traj_arch"], bc["traj_tensors"], mode="active", cpu_budget_us=CTRL_CPU_BUDGET_US, low_iters=LOW_ITERS, rng_seed=int(blk["arena_base"]) + 3
                            ),
                        ),
                    )
                    for arm_name, role, cpu_en, ctrl_mode, ctrl_obj in gpu_specs:
                        with paired_quartz_gpu_server(
                            quartz_bin, g_weights, device="cuda:0", fast_forward=False, cwd=tmp_root, timeout=15.0
                        ) as (worker_g, srv_g, _conf_g):
                            _track_server(srv_g)
                            sock_paths_used.append(worker_g.sock_path)
                            cur_g = srv_g
                            try:
                                cur_g, g_rows, b_sum, tp_row, trace = _play_arm_block(
                                    track="equal_wall",
                                    block_idx=b_idx,
                                    block_spec=blk,
                                    arm_name=arm_name,
                                    role=role,
                                    is_clipr_model=True,
                                    cpu_enabled=cpu_en,
                                    gpu_enabled=True,
                                    base_way="gpu",
                                    controller_mode=ctrl_mode,
                                    budget_us=BUDGET_US,
                                    virtual_clock_blocks=None,
                                    server=cur_g,
                                    opp_server=opp_srv,
                                    restart_server=_make_gpu_spawner(worker_g.sock_path, g_weights),
                                    worker=worker_g,
                                    controller=ctrl_obj,
                                    model_sha256=g_sha,
                                    controller_sha256=bc["traj_sha"] if ctrl_obj is not None else "",
                                    expected_eval_sha=g_sha,
                                    pair_seeds=pair_seeds,
                                    phase_ns=phase_ns,
                                )
                            finally:
                                if cur_g is not srv_g:
                                    cur_g.close()
                        wall_game_rows[arm_name].extend(g_rows)
                        wall_raw_lats[arm_name].extend(b_sum.pop("_raw_lat_ms"))
                        wall_block_sums[arm_name].append(b_sum)
                        wall_traces[arm_name].update(trace)
                        transposition_rows.append(tp_row)
                        jsonl_records.extend(g_rows)
                        jsonl_records.append(b_sum)
                        jsonl_records.append(tp_row)

                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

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
                        for bc in block_ctrls:
                            srv_g2 = ext_spawner()
                            try:
                                srv_g2, g_rows, b_sum, tp_row, trace = _play_arm_block(
                                    track="equal_wall",
                                    block_idx=int(bc["block"]),
                                    block_spec=bc["spec"],
                                    arm_name="quartz_gen2_ref",
                                    role="external_reference_baseline",
                                    is_clipr_model=False,
                                    cpu_enabled=False,
                                    gpu_enabled=True,
                                    base_way="gpu",
                                    controller_mode="none",
                                    budget_us=BUDGET_US,
                                    virtual_clock_blocks=None,
                                    server=srv_g2,
                                    opp_server=opp_srv,
                                    restart_server=ext_spawner,
                                    worker=None,
                                    controller=None,
                                    model_sha256=gen2_sha,
                                    controller_sha256="",
                                    expected_eval_sha=gen2_sha,
                                    pair_seeds=bc["pair_seeds"],
                                    phase_ns=phase_ns,
                                )
                            finally:
                                srv_g2.close()
                            wall_game_rows["quartz_gen2_ref"].extend(g_rows)
                            wall_raw_lats["quartz_gen2_ref"].extend(b_sum.pop("_raw_lat_ms"))
                            wall_block_sums["quartz_gen2_ref"].append(b_sum)
                            wall_traces["quartz_gen2_ref"].update(trace)
                            transposition_rows.append(tp_row)
                            jsonl_records.extend(g_rows)
                            jsonl_records.append(b_sum)
                            jsonl_records.append(tp_row)
                        ext_gen2_info = {
                            "present": True,
                            "is_clipr_model": False,
                            "role": "external_reference_baseline",
                            "worker_basename": gen2_worker.name,
                            "model_basename": gen2_model.name,
                            "model_sha256": gen2_sha,
                            "worker_hwm_mib": _proc_vm_mib(ext_proc.pid, "VmHWM"),
                        }
                    finally:
                        _reap_proc_gracefully(ext_proc)
                        if ext_td is not None:
                            shutil.rmtree(ext_td, ignore_errors=True)
                else:
                    deferred_rows.append(
                        {
                            "schema": SCHEMA_FACTORIAL,
                            "record_type": "deferred_gpu_cell",
                            "track": "equal_wall",
                            "arm": "quartz_gen2_ref",
                            "role": "external_reference_baseline",
                            "is_clipr_model": False,
                            "cpu_enabled": False,
                            "gpu_enabled": True,
                            "controller_mode": "none",
                            "status": "external_reference_assets_missing",
                            "reason": "fit174_gen2_s1941_mean.pt or worker_v13.py not found via sibling/env path.",
                        }
                    )
                    jsonl_records.append(deferred_rows[-1])
    finally:
        for p in spawned_procs:
            try:
                if p.poll() is None:
                    _reap_proc_gracefully(p)
            except Exception:
                pass
        for sp in sock_paths_used:
            try:
                Path(sp).unlink(missing_ok=True)
            except OSError:
                pass
        shutil.rmtree(tmp_root, ignore_errors=True)

    # 5. Pool summaries, timing gates, and strictly separated contrast families.
    wall_pooled = {arm: _pool_arm_summaries(sums, wall_raw_lats[arm]) for arm, sums in wall_block_sums.items()}
    bridge_pooled = {arm: _pool_arm_summaries(sums, bridge_raw_lats[arm]) for arm, sums in bridge_block_sums.items()}
    wall_timing_gate = _compute_timing_gate(wall_pooled, wall_raw_lats)
    gpu_conditioned_timing_gate: dict[str, Any] | None = None
    if "gpu_pattern" in wall_pooled:
        gpu_gate_arms = ("gpu_pattern", "cpu_plus_gpu_observe", "cpu_plus_gpu_active")
        gpu_conditioned_timing_gate = _compute_timing_gate(
            {k: wall_pooled[k] for k in gpu_gate_arms if k in wall_pooled},
            {k: wall_raw_lats[k] for k in gpu_gate_arms if k in wall_raw_lats},
        )

    wall_contrasts: list[dict[str, Any]] = []
    wall_boots: list[np.ndarray] = []
    wall_pairs: list[tuple[str, str]] = [
        ("cpu_ctrl_observe", "timed_base_cpu"),
        ("cpu_ctrl_active", "timed_base_cpu"),
        ("cpu_ctrl_active", "cpu_ctrl_observe"),
    ]
    if "gpu_pattern" in wall_game_rows:
        wall_pairs.extend(
            [
                ("gpu_pattern", "timed_base_cpu"),
                ("cpu_plus_gpu_observe", "gpu_pattern"),
                ("cpu_plus_gpu_active", "gpu_pattern"),
                ("cpu_plus_gpu_observe", "timed_base_cpu"),
                ("cpu_plus_gpu_active", "timed_base_cpu"),
            ]
        )
    if "quartz_gen2_ref" in wall_game_rows:
        wall_pairs.extend([("quartz_gen2_ref", "timed_base_cpu"), ("quartz_gen2_ref", "gpu_pattern")])

    for idx, (arm_a, arm_b) in enumerate(wall_pairs):
        sd, boot = _cluster_bootstrap_paired(
            wall_game_rows[arm_a],
            wall_game_rows[arm_b],
            seed=_derive_seed(bootstrap_seed, "equal_wall", idx, arm_a, arm_b),
        )
        c_row = {
            "schema": SCHEMA_FACTORIAL,
            "record_type": "contrast",
            "track": "equal_wall",
            "contrast": f"{arm_a} - {arm_b}",
            "arm_a": arm_a,
            "arm_b": arm_b,
            "score_delta": sd,
            "p50_ms_delta": round(float(wall_pooled[arm_a]["latency_ms"]["p50_ms"]) - float(wall_pooled[arm_b]["latency_ms"]["p50_ms"]), 4),
            "p90_ms_delta": round(float(wall_pooled[arm_a]["latency_ms"]["p90_ms"]) - float(wall_pooled[arm_b]["latency_ms"]["p90_ms"]), 4),
            "overrun_rate_delta": round(float(wall_pooled[arm_a]["overrun_rate"]) - float(wall_pooled[arm_b]["overrun_rate"]), 6),
            "trace_agreement": _trace_agreement(wall_traces[arm_a], wall_traces[arm_b]),
        }
        wall_contrasts.append(c_row)
        wall_boots.append(boot)
    _apply_simultaneous_and_holm(wall_contrasts, wall_boots)

    # True 2x2 interaction (computed only when all 4 cells executed).
    interactions: dict[str, Any] = {}
    if {"gpu_pattern", "cpu_plus_gpu_observe", "cpu_ctrl_observe", "timed_base_cpu"} <= wall_game_rows.keys():
        def _slot_map(rows: Sequence[Mapping[str, Any]]) -> dict[tuple[int, str, int, int], float]:
            return {(int(r["block"]), str(r["opponent"]), int(r["opening_idx"]), int(r["arm_color"])): float(r["score"]) for r in rows}

        def _inter(cg_n: str, g_n: str, c_n: str, b_n: str, tag: str) -> dict[str, Any]:
            mcg, mg, mc, mb = _slot_map(wall_game_rows[cg_n]), _slot_map(wall_game_rows[g_n]), _slot_map(wall_game_rows[c_n]), _slot_map(wall_game_rows[b_n])
            syn_a = [{"block": k[0], "opponent": k[1], "opening_idx": k[2], "arm_color": k[3], "score": mcg[k] - mg[k]} for k in sorted(mb)]
            syn_b = [{"block": k[0], "opponent": k[1], "opening_idx": k[2], "arm_color": k[3], "score": mc[k] - mb[k]} for k in sorted(mb)]
            d_int, _ = _cluster_bootstrap_paired(syn_a, syn_b, seed=_derive_seed(bootstrap_seed, "interaction", tag))
            return d_int

        interactions["observe_only"] = _inter("cpu_plus_gpu_observe", "gpu_pattern", "cpu_ctrl_observe", "timed_base_cpu", "obs")
        if {"cpu_plus_gpu_active", "cpu_ctrl_active"} <= wall_game_rows.keys():
            interactions["active"] = _inter("cpu_plus_gpu_active", "gpu_pattern", "cpu_ctrl_active", "timed_base_cpu", "act")
    else:
        interactions["status"] = "deferred_external_gpu_occupied"

    bridge_contrasts: list[dict[str, Any]] = []
    bridge_boots: list[np.ndarray] = []
    bridge_pairs = [
        ("bridge_cpu_vcb4_i64", "bridge_direct_i64"),
        ("bridge_cpu_obs_vcb4_i64", "bridge_cpu_vcb4_i64"),
        ("bridge_cpu_act_vcb4_i64", "bridge_cpu_vcb4_i64"),
    ]
    for idx, (arm_a, arm_b) in enumerate(bridge_pairs):
        sd, boot = _cluster_bootstrap_paired(
            bridge_game_rows[arm_a],
            bridge_game_rows[arm_b],
            seed=_derive_seed(bootstrap_seed, "equal_sim_bridge", idx, arm_a, arm_b),
        )
        c_row = {
            "schema": SCHEMA_FACTORIAL,
            "record_type": "contrast",
            "track": "equal_sim_bridge",
            "contrast": f"{arm_a} - {arm_b}",
            "arm_a": arm_a,
            "arm_b": arm_b,
            "score_delta": sd,
            "p50_ms_delta": round(float(bridge_pooled[arm_a]["latency_ms"]["p50_ms"]) - float(bridge_pooled[arm_b]["latency_ms"]["p50_ms"]), 4),
            "trace_agreement": _trace_agreement(bridge_traces[arm_a], bridge_traces[arm_b]),
            "note": "Companion equal-sim bridge (virtual_clock_blocks=4 vs direct iters=64); NOT equal-wall-clock superiority evidence.",
        }
        bridge_contrasts.append(c_row)
        bridge_boots.append(boot)
    _apply_simultaneous_and_holm(bridge_contrasts, bridge_boots)

    jsonl_records.extend(wall_contrasts)
    jsonl_records.extend(bridge_contrasts)

    reap_info = _check_children_reaped(spawned_procs)
    leftover_socks = _count_leftover_socks()
    cleanup = {
        **reap_info,
        "tmp_socks_created": len(sock_paths_used),
        "all_sock_paths_short_lt108": all(len(s.encode("utf-8")) < 108 for s in sock_paths_used),
        "leftover_tmp_clipr_rc2_socks": leftover_socks,
        "cleanup_clean": bool(reap_info["all_children_reaped"] and len(leftover_socks) == 0),
        "total_study_wall_s": round((time.monotonic_ns() - t_study0) / 1e9, 3),
    }
    jsonl_records.append({"schema": SCHEMA_FACTORIAL, "record_type": "cleanup", **cleanup})

    # Write compact JSONL atomically.
    tmp_jsonl = jsonl_path.with_suffix(".jsonl.tmp")
    with tmp_jsonl.open("w", encoding="utf-8") as fh:
        for rec in jsonl_records:
            fh.write(json.dumps(rec, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    tmp_jsonl.replace(jsonl_path)

    rec_counts = dict(sorted(Counter(r["record_type"] for r in jsonl_records).items()))
    audits_ok = all(
        a["cross_game_reset"]["passed"]
        and a["delayed_censoring"]["passed"]
        and a["withdrawal_lease"]["passed"]
        and a["path_dependence"]["g01_pathless_aliasing_blocked"]
        and a["path_dependence"]["g01_path_keyed_separated"]
        and a["path_dependence"]["observe_only_search_param_diffs"] == 0
        for a in block_audits
    )
    path_dep_detected = any(
        a["path_dependence"]["active_decision_flips"] > 0
        or a["path_dependence"]["active_max_score_diff"] > 1e-6
        or a["path_dependence"]["quartz_active_eval_flips"] > 0
        for a in block_audits
    )
    all_tp_obs_clean = all(
        r["move_diffs"] == 0 and r["value_diffs"] == 0 and r["way_or_iters_diffs"] == 0
        for r in transposition_rows
        if r["arm"] in ("cpu_ctrl_observe", "timed_base_cpu", "bridge_cpu_vcb4_i64", "bridge_cpu_obs_vcb4_i64")
    )
    all_vcb_obs_clean = all(
        r["move_diffs"] == 0 and r["value_diffs"] == 0 and r["way_or_iters_diffs"] == 0
        for r in transposition_rows
        if r["arm"] in ("bridge_cpu_vcb4_i64", "bridge_cpu_obs_vcb4_i64")
    )

    live_q8 = qbin_info["sha256"][:8]
    lock_q8 = qbin_info["l1_lock_sha256"][:8]
    hist_q8 = qbin_info["historical_pilot_sha256"][:8]
    if qbin_info["matches_l1_lock"]:
        digest_note = (
            f"QUARTZ_BIN sha256 {live_q8}... matches L1/lock.json but differs from historical pilot "
            f"binary {hist_q8}...; historical pilot runs are never pooled with Q1."
        )
    else:
        digest_note = (
            f"QUARTZ_BIN sha256 {live_q8}... (explicit QUARTZ_SHA256 override) differs from both "
            f"L1/lock.json binary {lock_q8}... and historical pilot binary {hist_q8}...; "
            f"runs are never pooled across binary digests."
        )
    limitations = [
        digest_note,
        f"Live QUARTZ_BIN {live_q8}... ignores iters=16/64 under budget_us=8000 (runs up to 4096 sims / 256 blocks) and under virtual_clock_blocks=4 (runs 64 sims / 4 blocks), so early_stop_low_iters is measured as a no-op under both clocks.",
        "Sample size N=3 seed blocks (64 paired games/block, 192 total/arm) limits block-level t-test power (df=2); stratified opening-pair cluster bootstrap CIs are reported alongside block-level means/SDs.",
    ]
    if not gpu_idle:
        limitations.append(
            "GPU-Idle Gate FALSE (external GPU compute jobs active); gpu_pattern, cpu_plus_gpu_observe, cpu_plus_gpu_active, and quartz_gen2_ref are deferred_external_gpu_occupied with CUDA untouched."
        )
    if path_dep_detected:
        limitations.append(
            "Path-dependent evaluation shifts remain present on active history-dependent controller probes; safety gate keeps Quartz CPU restricted to observe_only, active=OFF, cpu_plus_gpu=OFF."
        )
    if not wall_timing_gate["passed"]:
        limitations.append(
            f"Equal-wall-clock CPU timing validity gate did not pass ({'; '.join(wall_timing_gate['reasons'])}); superiority claims are prohibited."
        )

    summary = {
        "schema": SCHEMA_SUMMARY,
        "node": "Q1",
        "publication": "held_before_tag",
        "default_promotion_allowed": False,
        "environment": env_info,
        "runtime_defaults": defaults,
        "gpu_idle_gate": gpu_gate,
        "binary_verification": qbin_info,
        "f3_reverification": f3_verif,
        "config": config,
        "config_sha256": config_sha,
        "input_sha256": input_sha256,
        "code_sha256": code_sha256,
        "factorial_jsonl_path": "production/rc2/validation/Q1/factorial.jsonl",
        "factorial_jsonl_sha256": sha256_file(jsonl_path),
        "factorial_jsonl_bytes": int(jsonl_path.stat().st_size),
        "record_counts": rec_counts,
        "block_models": block_models,
        "equal_wall_track": {
            "status": "cpu_only_completed_gpu_deferred" if not gpu_idle else "full_2x2_completed",
            "arms": wall_pooled,
            "timing_validity_gate": wall_timing_gate,
            "gpu_conditioned_timing_gate": gpu_conditioned_timing_gate,
            "contrasts": wall_contrasts,
            "interactions": interactions,
            "external_gen2_ref": ext_gen2_info,
        },
        "equal_sim_bridge_track": {
            "status": "completed",
            "arms": bridge_pooled,
            "contrasts": bridge_contrasts,
        },
        "deferred_gpu_cells": deferred_rows,
        "transposition_summary": [
            {k: v for k, v in r.items() if k != "pairs"} for r in transposition_rows
        ],
        "audits": {
            "all_integrity_and_leakage_audits_passed": audits_ok,
            "path_dependence_detected_on_active_probes": path_dep_detected,
            "all_observe_and_base_transpositions_invariant": all_tp_obs_clean,
            "all_virtual_clock_obs_transpositions_invariant": all_vcb_obs_clean,
            "by_block": block_audits,
        },
        "section5_phase_totals_ms": {k: round(v / 1e6, 4) for k, v in phase_ns.items()},
        "cleanup": cleanup,
        "limitations": limitations,
        "honest_verdict": {
            "quartz_cpu_default_mode": "observe_only",
            "active_promoted": False,
            "cpu_plus_gpu_promoted": False,
            "defaults_unchanged": True,
            "cpu_slice_verified": bool(f3_verif.get("passed") and audits_ok and cleanup["cleanup_clean"]),
            "gpu_2x2_complete": bool(gpu_idle and "gpu_pattern" in wall_pooled),
            "superiority_claimed": False,
        },
    }
    tmp_sum = summary_path.with_suffix(".json.tmp")
    tmp_sum.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp_sum.replace(summary_path)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run RC2 node Q1 Quartz separation study.")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR_DEFAULT)
    parser.add_argument("--gpu-wait-s", type=float, default=GPU_IDLE_WAIT_S)
    args = parser.parse_args()
    summary = run_study(args.out_dir, gpu_wait_s=args.gpu_wait_s)
    print(
        json.dumps(
            {
                "node": summary["node"],
                "gpu_idle": summary["gpu_idle_gate"]["gate_passed"],
                "f3_passed": summary["f3_reverification"]["passed"],
                "audits_passed": summary["audits"]["all_integrity_and_leakage_audits_passed"],
                "wall_timing_status": summary["equal_wall_track"]["timing_validity_gate"]["status"],
                "wall_arms": {k: v["score_rate"] for k, v in summary["equal_wall_track"]["arms"].items()},
                "bridge_arms": {k: v["score_rate"] for k, v in summary["equal_sim_bridge_track"]["arms"].items()},
                "factorial_bytes": summary["factorial_jsonl_bytes"],
                "cleanup_clean": summary["cleanup"]["cleanup_clean"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
