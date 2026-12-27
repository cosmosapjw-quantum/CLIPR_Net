"""RC2 B1 common compute ledger, interval-union clock, and residual budget runner.

Implements all 14 Section 5 cost phases using monotonic ``time.perf_counter_ns()``
intervals and optional ``torch.cuda.Event`` timing (enabled strictly when
``nvidia-smi`` confirms CUDA is exclusive and idle). Overlapping CPU/GPU or
concurrent-stream ``[start, end]`` intervals are merged so overlapped wall time
is counted once and never double-counted.

Also provides :class:`ResidualBudgetRunner`, which permits only bounded
productive residual work (SGD replay updates or MCTS simulations with verified
nonzero work units) and detects:
- ``fake_wait`` (sleep, idle wall ratio, zero-work spin, or fake no-op update),
- ``missing_phase`` (omitted mandatory phase or unaccounted wall gap > tolerance),
- ``hard_deadline_overrun`` and ``stage_deadline_overrun``,
- timing-ratio gate violations (``median <= 1.05``, ``p90 <= 1.10``).

Violating runs are preserved and flagged ``time_unmatched_invalid_for_superiority``.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import numbers
import os
import platform
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from clipr_net import __version__ as clipr_version
from clipr_net import policies

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCK_RELPATH = "production/rc2/validation/L1/lock.json"
HISTORICAL_QUARTZ_SHA256 = "09b2386a8388a69db069e0b10e6330c91f0c245d798044881b6e0794c8640400"
INVALID_SUPERIORITY_STATUS = "time_unmatched_invalid_for_superiority"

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

SECTION5_PHASE_SET: frozenset[str] = frozenset(SECTION5_PHASES)

# Maps every canonical B1 phase name to the corresponding L1 lock.json
# ``section5_cost_phases_14`` keys (covering all 14/14 lock keys).
SECTION5_LOCK_PHASE_MAP: dict[str, tuple[str, ...]] = {
    "init_train": ("initialization",),
    "data_encode": ("encoding",),
    "propose_align": ("proposal_and_alignment",),
    "graph_attention": ("graph_and_restoration",),
    "interact_reconstruct": ("graph_and_restoration",),
    "backward_opt": ("cross_fit_and_backprop",),
    "iterative_refine": ("search",),
    "crossfit_stat": ("cross_fit_and_backprop",),
    "explore_random": ("search",),
    "external_controller": ("control",),
    "memory_cache": ("cache",),
    "device_transfer_sync": ("transfer_h2d_d2h", "synchronization"),
    "withdraw_switch_reentry": ("switching", "reactivation"),
    "feedback_eval": ("final_feedback_processing", "evaluation"),
}

ALLOWED_RESIDUAL_WORK_KINDS: frozenset[str] = frozenset({"sgd_replay_update", "mcts_sim"})
DISALLOWED_RESIDUAL_WORK_KINDS: frozenset[str] = frozenset({"sleep", "spin", "noop", "idle", "wait"})


def _is_finite_real(value: Any) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool) and math.isfinite(float(value))


def _nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer, got {value!r}")
    return int(value)


def _pos_finite_float(value: Any, name: str) -> float:
    if not _is_finite_real(value) or float(value) <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return float(value)


def _nonneg_finite_float(value: Any, name: str) -> float:
    if not _is_finite_real(value) or float(value) < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative, got {value!r}")
    return float(value)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def merge_intervals_ns(intervals: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or touching ``[start_ns, end_ns]`` intervals.

    Overlapped CPU/GPU or multi-stream spans are fused so elapsed wall time is
    counted once and never double-counted.
    """
    cleaned: list[tuple[int, int]] = []
    for item in intervals:
        if len(item) != 2:
            raise ValueError(f"interval must be a (start_ns, end_ns) pair, got {item!r}")
        start_raw, end_raw = item
        if isinstance(start_raw, bool) or isinstance(end_raw, bool):
            raise ValueError("interval endpoints must be integers")
        if not isinstance(start_raw, int) or not isinstance(end_raw, int):
            raise ValueError(f"interval endpoints must be integers, got {item!r}")
        if end_raw < start_raw:
            raise ValueError(f"interval end {end_raw} precedes start {start_raw}")
        if end_raw > start_raw:
            cleaned.append((start_raw, end_raw))
    if not cleaned:
        return []
    cleaned.sort()
    merged: list[tuple[int, int]] = [cleaned[0]]
    for start_ns, end_ns in cleaned[1:]:
        prev_start, prev_end = merged[-1]
        if start_ns <= prev_end:
            if end_ns > prev_end:
                merged[-1] = (prev_start, end_ns)
        else:
            merged.append((start_ns, end_ns))
    return merged


def uncovered_intervals_ns(
    window_start_ns: int,
    window_end_ns: int,
    covered_merged: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Return sub-intervals inside ``[window_start_ns, window_end_ns]`` not covered."""
    if window_end_ns <= window_start_ns:
        return []
    gaps: list[tuple[int, int]] = []
    cursor = window_start_ns
    for start_ns, end_ns in covered_merged:
        if end_ns <= cursor:
            continue
        if start_ns >= window_end_ns:
            break
        if start_ns > cursor:
            gaps.append((cursor, min(start_ns, window_end_ns)))
        if end_ns > cursor:
            cursor = end_ns
        if cursor >= window_end_ns:
            break
    if cursor < window_end_ns:
        gaps.append((cursor, window_end_ns))
    return gaps


def peak_rss_mib() -> float:
    """Process high-water RSS in MiB (0.0 if ``resource`` is unavailable)."""
    try:
        import resource
    except ImportError:
        return 0.0
    ru_maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_bytes = ru_maxrss if sys.platform == "darwin" else ru_maxrss * 1024
    return float(rss_bytes) / (1024.0 * 1024.0)


def peak_cuda_mib(device: Any = None) -> float:
    """PyTorch CUDA peak allocated memory in MiB (0.0 when CUDA is inactive)."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return 0.0
    cuda = getattr(torch_mod, "cuda", None)
    if cuda is None or not cuda.is_available() or not cuda.is_initialized():
        return 0.0
    return float(cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)


def _parse_int_field(raw: str) -> int | None:
    text = raw.strip()
    if not text or text.upper() in ("[N/A]", "N/A", "[NOT SUPPORTED]"):
        return None
    digits = text.split()[0]
    try:
        return int(float(digits))
    except ValueError:
        return None


def probe_cuda_exclusivity(
    *,
    max_idle_util_pct: int = 5,
    min_free_mib: int = 512,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    self_pid: int | None = None,
) -> dict[str, Any]:
    """Query ``nvidia-smi`` and return sanitized CUDA exclusivity status.

    Process names are stripped to basenames so no local filesystem paths leak
    into tracked validation records.
    """
    my_pid = os.getpid() if self_pid is None else int(self_pid)
    result: dict[str, Any] = {
        "checked": True,
        "nvidia_smi_available": False,
        "gpu_name": None,
        "memory_total_mib": None,
        "memory_used_mib": None,
        "memory_free_mib": None,
        "utilization_gpu_pct": None,
        "concurrent_apps": [],
        "concurrent_app_count": 0,
        "max_idle_util_pct": int(max_idle_util_pct),
        "min_free_mib": int(min_free_mib),
        "exclusive_idle": False,
        "reason": "nvidia_smi_not_run",
    }
    try:
        gpu_proc = runner(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if gpu_proc.returncode != 0 or not gpu_proc.stdout.strip():
            result["reason"] = f"nvidia_smi_gpu_query_failed_rc_{gpu_proc.returncode}"
            return result
        first_line = gpu_proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 5:
            result["reason"] = "nvidia_smi_gpu_query_malformed"
            return result
        result["nvidia_smi_available"] = True
        result["gpu_name"] = parts[0]
        result["memory_total_mib"] = _parse_int_field(parts[1])
        result["memory_used_mib"] = _parse_int_field(parts[2])
        result["memory_free_mib"] = _parse_int_field(parts[3])
        result["utilization_gpu_pct"] = _parse_int_field(parts[4])

        apps_proc = runner(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if apps_proc.returncode != 0:
            result["reason"] = f"nvidia_smi_apps_query_failed_rc_{apps_proc.returncode}"
            return result
        apps: list[dict[str, Any]] = []
        for raw_line in apps_proc.stdout.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            cols = [c.strip() for c in line.split(",")]
            if len(cols) < 3:
                continue
            pid = _parse_int_field(cols[0])
            if pid is None or pid == my_pid:
                continue
            proc_basename = Path(cols[1]).name if cols[1] else "unknown"
            used_mib = _parse_int_field(cols[2])
            apps.append(
                {
                    "pid": pid,
                    "process_basename": proc_basename,
                    "used_memory_mib": used_mib,
                }
            )
        result["concurrent_apps"] = apps
        result["concurrent_app_count"] = len(apps)
        util = result["utilization_gpu_pct"]
        free_mib = result["memory_free_mib"]
        reasons: list[str] = []
        if apps:
            reasons.append(f"concurrent_compute_apps:{len(apps)}")
        if util is None or util > max_idle_util_pct:
            reasons.append(f"gpu_util_pct:{util}>{max_idle_util_pct}")
        if free_mib is None or free_mib < min_free_mib:
            reasons.append(f"memory_free_mib:{free_mib}<{min_free_mib}")
        if reasons:
            result["exclusive_idle"] = False
            result["reason"] = ",".join(reasons)
        else:
            result["exclusive_idle"] = True
            result["reason"] = "exclusive_idle"
        return result
    except (OSError, subprocess.TimeoutExpired) as exc:
        result["reason"] = f"nvidia_smi_error:{type(exc).__name__}"
        return result


def compute_breakeven_deploys(
    calibration_ms: float,
    per_deploy_ms: float,
    baseline_per_deploy_ms: float | None,
    *,
    baseline_calibration_ms: float = 0.0,
) -> int | None:
    """Deploys needed for ``calibration_ms`` to pay back against a baseline.

    Returns ``0`` when startup overhead does not exceed baseline and per-deploy
    cost is no worse; returns ``None`` when baseline is missing or per-deploy
    savings are non-positive.
    """
    cal = _nonneg_finite_float(calibration_ms, "calibration_ms")
    per = _nonneg_finite_float(per_deploy_ms, "per_deploy_ms")
    base_cal = _nonneg_finite_float(baseline_calibration_ms, "baseline_calibration_ms")
    if baseline_per_deploy_ms is None:
        return None
    base_per = _nonneg_finite_float(baseline_per_deploy_ms, "baseline_per_deploy_ms")
    extra_cal = cal - base_cal
    saving = base_per - per
    if extra_cal <= 0.0:
        return 0 if saving >= 0.0 else None
    if saving <= 0.0:
        return None
    return int(math.ceil(extra_cal / saving))


def evaluate_timing_ratio_gate(
    arm_totals_ms: Mapping[str, Sequence[float]],
    *,
    median_max: float = 1.05,
    p90_max: float = 1.10,
    hard_misses: int = 0,
    stage_misses: int = 0,
) -> dict[str, Any]:
    """Evaluate L1 timing-ratio validity gate across balanced arms."""
    if len(arm_totals_ms) < 2:
        raise ValueError("timing-ratio gate requires at least two arms")
    _pos_finite_float(median_max, "median_max")
    _pos_finite_float(p90_max, "p90_max")
    hard_n = _nonneg_int(hard_misses, "hard_misses")
    stage_n = _nonneg_int(stage_misses, "stage_misses")

    sample_counts = {arm: len(vals) for arm, vals in arm_totals_ms.items()}
    if len(set(sample_counts.values())) != 1 or next(iter(sample_counts.values())) < 1:
        raise ValueError(f"all arms must have identical positive sample counts, got {sample_counts}")

    medians: dict[str, float] = {}
    p90s: dict[str, float] = {}
    for arm in sorted(arm_totals_ms):
        arr = np.asarray(arm_totals_ms[arm], dtype=np.float64)
        if not np.isfinite(arr).all() or float(arr.min()) <= 0.0:
            raise ValueError(f"arm {arm!r} has non-finite or non-positive timing values")
        q50, q90 = np.quantile(arr, [0.5, 0.9])
        medians[arm] = float(q50)
        p90s[arm] = float(q90)

    median_ratio = max(medians.values()) / min(medians.values())
    p90_ratio = max(p90s.values()) / min(p90s.values())
    reasons: list[str] = []
    if median_ratio > median_max:
        reasons.append(f"median_ratio:{median_ratio:.6f}>{median_max}")
    if p90_ratio > p90_max:
        reasons.append(f"p90_ratio:{p90_ratio:.6f}>{p90_max}")
    if hard_n > 0:
        reasons.append(f"hard_misses:{hard_n}>0")
    if stage_n > 0:
        reasons.append(f"stage_misses:{stage_n}>0")

    passed = len(reasons) == 0
    return {
        "passed": passed,
        "timing_ratio_violation": (median_ratio > median_max) or (p90_ratio > p90_max),
        "median_ratio": round(median_ratio, 6),
        "p90_ratio": round(p90_ratio, 6),
        "median_max": float(median_max),
        "p90_max": float(p90_max),
        "hard_misses": hard_n,
        "stage_misses": stage_n,
        "arm_medians_ms": {k: round(v, 6) for k, v in medians.items()},
        "arm_p90s_ms": {k: round(v, 6) for k, v in p90s.items()},
        "reasons": reasons,
        "status": "valid" if passed else INVALID_SUPERIORITY_STATUS,
        "eligible_for_superiority": passed,
    }


def collect_versions_and_defaults() -> dict[str, Any]:
    """Collect runtime library versions, QUARTZ_BIN digest, and defaults."""
    import scipy
    import torch

    cuda_available = bool(torch.cuda.is_available())
    gpu_name = str(torch.cuda.get_device_name(0)) if cuda_available else None
    cudnn_ver = int(torch.backends.cudnn.version()) if (cuda_available and torch.backends.cudnn.is_available()) else None

    qbin_env = os.environ.get("QUARTZ_BIN", "").strip()
    qbin_path = Path(qbin_env) if qbin_env else None
    if qbin_path is not None and qbin_path.is_file():
        actual_sha = sha256_file(qbin_path)
        q_info: dict[str, Any] = {
            "env_var": "QUARTZ_BIN",
            "present": True,
            "basename": qbin_path.name,
            "size_bytes": int(qbin_path.stat().st_size),
            "sha256": actual_sha,
            "historical_pilot_sha256": HISTORICAL_QUARTZ_SHA256,
            "matches_historical_pilot": actual_sha == HISTORICAL_QUARTZ_SHA256,
            "drift_detected": actual_sha != HISTORICAL_QUARTZ_SHA256,
        }
    else:
        q_info = {
            "env_var": "QUARTZ_BIN",
            "present": False,
            "basename": qbin_path.name if qbin_path else None,
            "sha256": None,
            "historical_pilot_sha256": HISTORICAL_QUARTZ_SHA256,
            "matches_historical_pilot": False,
            "drift_detected": True,
        }

    return {
        "python": platform.python_version(),
        "python_impl": platform.python_implementation(),
        "torch": str(torch.__version__),
        "numpy": str(np.__version__),
        "scipy": str(scipy.__version__),
        "cuda_available": cuda_available,
        "cuda_runtime": torch.version.cuda,
        "cudnn_version": cudnn_ver,
        "gpu_name": gpu_name,
        "clipr_version": str(clipr_version),
        "quartz_bin": q_info,
        "determinism_env_contract": {
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": os.environ.get("PYTEST_DISABLE_PLUGIN_AUTOLOAD"),
            "PYTHONDONTWRITEBYTECODE": os.environ.get("PYTHONDONTWRITEBYTECODE"),
        },
        "runtime_defaults": {
            "policies_default": str(policies.DEFAULT),
            "default_style": "mlp",
            "quartz_cpu_mode": "observe_only",
            "quartz_active": False,
            "quartz_cpu_plus_gpu": False,
        },
    }


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


@dataclass
class PhaseRecord:
    """Recorded interval and work metrics for a single Section 5 phase."""

    name: str
    stream: str
    start_ns: int
    end_ns: int
    cpu_ns: int
    gpu_event_ms: float
    rows: int
    work_units: int
    is_residual: bool
    is_productive: bool
    work_kind: str | None = None
    state_changed: bool | None = None
    failed: bool = False
    error_type: str | None = None


@dataclass
class _PhaseSpan:
    ledger: TotalComputeLedger
    name: str
    stream: str
    rows: int
    work_units: int
    is_residual: bool
    is_productive: bool
    work_kind: str | None
    use_cuda_event: bool
    cuda_stream: Any
    start_ns: int = 0
    cpu_start_ns: int = 0
    ev_start: Any = None
    ev_end: Any = None
    gpu_event_ms: float = 0.0
    state_changed: bool | None = None

    def set_work_units(self, value: int, *, state_changed: bool | None = None) -> None:
        self.work_units = _nonneg_int(value, "work_units")
        if state_changed is not None:
            self.state_changed = bool(state_changed)

    def __enter__(self) -> _PhaseSpan:
        self.cpu_start_ns = time.process_time_ns()
        self.start_ns = time.perf_counter_ns()
        if self.use_cuda_event:
            import torch

            self.ev_start = torch.cuda.Event(enable_timing=True)
            self.ev_end = torch.cuda.Event(enable_timing=True)
            if self.cuda_stream is not None:
                self.ev_start.record(self.cuda_stream)
            else:
                self.ev_start.record()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        end_ns = time.perf_counter_ns()
        cpu_end_ns = time.process_time_ns()
        gpu_ms = 0.0
        if self.use_cuda_event and self.ev_start is not None and self.ev_end is not None:
            if self.cuda_stream is not None:
                self.ev_end.record(self.cuda_stream)
                self.ev_end.synchronize()
            else:
                self.ev_end.record()
                self.ev_end.synchronize()
            gpu_ms = max(0.0, float(self.ev_start.elapsed_time(self.ev_end)))
            end_ns = max(end_ns, time.perf_counter_ns())
            cpu_end_ns = max(cpu_end_ns, time.process_time_ns())
        self.gpu_event_ms = gpu_ms
        self.ledger._append_record(
            PhaseRecord(
                name=self.name,
                stream=self.stream,
                start_ns=self.start_ns,
                end_ns=max(self.start_ns, end_ns),
                cpu_ns=max(0, cpu_end_ns - self.cpu_start_ns),
                gpu_event_ms=gpu_ms,
                rows=self.rows,
                work_units=self.work_units,
                is_residual=self.is_residual,
                is_productive=self.is_productive,
                work_kind=self.work_kind,
                state_changed=self.state_changed,
                failed=exc_type is not None,
                error_type=exc_type.__name__ if exc_type is not None else None,
            )
        )
        return False


class TotalComputeLedger:
    """Monotonic Section 5 ledger merging CPU/GPU intervals without double-counting."""

    def __init__(
        self,
        *,
        device: str = "cpu",
        budget_ms: float | None = None,
        stage_deadline_ms: float | None = None,
        gap_tolerance_ms: float = 2.0,
        sleep_wall_min_ms: float = 5.0,
        min_active_ratio: float = 0.25,
        mandatory_phases: Sequence[str] = SECTION5_PHASES,
        use_cuda_events: bool = False,
        require_exclusive_cuda: bool = True,
        cuda_exclusivity: dict[str, Any] | None = None,
        calibration_ms: float = 0.0,
        deploy_count: int = 1,
        clock_fn: Callable[[], int] = time.perf_counter_ns,
    ) -> None:
        if device != "cpu" and not device.startswith("cuda"):
            raise ValueError(f"unsupported device: {device!r}")
        for phase_name in mandatory_phases:
            if phase_name not in SECTION5_PHASE_SET:
                raise ValueError(f"unknown Section 5 phase: {phase_name!r}")
        if budget_ms is not None:
            _pos_finite_float(budget_ms, "budget_ms")
        if stage_deadline_ms is not None:
            _pos_finite_float(stage_deadline_ms, "stage_deadline_ms")
        self.device = device
        self.budget_ms = float(budget_ms) if budget_ms is not None else None
        self.stage_deadline_ms = float(stage_deadline_ms) if stage_deadline_ms is not None else None
        self.gap_tolerance_ms = _nonneg_finite_float(gap_tolerance_ms, "gap_tolerance_ms")
        self.sleep_wall_min_ms = _pos_finite_float(sleep_wall_min_ms, "sleep_wall_min_ms")
        self.min_active_ratio = _nonneg_finite_float(min_active_ratio, "min_active_ratio")
        self.mandatory_phases = tuple(mandatory_phases)
        self.calibration_ms = _nonneg_finite_float(calibration_ms, "calibration_ms")
        self.deploy_count = _nonneg_int(deploy_count, "deploy_count")
        if self.deploy_count < 1:
            raise ValueError("deploy_count must be >= 1")
        self._clock_fn = clock_fn

        self.cuda_exclusivity: dict[str, Any] | None = None
        self.use_cuda_events = False
        self.cuda_non_exclusive = False
        if use_cuda_events or device.startswith("cuda"):
            info = cuda_exclusivity if cuda_exclusivity is not None else probe_cuda_exclusivity()
            self.cuda_exclusivity = info
            if use_cuda_events:
                if not info.get("exclusive_idle", False):
                    self.cuda_non_exclusive = True
                    if require_exclusive_cuda:
                        raise RuntimeError(
                            f"refusing exclusive CUDA event metering: {info.get('reason')}"
                        )
                else:
                    self.use_cuda_events = True

        self.records: list[PhaseRecord] = []
        self.wall_start_iso_utc: str | None = None
        self.wall_end_iso_utc: str | None = None
        self.window_start_ns: int | None = None
        self.window_end_ns: int | None = None
        self.stage_end_ns: int | None = None
        self.failures: int = 0
        self.fake_wait_reasons: list[str] = []
        self._peak_cuda_mib: float = 0.0

    def start(self) -> TotalComputeLedger:
        """Mark the start of the audited monotonic wall window."""
        self.wall_start_iso_utc = _utc_now_iso()
        self.window_start_ns = self._clock_fn()
        return self

    def mark_stage_end(self) -> int:
        """Mark completion of the pre-evaluation/residual stage."""
        ts = self._clock_fn()
        self.stage_end_ns = ts
        return ts

    def stop(self) -> TotalComputeLedger:
        """Mark the end of the audited monotonic wall window."""
        self.window_end_ns = self._clock_fn()
        self.wall_end_iso_utc = _utc_now_iso()
        self._peak_cuda_mib = max(self._peak_cuda_mib, peak_cuda_mib())
        return self

    def record_fake_wait(self, reason: str) -> None:
        if reason and reason not in self.fake_wait_reasons:
            self.fake_wait_reasons.append(reason)

    def _append_record(self, rec: PhaseRecord) -> None:
        if rec.name not in SECTION5_PHASE_SET:
            raise ValueError(f"unknown Section 5 phase: {rec.name!r}")
        if rec.end_ns < rec.start_ns:
            raise ValueError("record end_ns precedes start_ns")
        if rec.failed:
            self.failures += 1
        self.records.append(rec)
        if self.device.startswith("cuda") or rec.stream.startswith("cuda"):
            self._peak_cuda_mib = max(self._peak_cuda_mib, peak_cuda_mib())

    def record_interval(
        self,
        name: str,
        start_ns: int,
        end_ns: int,
        *,
        stream: str = "cpu",
        cpu_ns: int = 0,
        gpu_event_ms: float = 0.0,
        rows: int = 0,
        work_units: int = 0,
        is_residual: bool = False,
        is_productive: bool = True,
        work_kind: str | None = None,
        state_changed: bool | None = None,
        failed: bool = False,
        error_type: str | None = None,
    ) -> PhaseRecord:
        """Explicitly append a measured monotonic interval (e.g. GPU stream or probe)."""
        if name not in SECTION5_PHASE_SET:
            raise ValueError(f"unknown Section 5 phase: {name!r}")
        if isinstance(start_ns, bool) or isinstance(end_ns, bool):
            raise ValueError("start_ns and end_ns must be integers")
        rec = PhaseRecord(
            name=name,
            stream=str(stream),
            start_ns=int(start_ns),
            end_ns=int(end_ns),
            cpu_ns=_nonneg_int(cpu_ns, "cpu_ns"),
            gpu_event_ms=_nonneg_finite_float(gpu_event_ms, "gpu_event_ms"),
            rows=_nonneg_int(rows, "rows"),
            work_units=_nonneg_int(work_units, "work_units"),
            is_residual=bool(is_residual),
            is_productive=bool(is_productive),
            work_kind=work_kind,
            state_changed=state_changed,
            failed=bool(failed),
            error_type=error_type,
        )
        self._append_record(rec)
        return rec

    def phase(
        self,
        name: str,
        *,
        stream: str = "cpu",
        rows: int = 0,
        work_units: int = 0,
        is_residual: bool = False,
        is_productive: bool = True,
        work_kind: str | None = None,
        cuda_stream: Any = None,
        enable_cuda_event: bool | None = None,
    ) -> _PhaseSpan:
        """Context manager charging a single Section 5 phase interval."""
        if name not in SECTION5_PHASE_SET:
            raise ValueError(f"unknown Section 5 phase: {name!r}")
        use_ev = self.use_cuda_events if enable_cuda_event is None else (bool(enable_cuda_event) and self.use_cuda_events)
        return _PhaseSpan(
            ledger=self,
            name=name,
            stream=str(stream),
            rows=_nonneg_int(rows, "rows"),
            work_units=_nonneg_int(work_units, "work_units"),
            is_residual=bool(is_residual),
            is_productive=bool(is_productive),
            work_kind=work_kind,
            use_cuda_event=use_ev,
            cuda_stream=cuda_stream,
        )

    def _detect_residual_fake_waits(self) -> list[str]:
        reasons = list(self.fake_wait_reasons)
        for rec in self.records:
            if not rec.is_residual:
                continue
            wall_ms = (rec.end_ns - rec.start_ns) / 1e6
            cpu_ms = rec.cpu_ns / 1e6
            if rec.work_kind in DISALLOWED_RESIDUAL_WORK_KINDS:
                tag = f"disallowed_residual_work_kind:{rec.work_kind}"
                if tag not in reasons:
                    reasons.append(tag)
            elif rec.work_kind is not None and rec.work_kind not in ALLOWED_RESIDUAL_WORK_KINDS:
                tag = f"unknown_residual_work_kind:{rec.work_kind}"
                if tag not in reasons:
                    reasons.append(tag)
            if not rec.is_productive or rec.work_units == 0:
                if wall_ms > 0.0:
                    tag = f"zero_work_residual_span:{rec.name}"
                    if tag not in reasons:
                        reasons.append(tag)
            if rec.state_changed is False:
                tag = f"unchanged_state_residual_span:{rec.name}"
                if tag not in reasons:
                    reasons.append(tag)
            if wall_ms >= self.sleep_wall_min_ms:
                active_ratio = (cpu_ms + rec.gpu_event_ms) / wall_ms
                if active_ratio < self.min_active_ratio:
                    tag = f"idle_sleep_low_active_ratio:{rec.name}:{active_ratio:.3f}"
                    if tag not in reasons:
                        reasons.append(tag)
        return reasons

    def summary(
        self,
        *,
        baseline_per_deploy_ms: float | None = None,
        baseline_calibration_ms: float = 0.0,
        timing_ratio_result: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Compute full Section 5 totals, union wall time, and detection flags."""
        all_intervals = [(r.start_ns, r.end_ns) for r in self.records]
        merged_all = merge_intervals_ns(all_intervals)
        raw_sum_ns = sum(max(0, r.end_ns - r.start_ns) for r in self.records)
        wall_union_ns = sum(e - s for s, e in merged_all)
        overlap_saved_ns = max(0, raw_sum_ns - wall_union_ns)

        gpu_intervals = [
            (r.start_ns, r.end_ns)
            for r in self.records
            if r.stream.startswith("cuda") or r.gpu_event_ms > 0.0
        ]
        merged_gpu = merge_intervals_ns(gpu_intervals)
        gpu_union_ms = sum(e - s for s, e in merged_gpu) / 1e6

        if self.window_start_ns is not None and self.window_end_ns is not None:
            win_start, win_end = self.window_start_ns, self.window_end_ns
        elif merged_all:
            win_start, win_end = merged_all[0][0], merged_all[-1][1]
        else:
            win_start, win_end = 0, 0
        total_span_ns = max(0, win_end - win_start)
        gaps_ns = uncovered_intervals_ns(win_start, win_end, merged_all)
        unaccounted_gap_ns = sum(e - s for s, e in gaps_ns)
        max_single_gap_ns = max((e - s for s, e in gaps_ns), default=0)

        phases_out: dict[str, dict[str, Any]] = {}
        seen_phases: set[str] = set()
        total_cpu_ns = 0
        total_gpu_event_ms = 0.0
        total_work_units = 0
        total_calls = 0

        for pname in SECTION5_PHASES:
            precs = [r for r in self.records if r.name == pname]
            if precs:
                seen_phases.add(pname)
            p_merged = merge_intervals_ns([(r.start_ns, r.end_ns) for r in precs])
            p_raw_ns = sum(max(0, r.end_ns - r.start_ns) for r in precs)
            p_union_ns = sum(e - s for s, e in p_merged)
            p_cpu_ns = sum(r.cpu_ns for r in precs)
            p_gpu_ms = sum(r.gpu_event_ms for r in precs)
            p_rows = sum(r.rows for r in precs)
            p_work = sum(r.work_units for r in precs)
            p_prod = sum(r.work_units for r in precs if r.is_productive)
            p_zero = sum(1 for r in precs if r.work_units == 0)
            total_cpu_ns += p_cpu_ns
            total_gpu_event_ms += p_gpu_ms
            total_work_units += p_prod
            total_calls += len(precs)
            phases_out[pname] = {
                "calls": len(precs),
                "wall_ms": round(p_raw_ns / 1e6, 6),
                "union_wall_ms": round(p_union_ns / 1e6, 6),
                "cpu_ms": round(p_cpu_ns / 1e6, 6),
                "gpu_event_ms": round(p_gpu_ms, 6),
                "rows": p_rows,
                "work_units": p_work,
                "productive_work_units": p_prod,
                "zero_work_calls": p_zero,
                "lock_phase_keys": list(SECTION5_LOCK_PHASE_MAP[pname]),
            }

        covered_lock_keys = sorted(
            {
                lock_key
                for pname in seen_phases
                for lock_key in SECTION5_LOCK_PHASE_MAP[pname]
            }
        )
        missing_phases = [p for p in self.mandatory_phases if p not in seen_phases]
        gap_violation = (unaccounted_gap_ns / 1e6) > self.gap_tolerance_ms
        missing_phase_flag = bool(missing_phases) or gap_violation

        fake_wait_reasons = self._detect_residual_fake_waits()
        fake_wait_flag = bool(fake_wait_reasons)

        hard_overrun = False
        if self.budget_ms is not None:
            budget_ns = round(self.budget_ms * 1e6)
            hard_overrun = total_span_ns > budget_ns or wall_union_ns > budget_ns

        stage_overrun = False
        stage_elapsed_ms: float | None = None
        if self.stage_end_ns is not None and self.window_start_ns is not None:
            stage_ns = max(0, self.stage_end_ns - self.window_start_ns)
            stage_elapsed_ms = stage_ns / 1e6
            if self.stage_deadline_ms is not None:
                stage_overrun = stage_ns > round(self.stage_deadline_ms * 1e6)

        ratio_violation = bool(timing_ratio_result and timing_ratio_result.get("timing_ratio_violation", False))

        reasons: list[str] = []
        if fake_wait_flag:
            reasons.extend(fake_wait_reasons)
        if missing_phases:
            reasons.append(f"omitted_phases:{','.join(missing_phases)}")
        if gap_violation:
            reasons.append(
                f"unaccounted_wall_gap_ms:{unaccounted_gap_ns / 1e6:.6f}>{self.gap_tolerance_ms}"
            )
        if stage_overrun:
            reasons.append(
                f"stage_deadline_overrun_ms:{stage_elapsed_ms:.6f}>{self.stage_deadline_ms}"
            )
        if hard_overrun:
            reasons.append(
                f"hard_deadline_overrun_ms:{max(total_span_ns, wall_union_ns) / 1e6:.6f}>{self.budget_ms}"
            )
        if ratio_violation and timing_ratio_result is not None:
            reasons.extend(timing_ratio_result.get("reasons", []))
        if self.cuda_non_exclusive:
            reasons.append("cuda_non_exclusive")

        detection_flags = {
            "fake_wait": fake_wait_flag,
            "missing_phase": missing_phase_flag,
            "hard_deadline_overrun": hard_overrun,
            "stage_deadline_overrun": stage_overrun,
            "timing_ratio_violation": ratio_violation,
            "cuda_non_exclusive": self.cuda_non_exclusive,
        }
        valid = not any(detection_flags.values())
        wall_union_ms = wall_union_ns / 1e6
        cpu_ms = total_cpu_ns / 1e6
        per_deploy_ms = wall_union_ms / float(self.deploy_count)
        breakeven = compute_breakeven_deploys(
            self.calibration_ms,
            per_deploy_ms,
            baseline_per_deploy_ms,
            baseline_calibration_ms=baseline_calibration_ms,
        )

        return {
            "device": self.device,
            "wall_start_iso_utc": self.wall_start_iso_utc,
            "wall_end_iso_utc": self.wall_end_iso_utc,
            "monotonic_start_ns": win_start,
            "monotonic_end_ns": win_end,
            "wall_union_ms": round(wall_union_ms, 6),
            "raw_interval_sum_ms": round(raw_sum_ns / 1e6, 6),
            "overlap_saved_ms": round(overlap_saved_ns / 1e6, 6),
            "total_span_ms": round(total_span_ns / 1e6, 6),
            "stage_elapsed_ms": round(stage_elapsed_ms, 6) if stage_elapsed_ms is not None else None,
            "budget_ms": self.budget_ms,
            "stage_deadline_ms": self.stage_deadline_ms,
            "gap_tolerance_ms": self.gap_tolerance_ms,
            "unaccounted_gap_ms": round(unaccounted_gap_ns / 1e6, 6),
            "max_single_gap_ms": round(max_single_gap_ns / 1e6, 6),
            "unaccounted_gap_count": len(gaps_ns),
            "cpu_ms": round(cpu_ms, 6),
            "gpu_event_ms": round(total_gpu_event_ms, 6),
            "gpu_union_ms": round(gpu_union_ms, 6),
            "cpu_to_wall_ratio": round(cpu_ms / wall_union_ms, 6) if wall_union_ms > 0.0 else 0.0,
            "peak_rss_mib": round(peak_rss_mib(), 4),
            "peak_cuda_mib": round(max(self._peak_cuda_mib, peak_cuda_mib()), 4),
            "calls": total_calls,
            "failures": self.failures,
            "productive_work_units": total_work_units,
            "calibration_ms": round(self.calibration_ms, 6),
            "deploy_count": self.deploy_count,
            "per_deploy_ms": round(per_deploy_ms, 6),
            "breakeven_deploys": breakeven,
            "phases": phases_out,
            "phase_count_seen": len(seen_phases),
            "phase_count_expected": len(self.mandatory_phases),
            "missing_phases": missing_phases,
            "section5_lock_phase_coverage": covered_lock_keys,
            "section5_lock_phase_count": len(covered_lock_keys),
            "cuda_exclusivity": self.cuda_exclusivity,
            "detection_flags": detection_flags,
            "reasons": reasons,
            "status": "valid" if valid else INVALID_SUPERIORITY_STATUS,
            "eligible_for_superiority": valid,
        }


@dataclass
class ResidualStepResult:
    """Return contract for a single residual-budget step callback."""

    work_units: int
    work_kind: str
    rows: int = 0
    state_changed: bool | None = None


@dataclass
class ResidualRunReport:
    """Summary of residual-budget execution."""

    steps: int
    productive_work_units: int
    fake_wait_detected: bool
    reasons: list[str] = field(default_factory=list)


class ResidualBudgetRunner:
    """Execute strictly productive residual work until a stage deadline.

    Permits only bounded ``sgd_replay_update`` or ``mcts_sim`` steps with
    nonzero verified work units. Detects sleep, zero-work spin, disallowed work
    kinds, and unchanged-state fake updates.
    """

    def __init__(
        self,
        ledger: TotalComputeLedger,
        *,
        work_kind: str = "sgd_replay_update",
        phase_name: str = "backward_opt",
        max_steps: int = 200_000,
        stream: str = "cpu",
    ) -> None:
        if phase_name not in SECTION5_PHASE_SET:
            raise ValueError(f"unknown phase_name: {phase_name!r}")
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        self.ledger = ledger
        self.work_kind = str(work_kind)
        self.phase_name = phase_name
        self.max_steps = int(max_steps)
        self.stream = str(stream)

    def run(
        self,
        step_fn: Callable[[int], ResidualStepResult],
        *,
        stage_deadline_ns: int,
        min_steps: int = 0,
        safety_margin_ns: int = 1_500_000,
        stop_on_fault: bool = True,
    ) -> ResidualRunReport:
        """Run ``step_fn(step_idx)`` while monotonic time < ``stage_deadline_ns``.

        Wraps the bounded residual loop inside one metered phase span so loop
        control overhead never creates cumulative unrecorded wall gaps, while
        still auditing every individual step for zero work, disallowed work
        kinds, unchanged state, and low CPU/GPU active ratio (sleep).
        """
        steps = 0
        productive = 0
        reasons: list[str] = []
        if self.work_kind in DISALLOWED_RESIDUAL_WORK_KINDS:
            msg = f"disallowed_residual_work_kind:{self.work_kind}"
            self.ledger.record_fake_wait(msg)
            reasons.append(msg)
        elif self.work_kind not in ALLOWED_RESIDUAL_WORK_KINDS:
            msg = f"unknown_residual_work_kind:{self.work_kind}"
            self.ledger.record_fake_wait(msg)
            reasons.append(msg)

        span = self.ledger.phase(
            self.phase_name,
            stream=self.stream,
            is_residual=True,
            is_productive=True,
            work_kind=self.work_kind,
        )
        total_rows = 0
        total_units = 0
        any_unchanged = False
        max_step_ns = 0
        seen_disallowed_kind = bool(reasons)
        margin_ns = _nonneg_int(safety_margin_ns, "safety_margin_ns")
        with span:
            while steps < self.max_steps:
                now_ns = self.ledger._clock_fn()
                guard_ns = max(margin_ns, max_step_ns * 2)
                if steps >= min_steps and now_ns + guard_ns >= stage_deadline_ns:
                    break
                step_wall_0 = time.perf_counter_ns()
                step_cpu_0 = time.process_time_ns()
                step_res = step_fn(steps)
                step_cpu_ns = max(0, time.process_time_ns() - step_cpu_0)
                step_wall_ns = max(0, time.perf_counter_ns() - step_wall_0)
                if step_wall_ns > max_step_ns:
                    max_step_ns = step_wall_ns
                if not isinstance(step_res, ResidualStepResult):
                    raise TypeError("step_fn must return ResidualStepResult")

                rows = _nonneg_int(step_res.rows, "rows")
                units = _nonneg_int(step_res.work_units, "work_units")
                total_rows += rows
                steps += 1

                step_faults: list[str] = []
                if step_res.work_kind in DISALLOWED_RESIDUAL_WORK_KINDS:
                    step_faults.append(f"disallowed_residual_work_kind:{step_res.work_kind}")
                    seen_disallowed_kind = True
                elif step_res.work_kind not in ALLOWED_RESIDUAL_WORK_KINDS:
                    step_faults.append(f"unknown_residual_work_kind:{step_res.work_kind}")
                    seen_disallowed_kind = True
                if units == 0 and step_wall_ns > 0:
                    step_faults.append(f"zero_work_residual_step:{self.phase_name}")
                if step_res.state_changed is False:
                    any_unchanged = True
                    step_faults.append(f"unchanged_state_residual_step:{self.phase_name}")
                step_wall_ms = step_wall_ns / 1e6
                if step_wall_ms >= self.ledger.sleep_wall_min_ms and not self.stream.startswith("cuda"):
                    active_ratio = (step_cpu_ns / 1e6) / step_wall_ms
                    if active_ratio < self.ledger.min_active_ratio:
                        step_faults.append(
                            f"idle_sleep_low_active_ratio:{self.phase_name}:{active_ratio:.3f}"
                        )

                if step_faults:
                    for tag in step_faults:
                        self.ledger.record_fake_wait(tag)
                        if tag not in reasons:
                            reasons.append(tag)
                    if stop_on_fault:
                        break
                else:
                    total_units += units
                    productive += units

            span.rows = total_rows
            span.set_work_units(
                total_units,
                state_changed=False if any_unchanged else (True if total_units > 0 else None),
            )
            span.is_productive = (
                total_units > 0 and not seen_disallowed_kind and not any_unchanged and not reasons
            )

        for tag in self.ledger._detect_residual_fake_waits():
            if tag not in reasons:
                reasons.append(tag)
        return ResidualRunReport(
            steps=steps,
            productive_work_units=productive,
            fake_wait_detected=bool(reasons),
            reasons=reasons,
        )
