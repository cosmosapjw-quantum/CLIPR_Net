"""Research-only J05 equal-compute and equal-wall-time benchmark suite.

Implements all 14 J05 comparison arms with both A2 reinvestment variants
separated (15 arms total per RQ-21), meters all 19 required cost phases across
three strictly separated ledgers (``cpu_ms``, ``gpu_event_ms``, ``wall_ms``)
with zero overlap double counting, enforces A6 vs A7 simultaneous execution and
reporting (RQ-22), runs outcome-blind bisection equal-compute calibration on
pilot seeds followed by locked confirmation checks (canceling efficiency
verdicts to cost curves only if any arm fails vector matching), runs a
separate equal-wall-time design under shared observation opportunities and
deadline, and runs a compact CUDA calibration slice with ``EventMeter`` from
``clipr_net.cost``.

Nothing in the default ``direct``/``mlp`` path imports or enables this module.
Run CUDA calibration with ``CUBLAS_WORKSPACE_CONFIG=:4096:8``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from clipr_net import joint, policies, reentry
from clipr_net.cost import EventMeter, calibrate_overhead
from clipr_net.decision import ARMS, BASE, BITS, CUBE, N, action, advantage, proposal, recover
from clipr_net.model import CliprBoard
from clipr_net.policies import Policy, requests
from clipr_net.reuse import Bank, conditional
from clipr_net.world import T, X, block, world
from studies.joint import screen as jscreen

J05_SEED_ROOTS: dict[str, int] = {
    "dev": 117430601,
    "confirm": 117430609,
    "theory": 117430619,
}
_J05_SCOPE_TAG = 1105
_SPLIT_CODES = {"dev": 1, "confirm": 2, "theory": 3}

FIXED_THRESHOLD = 0.237447176  # 0.10 + sqrt(ln(126) / (2 * 128))
DEFAULT_STEPS = 12
DEFAULT_BLOCKS = 12
DEFAULT_DEADLINE_MS = 120.0
CUDA_DEFAULT_BLOCKS = 4
TOL_MED = 0.05
TOL_Q90 = 0.10
TOL_RELAXED = 0.10
UNARY_MASK_INDICES = tuple(i for i in range(1, 64) if (i & (i - 1)) == 0)
UNARY_CHARS = 1.0 - 2.0 * ((BITS[list(UNARY_MASK_INDICES)] @ BITS.T) & 1)

PHASE_NAMES: tuple[str, ...] = (
    "encoding",
    "candidate_construction",
    "relation_screening",
    "graph_construction",
    "routing",
    "attention",
    "interaction",
    "reconstruction",
    "cross_fitting",
    "training_backward",
    "memory_maintenance",
    "revalidation",
    "switching",
    "controller",
    "cpu_gpu_transfer",
    "kernel_launch",
    "synchronization",
    "deadline_overrun",
    "fallback",
)

PHASE_META: tuple[dict[str, str], ...] = (
    {"phase": "encoding", "primary_ledger": "cpu_ms", "event_kind": "compute"},
    {"phase": "candidate_construction", "primary_ledger": "cpu_ms", "event_kind": "cpu"},
    {"phase": "relation_screening", "primary_ledger": "cpu_ms", "event_kind": "cpu"},
    {"phase": "graph_construction", "primary_ledger": "cpu_ms", "event_kind": "cpu"},
    {"phase": "routing", "primary_ledger": "gpu_event_ms", "event_kind": "compute"},
    {"phase": "attention", "primary_ledger": "gpu_event_ms", "event_kind": "compute"},
    {"phase": "interaction", "primary_ledger": "gpu_event_ms", "event_kind": "compute"},
    {"phase": "reconstruction", "primary_ledger": "cpu_ms", "event_kind": "cpu"},
    {"phase": "cross_fitting", "primary_ledger": "cpu_ms", "event_kind": "cpu"},
    {"phase": "training_backward", "primary_ledger": "gpu_event_ms", "event_kind": "compute"},
    {"phase": "memory_maintenance", "primary_ledger": "cpu_ms", "event_kind": "cpu"},
    {"phase": "revalidation", "primary_ledger": "cpu_ms", "event_kind": "cpu"},
    {"phase": "switching", "primary_ledger": "cpu_ms", "event_kind": "cpu"},
    {"phase": "controller", "primary_ledger": "cpu_ms", "event_kind": "cpu"},
    {"phase": "cpu_gpu_transfer", "primary_ledger": "wall_ms", "event_kind": "transfer_h2d"},
    {"phase": "kernel_launch", "primary_ledger": "cpu_ms", "event_kind": "overhead"},
    {"phase": "synchronization", "primary_ledger": "wall_ms", "event_kind": "overhead"},
    {"phase": "deadline_overrun", "primary_ledger": "wall_ms", "event_kind": "cpu"},
    {"phase": "fallback", "primary_ledger": "wall_ms", "event_kind": "cpu"},
)
PHASE_KIND_MAP = {row["phase"]: row["event_kind"] for row in PHASE_META}

ARMS_SPEC: tuple[dict[str, Any], ...] = (
    {
        "arm": "direct_mlp",
        "code": "A1",
        "definition": "Registered CliprBoard('mlp', steps=12) direct table baseline",
        "knob": "none",
        "adjustable": False,
    },
    {
        "arm": "direct_reinvest_steps",
        "code": "A2a",
        "definition": "Direct MLP reinvesting compute via increased training steps (RQ-21)",
        "knob": "steps",
        "adjustable": True,
    },
    {
        "arm": "direct_reinvest_earlystop",
        "code": "A2b",
        "definition": "Direct MLP reinvesting compute with chronological validation early stopping (RQ-21)",
        "knob": "max_steps",
        "adjustable": True,
    },
    {
        "arm": "cheap_proxy",
        "code": "A3",
        "definition": "Screening proxy table applied without paid reconstruction",
        "knob": "steps",
        "adjustable": True,
    },
    {
        "arm": "best_unary",
        "code": "A4",
        "definition": "One-character Walsh sketch (W1) plus main-effect logistic plug-in (U)",
        "knob": "logistic_steps",
        "adjustable": True,
    },
    {
        "arm": "fixed_threshold",
        "code": "A5",
        "definition": "Fixed threshold 0.237447176 replacing sequential testing plus reconstruction",
        "knob": "steps",
        "adjustable": True,
    },
    {
        "arm": "random_same_contexts",
        "code": "A6",
        "definition": "Random contexts matching gate requested context count; pay per touched distinct key (RQ-22)",
        "knob": "steps",
        "adjustable": True,
    },
    {
        "arm": "random_same_unique_keys",
        "code": "A7",
        "definition": "Random unique candidate keys matching gate unique key count; expose all matching contexts (RQ-22)",
        "knob": "steps",
        "adjustable": True,
    },
    {
        "arm": "always_reconstruct",
        "code": "A8",
        "definition": "Unconditional reconstruction of proposed mask every block without gate",
        "knob": "steps",
        "adjustable": True,
    },
    {
        "arm": "fresh",
        "code": "A9",
        "definition": "Paid reconstruction per requested key every block with no reuse cache",
        "knob": "steps",
        "adjustable": True,
    },
    {
        "arm": "reuse",
        "code": "A10",
        "definition": "Reuse within estimated geometric lifetime with no post-withdrawal re-licensing",
        "knob": "steps",
        "adjustable": True,
    },
    {
        "arm": "cross_fitted_predictor",
        "code": "A11",
        "definition": "Chronological two-fold cross-fitting (TOCF) gating recovery vs direct",
        "knob": "steps",
        "adjustable": True,
    },
    {
        "arm": "guard",
        "code": "A12",
        "definition": "Archived reuse plus delayed probe contrast withdrawal to direct",
        "knob": "steps",
        "adjustable": True,
    },
    {
        "arm": "joint_discovery",
        "code": "A13",
        "definition": "J02 bundle screening plus J03 chronological exact binomial test and reconstruction (no withdrawal)",
        "knob": "none",
        "adjustable": False,
    },
    {
        "arm": "joint_discovery_reentry",
        "code": "A14",
        "definition": "A13 plus J04 LeaseStateMachine audit, K2 key, withdrawal, and D1 reentry",
        "knob": "none",
        "adjustable": False,
    },
)
ARM_NAMES: tuple[str, ...] = tuple(spec["arm"] for spec in ARMS_SPEC)
ARM_BY_NAME: dict[str, dict[str, Any]] = {spec["arm"]: spec for spec in ARMS_SPEC}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_seed_entry(eid: str, split: str, idx: int, stream_seed: int, consumer_sha: str) -> dict[str, Any]:
    return {
        "id": eid,
        "split": split,
        "entropy": [J05_SEED_ROOTS[split], _J05_SCOPE_TAG, idx, _SPLIT_CODES[split], 1],
        "stream_seed": int(stream_seed),
        "spawn_key": [],
        "consumer": "studies/joint/bench.py",
        "consumer_sha256": consumer_sha,
    }


def build_j05_seed_registry(consumer_sha: str | None = None) -> dict[str, Any]:
    """Build explicit disjoint 5-word SeedSequence registry for J05."""
    sha = _sha256_file(Path(__file__).resolve()) if consumer_sha is None else consumer_sha
    entries = []
    # Pilot (dev) seeds for outcome-blind bisection calibration and cost curves.
    for idx in range(1, 5):
        entries.append(_make_seed_entry(f"J05-dev-pilot-{idx}", "dev", idx, 11051000 + idx, sha))
    # Locked confirmation seeds for equal-compute and equal-wall-time comparisons.
    for idx in range(1, 7):
        entries.append(_make_seed_entry(f"J05-confirm-main-{idx}", "confirm", idx, 11052000 + idx, sha))
    # Compact CUDA calibration seeds (disjoint indices under confirm/dev).
    for idx in range(1, 3):
        entries.append(_make_seed_entry(f"J05-dev-cuda-pilot-{idx}", "dev", 10 + idx, 11051100 + idx, sha))
    for idx in range(1, 4):
        entries.append(_make_seed_entry(f"J05-confirm-cuda-{idx}", "confirm", 10 + idx, 11052100 + idx, sha))
    # Theory / unit-check singleton.
    entries.append(_make_seed_entry("J05-theory-audit-1", "theory", 1, 11053001, sha))
    return {
        "format": "clipr-seed-registration/1",
        "numpy_version": np.__version__,
        "bit_generator": "PCG64",
        "root_seeds": dict(J05_SEED_ROOTS),
        "scope_tag": _J05_SCOPE_TAG,
        "derivation_rule": "explicit_5word_entropy_[root,1105,idx,split_code,1]",
        "entries": entries,
    }


def verify_j05_seeds_disjoint(
    registry: dict[str, Any],
    *,
    prior_json_paths: tuple[Path, ...] = (),
) -> dict[str, Any]:
    """Verify J05 seeds are unique internally and disjoint from J01-J04 and v1.0.0 exclusions."""
    entries = registry["entries"]
    entropies = [tuple(e["entropy"]) for e in entries]
    stream_seeds = [int(e["stream_seed"]) for e in entries]
    if len(set(entropies)) != len(entropies):
        raise ValueError("duplicate entropy tuples in J05 seed registry")
    if len(set(stream_seeds)) != len(stream_seeds):
        raise ValueError("duplicate stream seeds in J05 seed registry")

    prior_entropies: set[tuple[int, ...]] = set()
    excluded_values: set[int] = set()
    excluded_ranges: list[tuple[int, int]] = []
    prior_roots: set[int] = set()
    for p in prior_json_paths:
        if not p.is_file():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        sr = data.get("seed_registry", {})
        for e in sr.get("entries", []):
            ent = tuple(int(v) for v in e["entropy"])
            prior_entropies.add(ent)
            prior_roots.add(ent[0])
        for item in sr.get("excluded_ranges", []):
            if "values" in item:
                excluded_values.update(int(v) for v in item["values"])
            elif "start" in item and "end" in item:
                excluded_ranges.append((int(item["start"]), int(item["end"])))

    overlap_ent = set(entropies) & prior_entropies
    overlap_roots = set(J05_SEED_ROOTS.values()) & prior_roots
    colliding_seeds = []
    for s in stream_seeds:
        if s in excluded_values or any(lo <= s <= hi for lo, hi in excluded_ranges):
            colliding_seeds.append(s)
    if overlap_ent or overlap_roots or colliding_seeds:
        raise ValueError(
            f"seed collision detected: ent={overlap_ent}, roots={overlap_roots}, seeds={colliding_seeds}"
        )
    return {
        "ok": True,
        "n_entries": len(entries),
        "n_distinct_pools": len(set(entropies)),
        "checked_prior_files": len([p for p in prior_json_paths if p.is_file()]),
        "root_overlap": 0,
        "entropy_overlap": 0,
        "excluded_seed_collision": 0,
    }


def _stream_kind_for_seed(idx: int) -> str:
    return ("mixed", "mux", "reverse")[idx % 3]


@contextmanager
def _deterministic_cuda(enabled: bool):
    if not enabled:
        yield
        return
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_cudnn_det = torch.backends.cudnn.deterministic
    prev_cudnn_bench = torch.backends.cudnn.benchmark
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(prev_det)
        torch.backends.cudnn.deterministic = prev_cudnn_det
        torch.backends.cudnn.benchmark = prev_cudnn_bench


class _PhaseSpan:
    __slots__ = ("ledger", "name", "t0", "c0", "child_wall", "child_cpu", "em_span")

    def __init__(self, ledger: "PhaseLedger", name: str, rows: int, kind: str | None):
        self.ledger = ledger
        self.name = name
        self.t0 = 0
        self.c0 = 0
        self.child_wall = 0
        self.child_cpu = 0
        self.em_span = None
        if ledger.event_meter is not None and name not in ("synchronization",):
            ekind = PHASE_KIND_MAP[name] if kind is None else kind
            self.em_span = ledger.event_meter.phase(name, rows=rows, kind=ekind)

    def __enter__(self) -> "_PhaseSpan":
        if self.em_span is not None:
            self.em_span.__enter__()
        self.ledger._stack.append(self)
        self.t0 = time.perf_counter_ns()
        self.c0 = time.thread_time_ns()
        return self

    def __exit__(self, *exc: Any) -> bool:
        c_elapsed = max(0, time.thread_time_ns() - self.c0)
        t_elapsed = max(0, time.perf_counter_ns() - self.t0)
        self.ledger._stack.pop()
        if self.ledger._stack:
            self.ledger._stack[-1].child_wall += t_elapsed
            self.ledger._stack[-1].child_cpu += c_elapsed
        excl_wall = max(0, t_elapsed - self.child_wall)
        excl_cpu = max(0, c_elapsed - self.child_cpu)
        self.ledger.wall_ns[self.name] += excl_wall
        self.ledger.cpu_ns[self.name] += excl_cpu
        self.ledger.calls[self.name] += 1
        if self.em_span is not None:
            self.em_span.__exit__(*exc)
        return False


class PhaseLedger:
    """Exclusive innermost-phase ledger across all 19 J05 phases.

    Maintains three strictly separated ledgers (``cpu_ms`` via thread clock,
    ``gpu_event_ms`` via ``EventMeter``, and ``wall_ms`` via monotonic wall
    clock). Never sums across ledgers and guarantees exclusive phase sums do
    not exceed the enclosing outer clocks.
    """

    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self.is_cuda = device.startswith("cuda")
        self.event_meter = (
            EventMeter(device=device, sync_top_level_entry=True) if self.is_cuda else None
        )
        self.wall_ns: dict[str, int] = {p: 0 for p in PHASE_NAMES}
        self.cpu_ns: dict[str, int] = {p: 0 for p in PHASE_NAMES}
        self.calls: dict[str, int] = {p: 0 for p in PHASE_NAMES}
        self._stack: list[_PhaseSpan] = []

    def phase(self, name: str, rows: int = 0, *, kind: str | None = None) -> _PhaseSpan:
        if name not in self.wall_ns:
            raise ValueError(f"unknown phase {name!r}")
        return _PhaseSpan(self, name, rows, kind)

    def add_launch_marker(self, ns: int) -> None:
        """Record non-overlapping host kernel launch overhead if measured standalone."""
        self.wall_ns["kernel_launch"] += max(0, int(ns))

    def finalize(self, outer_wall_ns: int, outer_cpu_ns: int) -> dict[str, Any]:
        if self._stack:
            raise RuntimeError("PhaseLedger finalized with open span")
        outer_wall_ms = max(0, int(outer_wall_ns)) / 1e6
        outer_cpu_ms = max(0, int(outer_cpu_ns)) / 1e6

        phases_wall = {p: self.wall_ns[p] / 1e6 for p in PHASE_NAMES}
        phases_cpu = {p: self.cpu_ns[p] / 1e6 for p in PHASE_NAMES}
        phases_gpu = {p: 0.0 for p in PHASE_NAMES}
        cuda_breakdown: dict[str, float] = {}

        if self.event_meter is not None:
            em_sum = self.event_meter.summary()
            em_tot = self.event_meter.equal_compute_totals()
            for p in PHASE_NAMES:
                rec = em_sum.get(p)
                if rec is None:
                    continue
                phases_gpu[p] = max(0.0, float(rec["excl_gpu_event_ms"]))
            sync_entry_ms = max(0.0, float(em_tot["sync_entry_ms"]))
            sync_exit_ms = max(0.0, float(em_tot["sync_exit_ms"]))
            cpu_sync_spin_ms = max(0.0, float(em_tot["cpu_sync_spin_ms"]))
            # Route EventMeter sync wait exclusively into synchronization; do not double count.
            phases_wall["synchronization"] += sync_entry_ms + sync_exit_ms
            phases_cpu["synchronization"] += cpu_sync_spin_ms
            # Subtract any sync wait already enclosed inside top-level CPU/wall spans
            # so sum(phases_wall) <= outer_wall_ms and sum(phases_cpu) <= outer_cpu_ms.
            non_sync_wall = sum(phases_wall[p] for p in PHASE_NAMES if p != "synchronization")
            if non_sync_wall + phases_wall["synchronization"] > outer_wall_ms:
                excess = non_sync_wall + phases_wall["synchronization"] - outer_wall_ms
                phases_wall["synchronization"] = max(0.0, phases_wall["synchronization"] - excess)
            non_sync_cpu = sum(phases_cpu[p] for p in PHASE_NAMES if p != "synchronization")
            if non_sync_cpu + phases_cpu["synchronization"] > outer_cpu_ms:
                excess = non_sync_cpu + phases_cpu["synchronization"] - outer_cpu_ms
                phases_cpu["synchronization"] = max(0.0, phases_cpu["synchronization"] - excess)
            cuda_breakdown = {
                "compute_gpu_ms": float(em_tot["compute_gpu_ms"]),
                "transfer_h2d_gpu_ms": float(em_tot["transfer_h2d_gpu_ms"]),
                "transfer_d2h_gpu_ms": float(em_tot["transfer_d2h_gpu_ms"]),
                "cpu_submit_ms": float(em_tot["cpu_submit_ms"]),
                "cpu_sync_spin_ms": cpu_sync_spin_ms,
                "sync_entry_ms": sync_entry_ms,
                "sync_exit_ms": sync_exit_ms,
                "event_total_excl_wall_ms": float(em_tot["total_excl_wall_ms"]),
            }

        sum_wall = sum(phases_wall.values())
        sum_cpu = sum(phases_cpu.values())
        sum_gpu = sum(phases_gpu.values())
        # Clamp tiny floating-point rounding only (never hide real double counting).
        if sum_wall > outer_wall_ms and sum_wall - outer_wall_ms > 1e-3:
            raise AssertionError(f"wall double count: {sum_wall:.6f} > {outer_wall_ms:.6f}")
        if sum_cpu > outer_cpu_ms and sum_cpu - outer_cpu_ms > 1e-3:
            raise AssertionError(f"cpu double count: {sum_cpu:.6f} > {outer_cpu_ms:.6f}")
        sum_wall = min(sum_wall, outer_wall_ms)
        sum_cpu = min(sum_cpu, outer_cpu_ms)
        outer_gpu_ms = sum_gpu

        return {
            "outer_wall_ms": outer_wall_ms,
            "outer_cpu_ms": outer_cpu_ms,
            "outer_gpu_event_ms": outer_gpu_ms,
            "sum_excl_wall_ms": sum_wall,
            "sum_excl_cpu_ms": sum_cpu,
            "sum_excl_gpu_event_ms": sum_gpu,
            "unmetered_wall_ms": max(0.0, outer_wall_ms - sum_wall),
            "unmetered_cpu_ms": max(0.0, outer_cpu_ms - sum_cpu),
            "phases": {
                p: {
                    "wall_ms": phases_wall[p],
                    "cpu_ms": phases_cpu[p],
                    "gpu_event_ms": phases_gpu[p],
                    "calls": int(self.calls[p]),
                }
                for p in PHASE_NAMES
            },
            "cuda_breakdown": cuda_breakdown,
        }


def _fit_mlp(
    x: np.ndarray,
    y: np.ndarray,
    grid_dev: torch.Tensor,
    device: torch.device,
    key: int,
    steps: int,
    ledger: PhaseLedger | None,
    *,
    early_stop: bool = False,
    patience: int = 3,
) -> tuple[np.ndarray, int, bool]:
    """Train CliprBoard('mlp') on CPU or CUDA with exact phase metering."""
    torch.manual_seed(key)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(key)
    net = CliprBoard(1, 2, 3, 4, "mlp").to(device)
    opt = torch.optim.Adam(net.parameters(), lr=0.012, foreach=(device.type == "cpu"))

    def _transfer_inputs(xa: np.ndarray, ya: np.ndarray):
        idx_cpu = torch.from_numpy(xa.copy())
        lbl_cpu = torch.from_numpy(ya.astype("float32"))
        if device.type == "cuda":
            if ledger is not None:
                with ledger.phase("cpu_gpu_transfer", rows=int(xa.size), kind="transfer_h2d"):
                    idx_t = idx_cpu.to(device, non_blocking=False)
                    lbl_t = lbl_cpu.to(device, non_blocking=False)
            else:
                idx_t = idx_cpu.to(device)
                lbl_t = lbl_cpu.to(device)
            return idx_t, lbl_t
        return idx_cpu, lbl_cpu

    if early_stop and x.shape[1] >= 4:
        tr_idx, va_idx = joint.chronological_two_fold_split(x.shape[1], mode="prefix_only")
        idx_tr, lbl_tr = _transfer_inputs(x[:, tr_idx], y[:, tr_idx])
        idx_va, lbl_va = _transfer_inputs(x[:, va_idx], y[:, va_idx])
    else:
        idx_tr, lbl_tr = _transfer_inputs(x, y)
        idx_va = lbl_va = None

    best_val = float("inf")
    bad = 0
    stopped = False
    done_steps = 0
    steps = max(1, int(steps))

    def _train_loop() -> None:
        nonlocal best_val, bad, stopped, done_steps
        for k in range(steps):
            logits = net(grid_dev)
            loss = F.binary_cross_entropy_with_logits(logits.T.gather(1, idx_tr), lbl_tr)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            done_steps = k + 1
            if idx_va is not None and (k + 1) >= 4 and (k + 1) % 2 == 0:
                with torch.no_grad():
                    vlogits = net(grid_dev)
                    vloss = float(
                        F.binary_cross_entropy_with_logits(vlogits.T.gather(1, idx_va), lbl_va).item()
                    )
                if vloss < best_val - 1e-4:
                    best_val = vloss
                    bad = 0
                else:
                    bad += 1
                    if bad >= patience:
                        stopped = True
                        break

    if ledger is not None:
        with ledger.phase("training_backward", rows=int(x.size) * steps, kind="compute"):
            _train_loop()
    else:
        _train_loop()

    def _eval_scores() -> torch.Tensor:
        with torch.no_grad():
            return net(grid_dev).sigmoid().T

    if ledger is not None:
        with ledger.phase("encoding", rows=N, kind="compute"):
            scores_t = _eval_scores()
        if device.type == "cuda":
            with ledger.phase("cpu_gpu_transfer", rows=N * ARMS, kind="transfer_d2h"):
                scores = scores_t.detach().cpu().numpy().astype(np.float64)
        else:
            scores = scores_t.detach().numpy().astype(np.float64)
    else:
        scores_t = _eval_scores()
        scores = scores_t.detach().cpu().numpy().astype(np.float64)
    return scores, done_steps, stopped


def _fit_unary_plugin(
    x: np.ndarray,
    y: np.ndarray,
    device: torch.device,
    steps: int,
    ledger: PhaseLedger | None,
) -> np.ndarray:
    """W1 one-character Walsh sketch plus U main-effect logistic plug-in."""
    n = x.shape[1]
    if ledger is not None:
        with ledger.phase("candidate_construction", rows=int(x.size)):
            hist = np.bincount(
                (x + N * np.arange(ARMS)[:, None]).ravel(),
                weights=(y - 0.5).ravel(),
                minlength=ARMS * N,
            ).reshape(ARMS, N)
            coeffs = hist @ UNARY_CHARS.T / n
            k = np.abs(coeffs).argmax(axis=1)
            beta = coeffs[np.arange(ARMS), k]
            w1_scores = 0.5 + beta[:, None] * UNARY_CHARS[k]
    else:
        hist = np.bincount(
            (x + N * np.arange(ARMS)[:, None]).ravel(),
            weights=(y - 0.5).ravel(),
            minlength=ARMS * N,
        ).reshape(ARMS, N)
        coeffs = hist @ UNARY_CHARS.T / n
        k = np.abs(coeffs).argmax(axis=1)
        beta = coeffs[np.arange(ARMS), k]
        w1_scores = 0.5 + beta[:, None] * UNARY_CHARS[k]

    # Main-effect logistic plug-in (6 unary features per arm, no higher-order terms).
    x_feat_np = X.astype(np.float32)
    idx_np = x.copy()
    lbl_np = y.astype(np.float32)
    steps = max(1, int(steps))
    if device.type == "cuda" and ledger is not None:
        with ledger.phase("cpu_gpu_transfer", rows=int(x.size), kind="transfer_h2d"):
            xf = torch.from_numpy(x_feat_np).to(device)
            idx_t = torch.from_numpy(idx_np).to(device)
            lbl_t = torch.from_numpy(lbl_np).to(device)
    else:
        xf = torch.from_numpy(x_feat_np).to(device)
        idx_t = torch.from_numpy(idx_np).to(device)
        lbl_t = torch.from_numpy(lbl_np).to(device)
    weight = torch.zeros((ARMS, 6), device=device, requires_grad=True)
    bias = torch.zeros((ARMS, 1), device=device, requires_grad=True)
    opt = torch.optim.SGD([weight, bias], lr=0.25)

    def _fit_loop() -> None:
        for _ in range(steps):
            logits = (weight @ xf.T) + bias
            loss = F.binary_cross_entropy_with_logits(logits.gather(1, idx_t), lbl_t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    if ledger is not None:
        with ledger.phase("training_backward", rows=int(x.size) * steps, kind="compute"):
            _fit_loop()
        with torch.no_grad():
            lin_t = ((weight @ xf.T) + bias).sigmoid()
        if device.type == "cuda":
            with ledger.phase("cpu_gpu_transfer", rows=N * ARMS, kind="transfer_d2h"):
                lin_scores = lin_t.cpu().numpy().astype(np.float64)
        else:
            lin_scores = lin_t.numpy().astype(np.float64)
    else:
        _fit_loop()
        with torch.no_grad():
            lin_scores = ((weight @ xf.T) + bias).sigmoid().cpu().numpy().astype(np.float64)
    return 0.5 * (w1_scores + lin_scores)


def _tensor_route_interact(
    scores: np.ndarray,
    weights_np: np.ndarray,
    device: torch.device,
    ledger: PhaseLedger | None,
) -> None:
    """Execute explicit lightweight routing/attention/interaction ops for metering."""
    if device.type == "cuda" and ledger is not None:
        with ledger.phase("cpu_gpu_transfer", rows=N * ARMS, kind="transfer_h2d"):
            st = torch.from_numpy(scores.astype(np.float32)).to(device)
            wt = torch.from_numpy(weights_np.astype(np.float32)).to(device)
    else:
        st = torch.from_numpy(scores.astype(np.float32)).to(device)
        wt = torch.from_numpy(weights_np.astype(np.float32)).to(device)
    if ledger is not None:
        with ledger.phase("routing", rows=ARMS, kind="compute"):
            _ = torch.topk(st.mean(dim=1), k=min(2, ARMS))
        with ledger.phase("attention", rows=ARMS * ARMS, kind="compute"):
            attn = torch.softmax((st @ st.T) / math.sqrt(N), dim=-1)
        with ledger.phase("interaction", rows=N * ARMS, kind="compute"):
            _ = attn @ (st * wt)
    else:
        _ = torch.topk(st.mean(dim=1), k=min(2, ARMS))
        attn = torch.softmax((st @ st.T) / math.sqrt(N), dim=-1)
        _ = attn @ (st * wt)


def _joint_screen_and_test(
    scores: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    seed: int,
    block_idx: int,
    device: torch.device,
    bank: Bank,
    ledger: PhaseLedger | None,
    *,
    with_reentry: bool,
    lease_sm: reentry.LeaseStateMachine | None,
    audit_rng: np.random.Generator | None,
    prev_direct: np.ndarray | None,
    prev_deployed: np.ndarray | None,
    prev_x: np.ndarray | None,
    prev_y: np.ndarray | None,
    tick_base: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """J02-style screening + graph + J03 chronological exact binomial test (+ J04 lease)."""
    d_tbl = action(scores)
    chosen = d_tbl.copy()
    paid_calls = 0
    cache_hits = 0
    audits = 0
    exposed = 0
    gate_unique = 0
    gate_ctx = 0
    k2_keys_used: list[str] = []

    if ledger is not None:
        with ledger.phase("candidate_construction", rows=int(x.size)):
            cand_raw, ask_raw, now_raw, horizon, rho = bank.screen(x, y, d_tbl)
            gate_ctx = int(ask_raw.sum())
            gate_reqs = list(requests(cand_raw, ask_raw, now_raw))
            gate_unique = len(gate_reqs)
            # Build compact J02 bundle proposal on arm-0 bits as extra structural check.
            bits_a0 = BITS[x[0]]
            w_a0 = np.where(y[0] == 1, 1, -1).astype(np.int64)
            bundle_res = jscreen.random_bundle_propose(
                bits_a0, w_a0, g=4, m=2, order=2, seed=seed * 100 + block_idx
            )
    else:
        cand_raw, ask_raw, now_raw, horizon, rho = bank.screen(x, y, d_tbl)
        gate_ctx = int(ask_raw.sum())
        gate_reqs = list(requests(cand_raw, ask_raw, now_raw))
        gate_unique = len(gate_reqs)
        bits_a0 = BITS[x[0]]
        w_a0 = np.where(y[0] == 1, 1, -1).astype(np.int64)
        bundle_res = jscreen.random_bundle_propose(
            bits_a0, w_a0, g=4, m=2, order=2, seed=seed * 100 + block_idx
        )

    # Relation screening: score each candidate request edge.
    def _screen_edges():
        edge_scores = []
        bundle_bonus = len(bundle_res.get("proposed_masks", []))
        for arm, signed, value, rows in gate_reqs:
            mask = abs(signed)
            hit_rows = (x[arm] & mask) == value
            n_hit = int(hit_rows.sum())
            s_hit = int(np.where(y[arm, hit_rows] == 1, 1, -1).sum()) if n_hit else 0
            edge_scores.append((arm, signed, value, rows, n_hit, s_hit, bundle_bonus))
        return edge_scores

    if ledger is not None:
        with ledger.phase("relation_screening", rows=len(gate_reqs)):
            edge_scores = _screen_edges()
    else:
        edge_scores = _screen_edges()

    # Graph construction: arm -> key -> rows and conflict counts.
    def _build_graph():
        adj: dict[int, list[tuple[int, int, np.ndarray, int, int]]] = {}
        for arm, signed, value, rows, n_hit, s_hit, _ in edge_scores:
            adj.setdefault(arm, []).append((signed, value, rows, n_hit, s_hit))
        return adj

    if ledger is not None:
        with ledger.phase("graph_construction", rows=len(edge_scores)):
            adj = _build_graph()
    else:
        adj = _build_graph()

    # Cross-fitting + J03 exact two-sided binomial Bonferroni test (chronological holdout half).
    m_hyp = max(1, len(edge_scores))
    fold_a, fold_b = joint.chronological_two_fold_split(x.shape[1], mode="prefix_only")

    def _crossfit_test():
        approved = []
        for arm, signed, value, rows, n_hit, s_hit, _ in edge_scores:
            mask = abs(signed)
            xb = x[arm, fold_b]
            yb = y[arm, fold_b]
            sel = (xb & mask) == value
            nb = int(sel.sum())
            if nb == 0:
                continue
            sb = abs(int(np.where(yb[sel] == 1, 1, -1).sum()))
            pval = joint.exact_binomial_bonferroni_p(sb, nb, m_hyp)
            if pval <= 0.15:
                approved.append((arm, signed, value, rows))
        return approved

    if ledger is not None:
        with ledger.phase("cross_fitting", rows=int(len(fold_b) * ARMS)):
            approved = _crossfit_test()
    else:
        approved = _crossfit_test()

    # J04 LeaseStateMachine revalidation & switching (strict D1 separation).
    if with_reentry and lease_sm is not None and audit_rng is not None:
        def _revalidate() -> None:
            nonlocal audits
            if lease_sm.state == "withdrawn":
                idx_ep = lease_sm.epoch + 1
                n_star_next = reentry.n_star_for_alpha(
                    reentry.global_index_alpha(0.05, idx_ep)
                )
                lease_sm.begin_epoch(
                    tick=tick_base,
                    n_star_e=n_star_next,
                    alpha_e=reentry.global_index_alpha(0.05, idx_ep),
                    pilot_p0=0.005,
                    is_reactivation=(lease_sm.epoch > 0),
                )
            if prev_direct is not None and prev_deployed is not None and prev_x is not None and prev_y is not None:
                # Randomized audit probes comparing deployed vs direct on matured outcomes only.
                for a in range(ARMS):
                    mask_audit = audit_rng.random(prev_x.shape[1]) < 0.25
                    for pos in np.flatnonzero(mask_audit):
                        if lease_sm.state == "withdrawn":
                            break
                        ctx = int(prev_x[a, pos])
                        rew = int(prev_y[a, pos])
                        mismatch = bool(prev_deployed[ctx] != prev_direct[ctx] and rew == 0)
                        lease_sm.observe_audit(mismatch, tick=tick_base + int(pos))
                        audits += 1

        prev_state = lease_sm.state
        if ledger is not None:
            with ledger.phase("revalidation", rows=int(x.size)):
                _revalidate()
        else:
            _revalidate()
        if lease_sm.state != prev_state:
            if ledger is not None:
                with ledger.phase("switching", rows=1):
                    _ = lease_sm.state
            else:
                _ = lease_sm.state

    # Routing / attention / interaction tensor computation.
    w_np = np.zeros((ARMS, N), dtype=np.float32)
    for arm, signed, value, rows in approved:
        w_np[arm, rows] = 1.0
    _tensor_route_interact(scores, w_np, device, ledger)

    # Reconstruction (strictly forbidden while withdrawn under A14 D1 separation!).
    allow_ordinary_paid = (not with_reentry) or (lease_sm is not None and lease_sm.ordinary_paid_allowed)

    def _reconstruct():
        nonlocal paid_calls, cache_hits, exposed
        for arm, signed, value, rows in approved:
            mask = abs(signed)
            coords = tuple(i for i in range(6) if (mask >> i) & 1)
            if with_reentry:
                k2, _ = reentry.compute_k2_key(
                    ordered_observed_coord_indices=coords,
                    grammar_func_id=f"arm{arm}_mask{mask}",
                    estimated_sign_and_role={
                        "sign": 1 if signed > 0 else -1,
                        "role": "candidate",
                    },
                    reconstructor_version_hash="j05-conditional-v1",
                )
                k2_keys_used.append(k2)
            key = (arm, signed, value)
            if allow_ordinary_paid:
                entry = bank.memory.get(key)
                if with_reentry and entry is not None and entry[0] <= block_idx <= entry[1]:
                    accept = entry[2]
                    cache_hits += 1
                else:
                    accept = conditional(scores[arm], mask, value) > BASE
                    paid_calls += 1
                    if with_reentry and int(horizon[arm]) > 0:
                        bank.memory[key] = (block_idx, block_idx + int(horizon[arm]), accept)
                if with_reentry and lease_sm is not None:
                    lease_sm.ordinary_decision(tick=tick_base + block_idx, paid=True, stale_harm=0.0)
                if accept:
                    chosen[rows] = arm + 1
                    exposed += int(rows.size)
            elif with_reentry and lease_sm is not None:
                lease_sm.ordinary_decision(tick=tick_base + block_idx, paid=False, stale_harm=0.0)

    if ledger is not None:
        with ledger.phase("reconstruction", rows=len(approved)):
            _reconstruct()
        with ledger.phase("memory_maintenance", rows=len(bank.memory)):
            bank.memory = {k: v for k, v in bank.memory.items() if v[1] > block_idx}
    else:
        _reconstruct()
        bank.memory = {k: v for k, v in bank.memory.items() if v[1] > block_idx}

    meta = {
        "gate_ctx": gate_ctx,
        "gate_unique": gate_unique,
        "paid_calls": paid_calls,
        "exposed": exposed,
        "cache_hits": cache_hits,
        "audits": audits,
        "rho": float(rho),
        "n_approved": len(approved),
        "n_graph_edges": sum(len(v) for v in adj.values()),
        "lease_state": lease_sm.state if lease_sm is not None else "n/a",
        "ordinary_paid_while_withdrawn": (
            int(lease_sm.ordinary_paid_calls_while_withdrawn) if lease_sm is not None else 0
        ),
        "k2_unique": len(set(k2_keys_used)),
    }
    return chosen, meta


def _apply_policy_arm(
    arm: str,
    scores: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    block_idx: int,
    bank: Bank,
    guard_policy: Policy | None,
    rng: np.random.Generator,
    ledger: PhaseLedger | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply non-joint baseline/control arm using matured probes only."""
    d_tbl = action(scores)
    chosen = d_tbl.copy()
    paid_calls = cache_hits = audits = exposed = gate_unique = gate_ctx = 0

    if arm in ("direct_mlp", "direct_reinvest_steps", "direct_reinvest_earlystop", "best_unary"):
        return chosen, dict(
            gate_ctx=0, gate_unique=0, paid_calls=0, exposed=0, cache_hits=0, audits=0,
            lease_state="n/a", ordinary_paid_while_withdrawn=0,
        )

    if arm == "always_reconstruct":
        def _do_always():
            nonlocal paid_calls, exposed
            _, masks = proposal(x, y)
            rec = recover(scores, masks)
            paid_calls = ARMS * 8
            exposed = int(N)
            return action(rec)
        if ledger is not None:
            with ledger.phase("candidate_construction", rows=int(x.size)):
                _, masks = proposal(x, y)
            with ledger.phase("reconstruction", rows=N):
                chosen = action(recover(scores, masks))
                paid_calls = ARMS * 8
                exposed = int(N)
        else:
            chosen = _do_always()
        return chosen, dict(
            gate_ctx=N, gate_unique=ARMS, paid_calls=paid_calls, exposed=exposed,
            cache_hits=0, audits=0, lease_state="n/a", ordinary_paid_while_withdrawn=0,
        )

    if arm in ("cheap_proxy", "fresh", "reuse"):
        mode = "proxy" if arm == "cheap_proxy" else arm
        if ledger is not None:
            with ledger.phase("candidate_construction", rows=int(x.size)):
                out, meta, ask = bank.apply(scores, x, y, block_idx, mode)
            with ledger.phase("memory_maintenance", rows=len(bank.memory)):
                _ = len(bank.memory)
        else:
            out, meta, ask = bank.apply(scores, x, y, block_idx, mode)
        gate_ctx = int(meta["active"])
        gate_unique = int(meta["requests"])
        paid_calls = int(meta["calls"])
        cache_hits = int(meta["hits"])
        exposed = gate_ctx if mode == "proxy" else int(meta["active"])
        return out, dict(
            gate_ctx=gate_ctx, gate_unique=gate_unique, paid_calls=paid_calls,
            exposed=exposed, cache_hits=cache_hits, audits=0,
            lease_state="n/a", ordinary_paid_while_withdrawn=0,
        )

    if arm == "fixed_threshold":
        def _do_fixed():
            nonlocal paid_calls, exposed, gate_ctx, gate_unique
            proxy, masks = proposal(x, y)
            strength = np.abs(proxy[:, 0] - 0.5)
            signed = np.where(proxy[:, 0] > 0.5, masks, -masks)
            valid = strength > FIXED_THRESHOLD
            now = np.where(valid, signed, 0)
            cand = action(np.where(valid[:, None], proxy, 0.5))
            ask = cand > 0
            gate_ctx = int(ask.sum())
            reqs = list(requests(cand, ask, now))
            gate_unique = len(reqs)
            out = d_tbl.copy()
            for a, sgn, val, rows in reqs:
                paid_calls += 1
                if conditional(scores[a], abs(sgn), val) > BASE:
                    out[rows] = a + 1
                    exposed += int(rows.size)
            return out
        if ledger is not None:
            with ledger.phase("relation_screening", rows=int(x.size)):
                out = _do_fixed()
        else:
            out = _do_fixed()
        return out, dict(
            gate_ctx=gate_ctx, gate_unique=gate_unique, paid_calls=paid_calls,
            exposed=exposed, cache_hits=0, audits=0,
            lease_state="n/a", ordinary_paid_while_withdrawn=0,
        )

    if arm in ("random_same_contexts", "random_same_unique_keys"):
        if ledger is not None:
            with ledger.phase("candidate_construction", rows=int(x.size)):
                cand, ask_gate, now, _, _ = bank.screen(x, y, d_tbl)
                gate_ctx = int(ask_gate.sum())
                gate_unique = sum(1 for _ in requests(cand, ask_gate, now))
        else:
            cand, ask_gate, now, _, _ = bank.screen(x, y, d_tbl)
            gate_ctx = int(ask_gate.sum())
            gate_unique = sum(1 for _ in requests(cand, ask_gate, now))

        def _do_rand():
            nonlocal paid_calls, exposed
            out = d_tbl.copy()
            if arm == "random_same_contexts":
                # A6: match gate requested context count, pay per touched distinct key.
                order = rng.permutation(N)
                picked = [int(i) for i in order if cand[i] > 0][:gate_ctx]
                ask_r = np.zeros(N, dtype=bool)
                if picked:
                    ask_r[picked] = True
                exposed = int(ask_r.sum())
                for a, sgn, val, rows in requests(cand, ask_r, now):
                    paid_calls += 1
                    if conditional(scores[a], abs(sgn), val) > BASE:
                        out[rows] = a + 1
            else:
                # A7: match gate unique key count, expose ALL candidate contexts for picked keys.
                all_keys = list(requests(cand, cand > 0, now))
                if all_keys and gate_unique > 0:
                    order = rng.permutation(len(all_keys))
                    take = order[: min(gate_unique, len(all_keys))]
                    for idx_k in take:
                        a, sgn, val, rows = all_keys[int(idx_k)]
                        paid_calls += 1
                        exposed += int(rows.size)
                        if conditional(scores[a], abs(sgn), val) > BASE:
                            out[rows] = a + 1
            return out

        if ledger is not None:
            with ledger.phase("reconstruction", rows=max(1, gate_ctx)):
                out = _do_rand()
        else:
            out = _do_rand()
        return out, dict(
            gate_ctx=gate_ctx, gate_unique=gate_unique, paid_calls=paid_calls,
            exposed=exposed, cache_hits=0, audits=0,
            lease_state="n/a", ordinary_paid_while_withdrawn=0,
        )

    if arm == "cross_fitted_predictor":
        fold_a, fold_b = joint.chronological_two_fold_split(x.shape[1], mode="prefix_only")
        def _do_cf():
            nonlocal paid_calls, exposed, gate_ctx, gate_unique
            _, masks = proposal(x[:, fold_a], y[:, fold_a])
            cand_tbl = action(recover(scores, masks))
            g_est, _ = advantage(d_tbl, cand_tbl, x[:, fold_b], y[:, fold_b])
            gate_ctx = int((cand_tbl != d_tbl).sum())
            gate_unique = ARMS if g_est > 0 else 0
            if g_est > 0:
                paid_calls = ARMS
                exposed = gate_ctx
                return cand_tbl
            return d_tbl.copy()
        if ledger is not None:
            with ledger.phase("cross_fitting", rows=int(x.size)):
                out = _do_cf()
        else:
            out = _do_cf()
        return out, dict(
            gate_ctx=gate_ctx, gate_unique=gate_unique, paid_calls=paid_calls,
            exposed=exposed, cache_hits=0, audits=0,
            lease_state="n/a", ordinary_paid_while_withdrawn=0,
        )

    if arm == "guard":
        assert guard_policy is not None
        if ledger is not None:
            with ledger.phase("revalidation", rows=int(x.size)):
                out, meta = guard_policy.table(scores, x, y, block_idx)
            with ledger.phase("memory_maintenance", rows=len(guard_policy.bank.memory)):
                _ = len(guard_policy.bank.memory)
        else:
            out, meta = guard_policy.table(scores, x, y, block_idx)
        return out, dict(
            gate_ctx=int(meta.get("active", 0)),
            gate_unique=int(meta.get("requests", 0)),
            paid_calls=int(meta.get("calls", 0)),
            exposed=int(meta.get("active", 0)),
            cache_hits=int(meta.get("hits", 0)),
            audits=0,
            lease_state="withdrawn" if guard_policy.withdrawn else "active",
            ordinary_paid_while_withdrawn=0,
        )

    raise ValueError(f"unsupported arm {arm!r}")


def run_arm_stream(
    arm: str,
    seed: int,
    kind: str,
    *,
    knob: int = DEFAULT_STEPS,
    blocks: int = DEFAULT_BLOCKS,
    device: str = "cpu",
    deadline_ms: float | None = None,
    instrumented: bool = True,
    record_block_trace: bool = False,
) -> dict[str, Any]:
    """Execute one complete stream for a single arm with strict 3-ledger metering."""
    if arm not in ARM_BY_NAME:
        raise ValueError(f"unknown arm {arm!r}")
    dev = torch.device(device)
    is_cuda = dev.type == "cuda"
    if is_cuda:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    p_true, cuts = world(seed, kind)
    grid_dev = torch.from_numpy(X.reshape(N, 1, 2, 3)).to(dev)
    table = np.zeros(N, dtype=np.int64)
    prev_direct: np.ndarray | None = None
    prev_deployed: np.ndarray | None = None
    prev_x: np.ndarray | None = None
    prev_y: np.ndarray | None = None

    bank = Bank()
    guard_policy = Policy("guard", seed=seed) if arm == "guard" else None
    lease_sm = (
        reentry.LeaseStateMachine(
            tolerance=0.10, lam=0.4, window=32, alarm=7, initial_n_star=150, initial_alpha=0.05
        )
        if arm == "joint_discovery_reentry"
        else None
    )
    rng = np.random.default_rng([seed, 733])
    audit_rng = np.random.default_rng([seed, 919])

    total_hits = 0
    total_paid = total_hits_cache = total_audits = total_exposed = 0
    total_gate_ctx = total_gate_unique = 0
    fallbacks = 0
    overrun_count = 0
    overrun_excess_ms = 0.0
    early_stops = 0
    block_traces: list[dict[str, Any]] = []
    block_budget_ms = (deadline_ms / max(1, blocks - 1)) if deadline_ms is not None else None

    ledger = PhaseLedger(device=device) if instrumented else None
    with _deterministic_cuda(is_cuda):
        if is_cuda:
            torch.cuda.synchronize(dev)
        outer_w0 = time.perf_counter_ns()
        outer_c0 = time.thread_time_ns()

        for b in range(blocks):
            blk_start_ns = time.perf_counter_ns()
            x, y, hits = block(seed, b, table, p_true, cuts)
            total_hits += int(hits)
            if b == blocks - 1:
                break

            fit_key = seed * 1000 + 10 * b + 2
            try:
                if arm == "best_unary":
                    scores = _fit_unary_plugin(x, y, dev, knob, ledger)
                    used_steps = knob
                    stopped = False
                else:
                    eff_steps = DEFAULT_STEPS if arm in ("direct_mlp", "joint_discovery", "joint_discovery_reentry") else knob
                    scores, used_steps, stopped = _fit_mlp(
                        x, y, grid_dev, dev, fit_key, eff_steps, ledger,
                        early_stop=(arm == "direct_reinvest_earlystop"),
                    )
                    if stopped:
                        early_stops += 1

                if arm in ("joint_discovery", "joint_discovery_reentry"):
                    next_table, meta = _joint_screen_and_test(
                        scores, x, y, seed, b + 1, dev, bank, ledger,
                        with_reentry=(arm == "joint_discovery_reentry"),
                        lease_sm=lease_sm,
                        audit_rng=audit_rng if arm == "joint_discovery_reentry" else None,
                        prev_direct=prev_direct,
                        prev_deployed=prev_deployed,
                        prev_x=prev_x,
                        prev_y=prev_y,
                        tick_base=b * T,
                    )
                else:
                    next_table, meta = _apply_policy_arm(
                        arm, scores, x, y, b + 1, bank, guard_policy, rng, ledger
                    )
                next_table = np.asarray(next_table, dtype=np.int64)
            except Exception:
                if ledger is not None:
                    with ledger.phase("fallback", rows=N):
                        next_table = np.zeros(N, dtype=np.int64)
                else:
                    next_table = np.zeros(N, dtype=np.int64)
                fallbacks += 1
                meta = dict(
                    gate_ctx=0, gate_unique=0, paid_calls=0, exposed=0, cache_hits=0,
                    audits=0, lease_state="fallback", ordinary_paid_while_withdrawn=0,
                )

            # Equal-wall-time deadline check & exclusive overrun bookkeeping.
            blk_ms = (time.perf_counter_ns() - blk_start_ns) / 1e6
            if block_budget_ms is not None and blk_ms > block_budget_ms:
                overrun_count += 1
                overrun_excess_ms += blk_ms - block_budget_ms
                if ledger is not None:
                    with ledger.phase("deadline_overrun", rows=1):
                        _ = blk_ms - block_budget_ms
            if ledger is not None:
                with ledger.phase("controller", rows=1):
                    prev_direct = action(scores) if arm in ("joint_discovery", "joint_discovery_reentry") else None
                    prev_deployed = next_table.copy()
                    prev_x, prev_y = x, y
                    table = next_table
            else:
                prev_direct = action(scores) if arm in ("joint_discovery", "joint_discovery_reentry") else None
                prev_deployed = next_table.copy()
                prev_x, prev_y = x, y
                table = next_table

            total_gate_ctx += int(meta["gate_ctx"])
            total_gate_unique += int(meta["gate_unique"])
            total_paid += int(meta["paid_calls"])
            total_exposed += int(meta["exposed"])
            total_hits_cache += int(meta["cache_hits"])
            total_audits += int(meta["audits"])
            if record_block_trace:
                block_traces.append({
                    "block": b + 1,
                    "hits": int(hits),
                    "steps": int(used_steps),
                    "early_stopped": bool(stopped),
                    "gate_ctx": int(meta["gate_ctx"]),
                    "gate_unique": int(meta["gate_unique"]),
                    "paid_calls": int(meta["paid_calls"]),
                    "exposed_contexts": int(meta["exposed"]),
                    "lease_state": str(meta["lease_state"]),
                    "ordinary_paid_while_withdrawn": int(meta["ordinary_paid_while_withdrawn"]),
                })

        if is_cuda:
            if ledger is not None:
                with ledger.phase("synchronization", rows=0, kind="overhead"):
                    torch.cuda.synchronize(dev)
            else:
                torch.cuda.synchronize(dev)
        outer_wall_ns = time.perf_counter_ns() - outer_w0
        outer_cpu_ns = time.thread_time_ns() - outer_c0

    reads = blocks * T
    net_score = 100.0 * total_hits / reads - 0.25
    timing = (
        ledger.finalize(outer_wall_ns, outer_cpu_ns)
        if ledger is not None
        else {
            "outer_wall_ms": outer_wall_ns / 1e6,
            "outer_cpu_ms": outer_cpu_ns / 1e6,
            "outer_gpu_event_ms": 0.0,
            "sum_excl_wall_ms": 0.0,
            "sum_excl_cpu_ms": 0.0,
            "sum_excl_gpu_event_ms": 0.0,
            "unmetered_wall_ms": outer_wall_ns / 1e6,
            "unmetered_cpu_ms": outer_cpu_ns / 1e6,
            "phases": {p: {"wall_ms": 0.0, "cpu_ms": 0.0, "gpu_event_ms": 0.0, "calls": 0} for p in PHASE_NAMES},
            "cuda_breakdown": {},
        }
    )

    return {
        "arm": arm,
        "arm_code": ARM_BY_NAME[arm]["code"],
        "knob_name": ARM_BY_NAME[arm]["knob"],
        "knob_value": int(DEFAULT_STEPS if not ARM_BY_NAME[arm]["adjustable"] else knob),
        "device": device,
        "seed": int(seed),
        "kind": kind,
        "blocks": int(blocks),
        "hits": int(total_hits),
        "reads": int(reads),
        "net_score": round(net_score, 6),
        "paid_calls": int(total_paid),
        "gate_unique_keys": int(total_gate_unique),
        "gate_requested_contexts": int(total_gate_ctx),
        "exposed_contexts": int(total_exposed),
        "cache_hits": int(total_hits_cache),
        "audits": int(total_audits),
        "fallbacks": int(fallbacks),
        "early_stops": int(early_stops),
        "deadline_ms": 0.0 if deadline_ms is None else float(deadline_ms),
        "overrun_count": int(overrun_count),
        "overrun_excess_ms": round(overrun_excess_ms, 6),
        "ordinary_paid_while_withdrawn": (
            int(lease_sm.ordinary_paid_calls_while_withdrawn) if lease_sm is not None else 0
        ),
        "timing": timing,
        "block_traces": block_traces,
    }


def _median(vals: list[float]) -> float:
    return float(np.median(np.asarray(vals, dtype=np.float64))) if vals else 0.0


def _q90(vals: list[float]) -> float:
    return float(np.quantile(np.asarray(vals, dtype=np.float64), 0.90)) if vals else 0.0


def _rel_err(val: float, target: float) -> float:
    if target <= 0.0:
        return 0.0 if val <= 0.0 else float("inf")
    return abs(val - target) / target


def _bisect_knob_cpu(
    arm: str,
    pilot_entries: list[dict[str, Any]],
    target_cpu_ms: float,
    *,
    blocks: int,
    lo: int = 1,
    hi: int = 96,
    iters: int = 6,
) -> tuple[int, float, list[dict[str, Any]]]:
    """Outcome-blind bisection on pilot seeds to match target median C_cpu."""
    curve: list[dict[str, Any]] = []

    def _measure(theta: int) -> float:
        vals = [
            run_arm_stream(
                arm, int(e["stream_seed"]), _stream_kind_for_seed(i),
                knob=theta, blocks=blocks, device="cpu", instrumented=True,
            )["timing"]["outer_cpu_ms"]
            for i, e in enumerate(pilot_entries)
        ]
        med = _median(vals)
        curve.append({"knob": int(theta), "pilot_median_cpu_ms": round(med, 4)})
        return med

    m_lo = _measure(lo)
    if m_lo >= target_cpu_ms:
        return lo, m_lo, curve
    m_hi = _measure(hi)
    if m_hi <= target_cpu_ms:
        return hi, m_hi, curve
    best_theta, best_med = lo, m_lo
    best_err = abs(m_lo - target_cpu_ms)
    if abs(m_hi - target_cpu_ms) < best_err:
        best_theta, best_med, best_err = hi, m_hi, abs(m_hi - target_cpu_ms)
    a, b = lo, hi
    for _ in range(iters):
        if b - a <= 1:
            break
        mid = (a + b) // 2
        med = _measure(mid)
        err = abs(med - target_cpu_ms)
        if err < best_err:
            best_theta, best_med, best_err = mid, med, err
        if med < target_cpu_ms:
            a = mid
        else:
            b = mid
    return best_theta, best_med, curve


def _row_from_run(
    experiment: str,
    run: dict[str, Any],
    *,
    matched_cpu: bool | None,
    matched_gpu: bool | None,
    reporting_mode: str,
) -> dict[str, Any]:
    tm = run["timing"]
    row: dict[str, Any] = {
        "experiment": experiment,
        "device": run["device"],
        "seed": run["seed"],
        "kind": run["kind"],
        "arm": run["arm"],
        "arm_code": run["arm_code"],
        "knob_name": run["knob_name"],
        "knob_value": run["knob_value"],
        "blocks": run["blocks"],
        "net_score": run["net_score"],
        "hits": run["hits"],
        "reads": run["reads"],
        "paid_calls": run["paid_calls"],
        "gate_unique_keys": run["gate_unique_keys"],
        "gate_requested_contexts": run["gate_requested_contexts"],
        "exposed_contexts": run["exposed_contexts"],
        "cache_hits": run["cache_hits"],
        "audits": run["audits"],
        "fallbacks": run["fallbacks"],
        "deadline_ms": run["deadline_ms"],
        "overrun_count": run["overrun_count"],
        "overrun_excess_ms": run["overrun_excess_ms"],
        "outer_wall_ms": round(tm["outer_wall_ms"], 6),
        "outer_cpu_ms": round(tm["outer_cpu_ms"], 6),
        "outer_gpu_event_ms": round(tm["outer_gpu_event_ms"], 6),
        "sum_excl_wall_ms": round(tm["sum_excl_wall_ms"], 6),
        "sum_excl_cpu_ms": round(tm["sum_excl_cpu_ms"], 6),
        "sum_excl_gpu_event_ms": round(tm["sum_excl_gpu_event_ms"], 6),
        "unmetered_wall_ms": round(tm["unmetered_wall_ms"], 6),
        "unmetered_cpu_ms": round(tm["unmetered_cpu_ms"], 6),
        "matched_cpu": "" if matched_cpu is None else str(bool(matched_cpu)).lower(),
        "matched_gpu": "" if matched_gpu is None else str(bool(matched_gpu)).lower(),
        "reporting_mode": reporting_mode,
        "ordinary_paid_while_withdrawn": run["ordinary_paid_while_withdrawn"],
    }
    for p in PHASE_NAMES:
        row[f"wall_{p}_ms"] = round(tm["phases"][p]["wall_ms"], 6)
    for p in PHASE_NAMES:
        row[f"cpu_{p}_ms"] = round(tm["phases"][p]["cpu_ms"], 6)
    for p in PHASE_NAMES:
        row[f"gpu_{p}_ms"] = round(tm["phases"][p]["gpu_event_ms"], 6)
    return row


def _csv_fields() -> list[str]:
    base = [
        "experiment", "device", "seed", "kind", "arm", "arm_code", "knob_name",
        "knob_value", "blocks", "net_score", "hits", "reads", "paid_calls",
        "gate_unique_keys", "gate_requested_contexts", "exposed_contexts",
        "cache_hits", "audits", "fallbacks", "deadline_ms", "overrun_count",
        "overrun_excess_ms", "outer_wall_ms", "outer_cpu_ms", "outer_gpu_event_ms",
        "sum_excl_wall_ms", "sum_excl_cpu_ms", "sum_excl_gpu_event_ms",
        "unmetered_wall_ms", "unmetered_cpu_ms", "matched_cpu", "matched_gpu",
        "reporting_mode", "ordinary_paid_while_withdrawn",
    ]
    for prefix in ("wall", "cpu", "gpu"):
        base.extend(f"{prefix}_{p}_ms" for p in PHASE_NAMES)
    return base


def _summarize_a6_a7(runs: list[dict[str, Any]], label: str) -> dict[str, Any]:
    by_seed_a6 = {r["seed"]: r for r in runs if r["arm"] == "random_same_contexts"}
    by_seed_a7 = {r["seed"]: r for r in runs if r["arm"] == "random_same_unique_keys"}
    by_seed_a9 = {r["seed"]: r for r in runs if r["arm"] == "fresh"}
    pairs = []
    for seed in sorted(set(by_seed_a6) & set(by_seed_a7)):
        r6, r7 = by_seed_a6[seed], by_seed_a7[seed]
        r9 = by_seed_a9.get(seed)
        g_calls = r9["paid_calls"] if r9 is not None else r7["gate_unique_keys"]
        g_ctx = r9["gate_requested_contexts"] if r9 is not None else r6["gate_requested_contexts"]
        pairs.append({
            "seed": seed,
            "kind": r6["kind"],
            "gate_unique_keys": int(r6["gate_unique_keys"]),
            "gate_requested_contexts": int(g_ctx),
            "a6_paid_calls": int(r6["paid_calls"]),
            "a6_exposed_contexts": int(r6["exposed_contexts"]),
            "a7_paid_calls": int(r7["paid_calls"]),
            "a7_exposed_contexts": int(r7["exposed_contexts"]),
            "a6_to_gate_call_ratio": round(r6["paid_calls"] / g_calls, 4) if g_calls else None,
            "a7_to_gate_exposure_ratio": round(r7["exposed_contexts"] / g_ctx, 4) if g_ctx else None,
        })
    paid_div = any(p["a6_paid_calls"] != p["a7_paid_calls"] for p in pairs)
    exp_div = any(p["a6_exposed_contexts"] != p["a7_exposed_contexts"] for p in pairs)
    return {
        "experiment": label,
        "n_seeds": len(pairs),
        "paid_calls_diverge": paid_div,
        "exposed_contexts_diverge": exp_div,
        "total_a6_paid_calls": sum(p["a6_paid_calls"] for p in pairs),
        "total_a7_paid_calls": sum(p["a7_paid_calls"] for p in pairs),
        "total_a6_exposed_contexts": sum(p["a6_exposed_contexts"] for p in pairs),
        "total_a7_exposed_contexts": sum(p["a7_exposed_contexts"] for p in pairs),
        "per_seed": pairs,
    }


def _net_gain_auxiliary(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Auxiliary net-gain summary (primary comparison is equal-compute paired delta)."""
    ref = [r for r in runs if r["arm"] == "direct_mlp"]
    a14 = [r for r in runs if r["arm"] == "joint_discovery_reentry"]
    if not ref or not a14:
        return {}
    by_s_ref = {r["seed"]: r for r in ref}
    deltas = []
    cpu_deltas = []
    for r in a14:
        base = by_s_ref.get(r["seed"])
        if base is None:
            continue
        deltas.append((r["hits"] - base["hits"]) / r["reads"])
        cpu_deltas.append(r["timing"]["outer_cpu_ms"] - base["timing"]["outer_cpu_ms"])
    r_bar = _median([r["hits"] / r["reads"] for r in ref])
    c_dec = max(1e-6, _median([r["timing"]["outer_cpu_ms"] for r in ref]))
    lam_thr = r_bar / c_dec
    med_delta = _median(deltas)
    med_cpu_delta = _median(cpu_deltas)
    return {
        "note": "Auxiliary only; primary J05 comparison is lambda-free equal-compute paired contrast.",
        "lambda_zero_median_gain_per_read": round(med_delta, 6),
        "throughput_lambda_per_ms": round(lam_thr, 6),
        "throughput_adjusted_median_gain": round(med_delta - lam_thr * med_cpu_delta / max(1, ref[0]["reads"]), 6),
        "breakeven_rule": "H* >= 0.8 * pi * N (declared auxiliary reference)",
    }


def _build_evidence(
    out_dir: Path,
    *,
    prior_jsons: tuple[Path, ...],
    blocks: int = DEFAULT_BLOCKS,
    cuda_blocks: int = CUDA_DEFAULT_BLOCKS,
    skip_cuda: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    registry = build_j05_seed_registry()
    seed_audit = verify_j05_seeds_disjoint(registry, prior_json_paths=prior_jsons)

    dev_pilot = [e for e in registry["entries"] if e["id"].startswith("J05-dev-pilot-")]
    confirm_main = [e for e in registry["entries"] if e["id"].startswith("J05-confirm-main-")]
    confirm_cuda = [e for e in registry["entries"] if e["id"].startswith("J05-confirm-cuda-")]

    # 1. Pilot reference budget B_cpu from A14 (joint_discovery_reentry).
    a14_pilot_cpu = [
        run_arm_stream(
            "joint_discovery_reentry", int(e["stream_seed"]), _stream_kind_for_seed(i),
            knob=DEFAULT_STEPS, blocks=blocks, device="cpu", instrumented=True,
        )["timing"]["outer_cpu_ms"]
        for i, e in enumerate(dev_pilot)
    ]
    b_cpu_target = _median(a14_pilot_cpu)

    # 2. Outcome-blind bisection calibration of each arm's knob on pilot seeds.
    chosen_knobs: dict[str, int] = {}
    bisection_log: dict[str, Any] = {}
    cost_curves: dict[str, list[dict[str, Any]]] = {}
    for spec in ARMS_SPEC:
        arm = spec["arm"]
        if not spec["adjustable"]:
            chosen_knobs[arm] = DEFAULT_STEPS
            bisection_log[arm] = {"knob": spec["knob"], "theta_star": DEFAULT_STEPS, "adjustable": False}
            continue
        hi = 140 if arm in ("best_unary", "direct_reinvest_earlystop") else 96
        theta_star, p_med, curve = _bisect_knob_cpu(
            arm, dev_pilot, b_cpu_target, blocks=blocks, lo=2, hi=hi, iters=6
        )
        chosen_knobs[arm] = theta_star
        bisection_log[arm] = {
            "knob": spec["knob"],
            "theta_star": theta_star,
            "adjustable": True,
            "pilot_median_cpu_ms": round(p_med, 4),
            "pilot_rel_err_cpu": round(_rel_err(p_med, b_cpu_target), 4),
        }
        cost_curves[arm] = curve

    # 3. Experiment (a): CPU equal-compute on LOCKED confirm seeds.
    cpu_eq_runs: list[dict[str, Any]] = []
    rep_seed = int(confirm_main[0]["stream_seed"])
    rep_arms = {
        "direct_mlp", "direct_reinvest_steps", "direct_reinvest_earlystop",
        "random_same_contexts", "random_same_unique_keys",
        "joint_discovery", "joint_discovery_reentry",
    }
    for i, e in enumerate(confirm_main):
        s = int(e["stream_seed"])
        k = _stream_kind_for_seed(i)
        for arm in ARM_NAMES:
            cpu_eq_runs.append(
                run_arm_stream(
                    arm, s, k, knob=chosen_knobs[arm], blocks=blocks, device="cpu",
                    instrumented=True, record_block_trace=(s == rep_seed and arm in rep_arms),
                )
            )

    # Vector match check on locked confirm seeds against confirm A14 median B_cpu.
    a14_conf_cpu = _median([
        r["timing"]["outer_cpu_ms"] for r in cpu_eq_runs if r["arm"] == "joint_discovery_reentry"
    ])
    cpu_match_table: dict[str, Any] = {}
    for arm in ARM_NAMES:
        vals = [r["timing"]["outer_cpu_ms"] for r in cpu_eq_runs if r["arm"] == arm]
        med = _median(vals)
        q90 = _q90(vals)
        err_med = _rel_err(med, a14_conf_cpu)
        err_q90 = _rel_err(q90, a14_conf_cpu)
        ok_5 = err_med <= TOL_MED
        ok_10 = err_q90 <= TOL_Q90
        ok_vec = err_med <= TOL_RELAXED and err_q90 <= TOL_RELAXED
        cpu_match_table[arm] = {
            "knob_value": chosen_knobs[arm],
            "confirm_median_cpu_ms": round(med, 4),
            "confirm_q90_cpu_ms": round(q90, 4),
            "rel_med_err_cpu": round(err_med, 4),
            "rel_q90_err_cpu": round(err_q90, 4),
            "within_5pct_med": bool(ok_5),
            "within_10pct_q90": bool(ok_10),
            "matched_cpu": bool(ok_5 and ok_10),
            "matched_10pct_band": bool(ok_vec),
            "reporting_mode": "matched" if (ok_5 and ok_10) else "cost_curve_only",
            "mean_net_score": round(float(np.mean([r["net_score"] for r in cpu_eq_runs if r["arm"] == arm])), 4),
            "total_paid_calls": sum(r["paid_calls"] for r in cpu_eq_runs if r["arm"] == arm),
            "total_exposed_contexts": sum(r["exposed_contexts"] for r in cpu_eq_runs if r["arm"] == arm),
        }
    all_cpu_matched = all(v["matched_cpu"] for v in cpu_match_table.values())

    # 4. Uninstrumented vs instrumented overhead check (R3).
    uninst = run_arm_stream(
        "joint_discovery_reentry", rep_seed, _stream_kind_for_seed(0),
        knob=DEFAULT_STEPS, blocks=blocks, device="cpu", instrumented=False,
    )
    inst = next(r for r in cpu_eq_runs if r["seed"] == rep_seed and r["arm"] == "joint_discovery_reentry")
    meter_overhead = {
        "seed": rep_seed,
        "arm": "joint_discovery_reentry",
        "uninstrumented_wall_ms": round(uninst["timing"]["outer_wall_ms"], 4),
        "instrumented_wall_ms": round(inst["timing"]["outer_wall_ms"], 4),
        "overhead_ratio": round(
            inst["timing"]["outer_wall_ms"] / max(1e-6, uninst["timing"]["outer_wall_ms"]), 4
        ),
        "scores_match_exact": uninst["net_score"] == inst["net_score"],
    }

    # 5. Experiment (b): CPU equal-wall-time design (same observation opportunities & deadline).
    eq_wall_deadline = round(max(60.0, a14_conf_cpu * 1.15), 2)
    cpu_wall_runs: list[dict[str, Any]] = []
    for i, e in enumerate(confirm_main):
        s = int(e["stream_seed"])
        k = _stream_kind_for_seed(i)
        for arm in ARM_NAMES:
            cpu_wall_runs.append(
                run_arm_stream(
                    arm, s, k, knob=DEFAULT_STEPS, blocks=blocks, device="cpu",
                    deadline_ms=eq_wall_deadline, instrumented=True,
                )
            )
    eq_wall_summary: dict[str, Any] = {}
    for arm in ARM_NAMES:
        subset = [r for r in cpu_wall_runs if r["arm"] == arm]
        eq_wall_summary[arm] = {
            "median_wall_ms": round(_median([r["timing"]["outer_wall_ms"] for r in subset]), 4),
            "q90_wall_ms": round(_q90([r["timing"]["outer_wall_ms"] for r in subset]), 4),
            "median_cpu_ms": round(_median([r["timing"]["outer_cpu_ms"] for r in subset]), 4),
            "overrun_count": sum(r["overrun_count"] for r in subset),
            "fallback_count": sum(r["fallbacks"] for r in subset),
            "mean_net_score": round(float(np.mean([r["net_score"] for r in subset])), 4),
            "total_paid_calls": sum(r["paid_calls"] for r in subset),
            "total_exposed_contexts": sum(r["exposed_contexts"] for r in subset),
        }

    # 6. Compact CUDA calibration slice using EventMeter + CUBLAS_WORKSPACE_CONFIG=:4096:8.
    cuda_runs: list[dict[str, Any]] = []
    cuda_overhead: dict[str, float] = {}
    cuda_match_table: dict[str, Any] = {}
    cuda_available = torch.cuda.is_available() and not skip_cuda
    device_name = torch.cuda.get_device_name(0) if cuda_available else "unavailable"
    if cuda_available:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        # Warm up CUDA context once before timing.
        _ = run_arm_stream(
            "direct_mlp", int(confirm_cuda[0]["stream_seed"]), "mixed",
            knob=4, blocks=2, device="cuda:0", instrumented=False,
        )
        cuda_overhead = calibrate_overhead("cuda:0", reps=100, warm=20)
        for i, e in enumerate(confirm_cuda):
            s = int(e["stream_seed"])
            k = _stream_kind_for_seed(i)
            for arm in ARM_NAMES:
                cuda_runs.append(
                    run_arm_stream(
                        arm, s, k, knob=DEFAULT_STEPS, blocks=cuda_blocks,
                        device="cuda:0", instrumented=True,
                    )
                )
        a14_gpu = _median([
            r["timing"]["outer_gpu_event_ms"] for r in cuda_runs if r["arm"] == "joint_discovery_reentry"
        ])
        a14_cuda_cpu = _median([
            r["timing"]["outer_cpu_ms"] for r in cuda_runs if r["arm"] == "joint_discovery_reentry"
        ])
        for arm in ARM_NAMES:
            sub = [r for r in cuda_runs if r["arm"] == arm]
            g_med = _median([r["timing"]["outer_gpu_event_ms"] for r in sub])
            c_med = _median([r["timing"]["outer_cpu_ms"] for r in sub])
            g_err = _rel_err(g_med, a14_gpu)
            c_err = _rel_err(c_med, a14_cuda_cpu)
            ok_g = g_err <= TOL_RELAXED
            ok_c = c_err <= TOL_RELAXED
            cuda_match_table[arm] = {
                "median_gpu_event_ms": round(g_med, 4),
                "median_cpu_ms": round(c_med, 4),
                "median_wall_ms": round(_median([r["timing"]["outer_wall_ms"] for r in sub]), 4),
                "median_cpu_submit_ms": round(_median([r["timing"]["cuda_breakdown"]["cpu_submit_ms"] for r in sub]), 4),
                "median_cpu_sync_spin_ms": round(_median([r["timing"]["cuda_breakdown"]["cpu_sync_spin_ms"] for r in sub]), 4),
                "median_sync_entry_ms": round(_median([r["timing"]["cuda_breakdown"]["sync_entry_ms"] for r in sub]), 4),
                "median_sync_exit_ms": round(_median([r["timing"]["cuda_breakdown"]["sync_exit_ms"] for r in sub]), 4),
                "rel_err_gpu": round(g_err, 4),
                "rel_err_cpu": round(c_err, 4),
                "matched_gpu": bool(ok_g),
                "matched_cpu": bool(ok_c),
                "reporting_mode": "matched" if (ok_g and ok_c) else "cost_curve_only",
            }
    cpu_overhead = calibrate_overhead("cpu", reps=10, warm=2)

    # 7. Write budget.csv.
    budget_path = out_dir / "budget.csv"
    csv_fields = _csv_fields()
    with budget_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=csv_fields)
        writer.writeheader()
        for r in cpu_eq_runs:
            info = cpu_match_table[r["arm"]]
            writer.writerow(_row_from_run(
                "cpu_equal_compute", r,
                matched_cpu=info["matched_cpu"], matched_gpu=True,
                reporting_mode=info["reporting_mode"],
            ))
        for r in cpu_wall_runs:
            writer.writerow(_row_from_run(
                "cpu_equal_wall_time", r,
                matched_cpu=None, matched_gpu=None, reporting_mode="equal_wall_time",
            ))
        for r in cuda_runs:
            info = cuda_match_table[r["arm"]]
            writer.writerow(_row_from_run(
                "cuda_calibration", r,
                matched_cpu=info["matched_cpu"], matched_gpu=info["matched_gpu"],
                reporting_mode=info["reporting_mode"],
            ))

    # 8. Accounting audit across every run.
    all_runs = cpu_eq_runs + cpu_wall_runs + cuda_runs
    max_wall_excess = max(
        r["timing"]["sum_excl_wall_ms"] - r["timing"]["outer_wall_ms"] for r in all_runs
    )
    max_cpu_excess = max(
        r["timing"]["sum_excl_cpu_ms"] - r["timing"]["outer_cpu_ms"] for r in all_runs
    )
    max_gpu_excess = max(
        r["timing"]["sum_excl_gpu_event_ms"] - r["timing"]["outer_gpu_event_ms"] for r in all_runs
    )
    all_19 = all(set(r["timing"]["phases"].keys()) == set(PHASE_NAMES) for r in all_runs)
    all_nonneg = all(
        v["wall_ms"] >= 0.0 and v["cpu_ms"] >= 0.0 and v["gpu_event_ms"] >= 0.0
        for r in all_runs
        for v in r["timing"]["phases"].values()
    )
    paid_while_withdrawn_total = sum(r["ordinary_paid_while_withdrawn"] for r in all_runs)

    # 9. Write trace.json.
    trace_payload = {
        "schema": "clipr-j05-trace/1",
        "node": "J05",
        "version": "1.1.0.dev0",
        "default_policy": f"{policies.DEFAULT}/{policies.DEFAULT_STYLE}",
        "research_only": True,
        "arms": list(ARMS_SPEC),
        "phases": list(PHASE_META),
        "ledgers": ["cpu_ms", "gpu_event_ms", "wall_ms"],
        "ledgers_never_summed": True,
        "overlap_rule": "innermost_exclusive_stack",
        "timing_determinism_note": (
            "Counts, scores, lease states, and arm choices are deterministic per seed and device; "
            "measured millisecond timings reflect host execution and vary slightly across runs."
        ),
        "seed_registry": registry,
        "seed_registry_check": seed_audit,
        "a6_vs_a7": {
            "cpu_equal_compute": _summarize_a6_a7(cpu_eq_runs, "cpu_equal_compute"),
            "cpu_equal_wall_time": _summarize_a6_a7(cpu_wall_runs, "cpu_equal_wall_time"),
            "cuda_calibration": _summarize_a6_a7(cuda_runs, "cuda_calibration") if cuda_runs else None,
        },
        "representative_traces": [
            {
                "arm": r["arm"],
                "arm_code": r["arm_code"],
                "seed": r["seed"],
                "kind": r["kind"],
                "net_score": r["net_score"],
                "paid_calls": r["paid_calls"],
                "exposed_contexts": r["exposed_contexts"],
                "blocks": r["block_traces"],
            }
            for r in cpu_eq_runs
            if r["seed"] == rep_seed and r["arm"] in rep_arms
        ],
        "accounting_audit": {
            "total_runs": len(all_runs),
            "all_19_phases_present": bool(all_19),
            "all_nonnegative": bool(all_nonneg),
            "zero_double_counting_wall": bool(max_wall_excess <= 1e-6),
            "zero_double_counting_cpu": bool(max_cpu_excess <= 1e-6),
            "zero_double_counting_gpu": bool(max_gpu_excess <= 1e-6),
            "max_wall_excess_ms": round(max_wall_excess, 9),
            "max_cpu_excess_ms": round(max_cpu_excess, 9),
            "max_gpu_excess_ms": round(max_gpu_excess, 9),
            "ordinary_paid_while_withdrawn_total": int(paid_while_withdrawn_total),
        },
        "net_gain_auxiliary": _net_gain_auxiliary(cpu_eq_runs),
    }
    trace_path = out_dir / "trace.json"
    trace_path.write_text(json.dumps(trace_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # 10. Write calibration.json.
    unmatched_cpu_arms = [a for a, v in cpu_match_table.items() if not v["matched_cpu"]]
    unmatched_cuda_arms = [a for a, v in cuda_match_table.items() if not v["matched_gpu"] or not v["matched_cpu"]]
    cal_payload = {
        "schema": "clipr-j05-calibration/1",
        "node": "J05",
        "version": "1.1.0.dev0",
        "default_policy": f"{policies.DEFAULT}/{policies.DEFAULT_STYLE}",
        "environment": {
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "cuda_available": bool(cuda_available),
            "cuda_device_name": device_name,
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG", ""),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS", ""),
            "sync_top_level_entry": True,
            "outer_cpu_clock": "time.thread_time_ns",
            "event_meter_cpu_submit_clock": "time.process_time_ns",
            "clock_note": (
                "EventMeter cpu_submit_ms uses process_time_ns (all process threads including CUDA runtime); "
                "PhaseLedger outer_cpu_ms and per-phase cpu_ms use main-thread time.thread_time_ns."
            ),
        },
        "event_meter_overhead": {
            "cpu": cpu_overhead,
            "cuda": cuda_overhead,
        },
        "meter_overhead_vs_uninstrumented": meter_overhead,
        "equal_compute_calibration": {
            "target_reference_arm": "joint_discovery_reentry",
            "blocks": int(blocks),
            "pilot_b_cpu_median_ms": round(b_cpu_target, 4),
            "confirm_b_cpu_median_ms": round(a14_conf_cpu, 4),
            "tolerance_median": TOL_MED,
            "tolerance_q90": TOL_Q90,
            "bisection_log": bisection_log,
            "confirm_vector_match": cpu_match_table,
            "unmatched_arms_cost_curve_only": unmatched_cpu_arms,
            "efficiency_verdict_allowed": bool(all_cpu_matched),
            "fail_rule_action": (
                "efficiency_verdict_permitted"
                if all_cpu_matched
                else "efficiency_verdict_canceled_cost_curves_only"
            ),
            "cost_curves": cost_curves,
        },
        "equal_wall_time": {
            "blocks": int(blocks),
            "shared_deadline_ms": eq_wall_deadline,
            "per_block_deadline_ms": round(eq_wall_deadline / max(1, blocks - 1), 4),
            "shared_observation_opportunities": int(blocks * T),
            "summary": eq_wall_summary,
        },
        "cuda_calibration": {
            "ran": bool(cuda_available),
            "blocks": int(cuda_blocks),
            "n_confirm_seeds": len(confirm_cuda) if cuda_available else 0,
            "summary": cuda_match_table,
            "unmatched_arms_cost_curve_only": unmatched_cuda_arms,
        },
        "disjoint_seed_audit": seed_audit,
    }
    cal_path = out_dir / "calibration.json"
    cal_path.write_text(json.dumps(cal_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return {
        "budget_csv_bytes": budget_path.stat().st_size,
        "trace_json_bytes": trace_path.stat().st_size,
        "calibration_json_bytes": cal_path.stat().st_size,
        "total_bytes": budget_path.stat().st_size + trace_path.stat().st_size + cal_path.stat().st_size,
        "all_cpu_matched": all_cpu_matched,
        "unmatched_cpu_arms": unmatched_cpu_arms,
        "cuda_ran": bool(cuda_available),
        "a6_vs_a7_cpu": trace_payload["a6_vs_a7"]["cpu_equal_compute"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-evidence", type=Path, required=True)
    parser.add_argument("--blocks", type=int, default=DEFAULT_BLOCKS)
    parser.add_argument("--cuda-blocks", type=int, default=CUDA_DEFAULT_BLOCKS)
    parser.add_argument("--skip-cuda", action="store_true")
    parser.add_argument("--prior-json", type=Path, action="append", default=[])
    args = parser.parse_args(argv)
    summary = _build_evidence(
        args.build_evidence,
        prior_jsons=tuple(args.prior_json),
        blocks=args.blocks,
        cuda_blocks=args.cuda_blocks,
        skip_cuda=args.skip_cuda,
    )
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
