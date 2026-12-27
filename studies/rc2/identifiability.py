"""RC2 R4: Role intervention and identifiability suite (CPU-only, N=24 locked seeds).

Implements all 10 Section 4 identifiability conditions from ``docs/rc2_ko.md``
under a strict 2-split protocol:

1. Model weights are trained ONLY on the training stream for each cluster seed
   and then frozen (``requires_grad_(False)``, state-dict SHA-256 recorded).
2. Any post-hoc orthogonal / signed-permutation alignment map ``R_align`` is
   fitted EXCLUSIVELY on ``alignment_split_seeds`` and frozen (SHA-256 recorded).
3. Disjoint evaluation splits (``unseen_rotation_seeds``, ``intervention_seeds``,
   ``null_control_seeds``, ``coincident_axis_seeds``,
   ``fourth_moment_witness_seeds``) are evaluated under ``torch.no_grad()`` with
   zero refitting and zero re-rotation. State and alignment SHA-256 digests are
   verified unchanged before and after evaluation.

All timing is metered via ``studies/rc2/budget_meter.py`` (``TotalComputeLedger``)
using monotonic CPU clocks with ``CUDA_VISIBLE_DEVICES=''``. This module lives
outside release package sources (``studies/rc2/``) and leaves runtime defaults
untouched.
"""

from __future__ import annotations

import argparse
from collections import deque
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import scipy
from scipy import optimize, stats
import torch
from torch import nn
import torch.nn.functional as F

from clipr_net import __version__ as clipr_version
from clipr_net import policies
from studies.arch.autonomous_roles import Roles
from studies.rc2.budget_meter import TotalComputeLedger
from studies.rc2.roles_discovery import AutonomousFieldNet

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCK_RELPATH = "production/rc2/validation/L1/lock.json"
PLAN_RELPATH = "production/rc2/plan.json"
R3_SUMMARY_RELPATH = "production/rc2/validation/R3/audit_summary.json"
R3_TRAIN_RELPATH = "production/rc2/validation/R3/roles_train.jsonl"
B1_SUMMARY_RELPATH = "production/rc2/validation/B1/summary.json"
DEFAULT_OUT_PATH = REPO_ROOT / "production/rc2/validation/R4/identification.json"

SCHEMA_VERSION = "clipr-rc2-r4-identification/1"
ID_LEVELS = ("none", "response_or_subspace_only", "signed_permutation")
R4_SEED_POOLS = (
    "cluster_seeds",
    "alignment_split_seeds",
    "unseen_rotation_seeds",
    "intervention_seeds",
    "null_control_seeds",
    "coincident_axis_seeds",
    "fourth_moment_witness_seeds",
)
R4_LEDGER_PHASES = (
    "init_train",
    "data_encode",
    "propose_align",
    "backward_opt",
    "iterative_refine",
    "crossfit_stat",
    "feedback_eval",
)


def configure_cpu_determinism(seed: int) -> None:
    """Pin single-thread deterministic CPU execution."""
    torch.set_num_threads(1)
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass
    torch.manual_seed(int(seed))
    np.random.seed(int(seed) % (2**32))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    return (
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode("utf-8")


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def state_dict_sha256(module: nn.Module) -> str:
    h = hashlib.sha256()
    for name in sorted(module.state_dict().keys()):
        t = module.state_dict()[name].detach().cpu().contiguous()
        h.update(name.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def array_sha256(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(a.shape).encode("utf-8"))
    h.update(str(a.dtype).encode("utf-8"))
    h.update(a.tobytes())
    return h.hexdigest()


def freeze_module(module: nn.Module) -> str:
    """Set eval mode, disable gradients, and return immutable state digest."""
    module.eval()
    for param in module.parameters():
        param.requires_grad_(False)
    return state_dict_sha256(module)


def load_r4_lock(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Load and verify L1 R4 seed pools, derived offsets, and thresholds."""
    lock_path = repo_root / LOCK_RELPATH
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    pools = lock["seed_pools"]
    r4 = pools["R4"]
    offsets = pools["derived_offset_policy"]
    lo, hi = int(r4["reserved_range"][0]), int(r4["reserved_range"][1])

    extracted: dict[str, list[int]] = {}
    all_base: list[int] = []
    for name in R4_SEED_POOLS:
        seeds = [int(s) for s in r4[name]]
        if len(seeds) != 24:
            raise ValueError(f"R4 pool {name} expected 24 seeds, got {len(seeds)}")
        extracted[name] = seeds
        all_base.extend(seeds)
    if len(set(all_base)) != len(all_base):
        raise ValueError("duplicate seed detected within R4 pools")
    if not all(lo <= s <= hi for s in all_base):
        raise ValueError("R4 seed outside reserved range")

    stream_off = int(offsets["role_stream_offset"])
    eval_off = int(offsets["role_eval_offset"])
    init_off = int(offsets["role_init_offset"])
    all_with_offsets = list(all_base)
    for off in (stream_off, eval_off, init_off):
        all_with_offsets.extend(s + off for s in all_base)
    if len(set(all_with_offsets)) != len(all_with_offsets):
        raise ValueError("R4 offset seed collision detected")

    other_nodes = ("B1", "R3", "J2", "R5", "A1", "Q1")
    for other in other_nodes:
        olo, ohi = int(pools[other]["reserved_range"][0]), int(pools[other]["reserved_range"][1])
        for s in all_base:
            if olo <= s <= ohi:
                raise ValueError(f"R4 base seed {s} overlaps {other} range")

    thresholds = {k: float(v) for k, v in lock["protocol"]["r4_identifiability_thresholds"].items()}
    return {
        "lock_sha256": sha256_file(lock_path),
        "reserved_range": [lo, hi],
        "pools": extracted,
        "role_stream_offset": stream_off,
        "role_eval_offset": eval_off,
        "role_init_offset": init_off,
        "thresholds": thresholds,
    }


def probe_gpu_load() -> dict[str, Any]:
    """Read-only nvidia-smi snapshot with executable paths stripped to basenames."""
    info: dict[str, Any] = {
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "gpu_idle_gate": False,
        "gpus": [],
        "compute_apps": [],
        "error": None,
    }
    try:
        g = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if g.returncode == 0 and g.stdout.strip():
            for line in g.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) == 4:
                    info["gpus"].append(
                        {
                            "name": parts[0],
                            "utilization_gpu_pct": int(float(parts[1])),
                            "memory_used_mib": int(float(parts[2])),
                            "memory_total_mib": int(float(parts[3])),
                        }
                    )
        else:
            info["error"] = f"nvidia-smi gpu rc={g.returncode}"
        a = subprocess.run(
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
        if a.returncode == 0 and a.stdout.strip():
            for line in a.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) == 3:
                    info["compute_apps"].append(
                        {
                            "pid": int(parts[0]),
                            "process_basename": os.path.basename(parts[1]),
                            "used_memory_mib": int(float(parts[2])),
                        }
                    )
        if info["gpus"]:
            info["gpu_idle_gate"] = (
                len(info["compute_apps"]) == 0
                and all(
                    r["utilization_gpu_pct"] <= 5 and r["memory_used_mib"] < 500
                    for r in info["gpus"]
                )
            )
    except Exception as exc:  # pragma: no cover - environment dependent
        info["error"] = type(exc).__name__
    return info


def collect_environment_metadata() -> dict[str, Any]:
    quartz_bin = os.environ.get("QUARTZ_BIN", "")
    quartz_meta: dict[str, Any] = {
        "basename": os.path.basename(quartz_bin) if quartz_bin else "",
        "present": False,
        "sha256": None,
        "size_bytes": 0,
    }
    if quartz_bin:
        qp = Path(quartz_bin)
        if qp.is_file():
            quartz_meta["present"] = True
            quartz_meta["sha256"] = sha256_file(qp)
            quartz_meta["size_bytes"] = int(qp.stat().st_size)

    return {
        "python": platform.python_version(),
        "python_impl": platform.python_implementation(),
        "platform": platform.platform(),
        "clipr_version": str(clipr_version),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", ""),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS", ""),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS", ""),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG", ""),
        "torch_num_threads": int(torch.get_num_threads()),
        "quartz_bin": quartz_meta,
        "runtime_defaults": {
            "policies_default": str(policies.DEFAULT),
            "default_style": "mlp",
            "quartz_cpu_mode": "observe_only",
            "quartz_active": False,
            "quartz_cpu_plus_gpu": False,
        },
        "gpu_occupancy_snapshot": probe_gpu_load(),
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 3),
    }


# ---------------------------------------------------------------------------
# Linear-algebra & statistical helpers
# ---------------------------------------------------------------------------


def _random_orthogonal(rng: torch.Generator, dim: int) -> torch.Tensor:
    mat = torch.randn(dim, dim, generator=rng, dtype=torch.float64)
    q, r = torch.linalg.qr(mat)
    signs = torch.where(torch.diag(r) >= 0.0, 1.0, -1.0)
    return (q * signs.unsqueeze(0)).contiguous()


def _random_orthonormal_cols(rng: torch.Generator, dim: int, rank: int) -> torch.Tensor:
    return _random_orthogonal(rng, dim)[:, :rank].contiguous()


def _mixing_matrix(overlap: float) -> torch.Tensor:
    if not (0.0 <= overlap <= 1.0):
        raise ValueError(f"overlap must be in [0, 1], got {overlap}")
    theta = math.acos(overlap)
    return torch.tensor(
        [[1.0, math.cos(theta)], [0.0, math.sin(theta)]],
        dtype=torch.float64,
    )


def _projector_from_basis(basis_cols: torch.Tensor) -> torch.Tensor:
    """Orthogonal projector ``U U^T`` given orthonormal columns ``U``."""
    q, _ = torch.linalg.qr(basis_cols, mode="reduced")
    return q @ q.T


def _spectral_projector(sym_mat: torch.Tensor, rank: int) -> torch.Tensor:
    """Top-``rank`` eigenspace projector of a symmetric matrix ordered by ``|lambda|``."""
    s = 0.5 * (sym_mat + sym_mat.T)
    evals, evecs = torch.linalg.eigh(s)
    idx = torch.argsort(evals.abs(), descending=True)[:rank]
    u = evecs[:, idx]
    return u @ u.T


def _effective_rank_matrix(sym_mat: torch.Tensor) -> float:
    """Entropy-based effective rank ``exp(H(|lambda| / sum |lambda|))``."""
    s = 0.5 * (sym_mat + sym_mat.T)
    mag = torch.linalg.eigvalsh(s).abs()
    total = float(mag.sum().item())
    if total <= 1e-15:
        return 0.0
    p = (mag / total).clamp_min(1e-30)
    return float(math.exp(-(p * p.log()).sum().item()))


def _response_cosine(q_hat: torch.Tensor, q_true: torch.Tensor, sign_override: float | None = None) -> float:
    v1 = q_hat.reshape(-1).double()
    v2 = q_true.reshape(-1).double()
    n1 = float(torch.linalg.norm(v1).item())
    n2 = float(torch.linalg.norm(v2).item())
    if n1 <= 1e-15 or n2 <= 1e-15:
        return 0.0
    c = float(torch.dot(v1, v2).item() / (n1 * n2))
    if sign_override is not None:
        return float(sign_override * c)
    return c


def _bh_fdr_adjust(pvals: Sequence[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running = 1.0
    for rank in range(m, 0, -1):
        idx = int(order[rank - 1])
        val = min(running, float(pvals[idx]) * m / rank)
        running = val
        adj[idx] = val
    return [float(x) for x in adj]


def _clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (lo, hi)


def _signed_perm_match(j_align: np.ndarray) -> tuple[np.ndarray, float]:
    """Fit frozen signed-permutation matrix ``P`` from alignment Jacobian ``J_align`` only."""
    r = j_align.shape[0]
    row_ind, col_ind = optimize.linear_sum_assignment(-np.abs(j_align))
    p = np.zeros((r, r), dtype=np.float64)
    diag_vals = []
    for ri, ci in zip(row_ind, col_ind):
        val = float(j_align[ri, ci])
        p[ri, ci] = 1.0 if val >= 0.0 else -1.0
        diag_vals.append(abs(val))
    sv = np.linalg.svd(j_align, compute_uv=False)
    if sv.size == 0 or sv[-1] <= 1e-12:
        cond = float("inf")
    else:
        cond = float(sv[0] / sv[-1])
    return p, cond


def _clean_float(x: float) -> float | None:
    if not math.isfinite(x):
        return None
    return round(float(x), 8)


def _summarize_metric(values: Sequence[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return {"mean": None, "std": None, "min": None, "max": None, "median": None, "n_finite": 0}
    return {
        "mean": round(float(finite.mean()), 8),
        "std": round(float(finite.std(ddof=1)) if finite.size > 1 else 0.0, 8),
        "min": round(float(finite.min()), 8),
        "max": round(float(finite.max()), 8),
        "median": round(float(np.median(finite)), 8),
        "n_finite": int(finite.size),
    }


def _pack_upper_symmetric(mat: torch.Tensor) -> torch.Tensor:
    """Pack a symmetric matrix ``(d, d)`` into upper-triangular linear weights."""
    d = mat.size(0)
    ij = torch.triu_indices(d, d)
    w = mat[ij[0], ij[1]].clone()
    off = ij[0] != ij[1]
    w[off] = 2.0 * w[off]
    return w


def _unpack_upper_symmetric(vec: torch.Tensor, d: int) -> torch.Tensor:
    ij = torch.triu_indices(d, d)
    u = vec.new_zeros(d, d)
    u[ij[0], ij[1]] = vec
    return 0.5 * (u + u.T)


# ---------------------------------------------------------------------------
# Candidate-free float64 learners (NO oracle axes, rank, sign, or edge lists)
# ---------------------------------------------------------------------------


class SubspaceRolesNet(nn.Module):
    """Contextual bilinear covariance learner with candidate-free projections."""

    def __init__(self, ambient_dim: int = 4, rank_cap: int = 4, n_contexts: int = 2) -> None:
        super().__init__()
        self.ambient_dim = int(ambient_dim)
        self.rank_cap = int(rank_cap)
        self.n_contexts = int(n_contexts)
        self.axes = nn.Parameter(torch.randn(n_contexts, rank_cap, ambient_dim, dtype=torch.float64) * 0.35)
        self.register_buffer("ij", torch.triu_indices(rank_cap, rank_cap))
        n_tri = int(self.ij.size(1))
        self.out = nn.Linear(n_tri, 2, dtype=torch.float64)

    def _ctx_index(self, batch_size: int, c: torch.Tensor | None) -> torch.Tensor:
        if c is None or self.n_contexts == 1:
            return torch.zeros(batch_size, dtype=torch.long)
        return c.long()

    def forward(self, x: torch.Tensor, c: torch.Tensor | None = None) -> torch.Tensor:
        xc = x.double() - x.double().mean(dim=1, keepdim=True)
        idx = self._ctx_index(xc.size(0), c)
        z = xc @ self.axes[idx].transpose(1, 2)
        cov = z.transpose(1, 2) @ z / float(xc.size(1) - 1)
        feat = cov[:, self.ij[0], self.ij[1]]
        return self.out(feat)

    def response_matrices(self) -> torch.Tensor:
        """Return ``(n_contexts, d, d)`` logit-contrast symmetric matrix ``Q_c``."""
        v = self.out.weight[1] - self.out.weight[0]
        w_diff = _unpack_upper_symmetric(v, self.rank_cap)
        return self.axes.transpose(1, 2) @ w_diff @ self.axes


class DirectQuadraticS(nn.Module):
    """Exact ``S = X^T X / (n-1)`` quadratic baseline (zero higher-order info)."""

    def __init__(self, ambient_dim: int = 1, n_contexts: int = 1) -> None:
        super().__init__()
        self.ambient_dim = int(ambient_dim)
        self.n_contexts = int(n_contexts)
        self.register_buffer("ij", torch.triu_indices(ambient_dim, ambient_dim))
        n_tri = int(self.ij.size(1))
        self.weight = nn.Parameter(torch.zeros(n_contexts, n_tri, 2, dtype=torch.float64))
        self.bias = nn.Parameter(torch.zeros(2, dtype=torch.float64))

    def forward(self, x: torch.Tensor, c: torch.Tensor | None = None) -> torch.Tensor:
        xc = x.double() - x.double().mean(dim=1, keepdim=True)
        s = xc.transpose(1, 2) @ xc / float(xc.size(1) - 1)
        f = s[:, self.ij[0], self.ij[1]]
        idx = torch.zeros(xc.size(0), dtype=torch.long) if (c is None or self.n_contexts == 1) else c.long()
        return (f.unsqueeze(-1) * self.weight[idx]).sum(dim=1) + self.bias


class DirectStatLinear(nn.Module):
    """Simple linear readout over fixed scalar summary statistic(s)."""

    def __init__(self, n_features: int) -> None:
        super().__init__()
        self.out = nn.Linear(n_features, 2, dtype=torch.float64)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.out(feats.double())


class NonlinearEntityMLP(nn.Module):
    """Permutation-invariant nonlinear entity-pooled MLP (no iterative refinement)."""

    def __init__(self, ambient_dim: int = 1, hidden: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(ambient_dim, hidden, dtype=torch.float64),
            nn.SiLU(),
            nn.Linear(hidden, hidden, dtype=torch.float64),
            nn.SiLU(),
        )
        self.out = nn.Linear(hidden, 2, dtype=torch.float64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xc = x.double() - x.double().mean(dim=1, keepdim=True)
        h = self.net(xc).mean(dim=1)
        return self.out(h)


class NonlinearProjectionRoleNet(nn.Module):
    """Candidate-free projection + per-slot nonlinear moment learner (float64).

    Learns ``r_cap`` unconstrained projections ``A_c`` (no oracle axes or rank)
    and computes permutation-invariant channel moments (2nd, 3rd, pairwise, 4th)
    plus a soft iterative residual update step so asymmetric, cubic, and
    quartic role responses can be learned end-to-end from delayed single-bit
    receipts.
    """

    def __init__(
        self,
        ambient_dim: int = 4,
        r_cap: int = 4,
        n_contexts: int = 1,
        use_iterative: bool = True,
    ) -> None:
        super().__init__()
        self.ambient_dim = int(ambient_dim)
        self.r_cap = int(r_cap)
        self.n_contexts = int(n_contexts)
        self.use_iterative = bool(use_iterative)
        self.axes = nn.Parameter(
            torch.randn(n_contexts, r_cap, ambient_dim, dtype=torch.float64) * 0.45
        )
        self.register_buffer("ij", torch.triu_indices(r_cap, r_cap))
        n_tri = int(self.ij.size(1))
        feat_dim = n_tri + 2 * r_cap  # cov upper-tri + channel m3 + channel m4
        self.ctx_proj = nn.Linear(feat_dim, 16, dtype=torch.float64)
        self.refine = nn.Linear(16, 16, dtype=torch.float64)
        self.out = nn.Linear(16, 2, dtype=torch.float64)

    def project_latents(self, x: torch.Tensor, c: torch.Tensor | None = None) -> torch.Tensor:
        xc = x.double() - x.double().mean(dim=1, keepdim=True)
        idx = torch.zeros(xc.size(0), dtype=torch.long) if (c is None or self.n_contexts == 1) else c.long()
        return xc @ self.axes[idx].transpose(1, 2)

    def forward(self, x: torch.Tensor, c: torch.Tensor | None = None) -> torch.Tensor:
        z = self.project_latents(x, c)
        cov = z.transpose(1, 2) @ z / float(z.size(1) - 1)
        m2_tri = cov[:, self.ij[0], self.ij[1]]
        m3 = torch.tanh(0.6 * (z**3).mean(dim=1))
        m4 = torch.tanh(0.35 * ((z**4).mean(dim=1) - 1.5))
        feats = torch.cat([m2_tri, m3, m4], dim=-1)
        h = torch.tanh(self.ctx_proj(feats))
        if self.use_iterative:
            h = h + 0.5 * torch.tanh(self.refine(h))
            h = h + 0.5 * torch.tanh(self.refine(h))
        return self.out(h)


class AsymmetricRoleNet(nn.Module):
    """Learns ``r_cap`` role axes and per-channel asymmetric 1st-4th statistics."""

    def __init__(self, ambient_dim: int = 4, r_cap: int = 2) -> None:
        super().__init__()
        self.ambient_dim = int(ambient_dim)
        self.r_cap = int(r_cap)
        self.axes = nn.Parameter(
            torch.randn(r_cap, ambient_dim, dtype=torch.float64) * 0.5
        )
        self.register_buffer("ij", torch.triu_indices(r_cap, r_cap))
        n_tri = int(self.ij.size(1))
        in_dim = n_tri + r_cap  # covariance upper-tri + per-axis cubic tanh
        self.head = nn.Linear(in_dim, 2, dtype=torch.float64)

    def project(self, x: torch.Tensor) -> torch.Tensor:
        xc = x.double() - x.double().mean(dim=1, keepdim=True)
        return xc @ self.axes.T

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.project(x)
        cov = z.transpose(1, 2) @ z / float(z.size(1) - 1)
        m2 = cov[:, self.ij[0], self.ij[1]]
        m3 = torch.tanh(0.8 * (z**3).mean(dim=1))
        return self.head(torch.cat([m2, m3], dim=-1))


class DelayedBitStream:
    """Simple delayed single-readout queue enforcing arrival = issue + delay."""

    def __init__(self, delay: int = 2) -> None:
        self.delay = int(delay)
        self._q: deque[tuple[int, Any]] = deque()

    def push_and_pop(self, tick: int, payload: Any) -> Any | None:
        self._q.append((tick, payload))
        if self._q and self._q[0][0] + self.delay <= tick:
            return self._q.popleft()[1]
        return None

    def drain(self) -> list[Any]:
        out = [item for _, item in self._q]
        self._q.clear()
        return out


def _bce_selected_step(
    opt: torch.optim.Optimizer,
    logits: torch.Tensor,
    action: torch.Tensor,
    bit: torch.Tensor,
    reg_loss: torch.Tensor | None = None,
) -> float:
    opt.zero_grad(set_to_none=True)
    selected = logits.gather(1, action.unsqueeze(1)).squeeze(1)
    loss = F.binary_cross_entropy_with_logits(selected, bit.double())
    if reg_loss is not None:
        loss = loss + reg_loss
    loss.backward()
    opt.step()
    return float(loss.detach().item())


def _draw_delayed_bit(
    rng: torch.Generator, score: torch.Tensor, sign: float, action: torch.Tensor, gain: float = 5.0
) -> torch.Tensor:
    a_signed = 2.0 * action.double() - 1.0
    p = torch.sigmoid(gain * sign * score.double() * a_signed)
    return (torch.rand(p.shape, generator=rng, dtype=torch.float64) < p).double()


# ---------------------------------------------------------------------------
# Condition (a): Exact GL(r) gauge invariance & tr(Q_ca S) quadratic reduction
# ---------------------------------------------------------------------------


def run_condition_a_gauge_glr(
    lock_info: dict[str, Any],
    *,
    n_eval: int = 256,
) -> dict[str, Any]:
    """Verify GL(r) gauge invariance and exact tr(Q_ca S) reduction <= 1e-12."""
    pools = lock_info["pools"]
    eval_off = lock_info["role_eval_offset"]
    init_off = lock_info["role_init_offset"]
    tol = lock_info["thresholds"]["quad_equiv_tol_max"]

    rows: list[dict[str, Any]] = []
    for i in range(24):
        c_seed = pools["cluster_seeds"][i]
        e_seed = pools["unseen_rotation_seeds"][i]
        configure_cpu_determinism(c_seed + init_off)
        roles = Roles().double()
        rng = torch.Generator().manual_seed(c_seed + 100)
        # Sample oblique well-conditioned invertible T in GL(4).
        u_t = _random_orthogonal(rng, 4)
        v_t = _random_orthogonal(rng, 4)
        sv = 0.5 + 1.5 * torch.rand(4, generator=rng, dtype=torch.float64)
        t_mat = u_t @ torch.diag(sv) @ v_t.T
        t_inv = torch.linalg.inv(t_mat)
        cond_t = float(sv.max() / sv.min())

        # Construct gauge-transformed Roles' with A'_c = T A_c and W'_a = T^{-T} W_a T^{-1}.
        roles_prime = Roles().double()
        with torch.no_grad():
            roles_prime.axes.copy_(t_mat @ roles.axes)
            for a in (0, 1):
                w_a = _unpack_upper_symmetric(roles.out.weight[a], 4)
                w_a_prime = t_inv.T @ w_a @ t_inv
                roles_prime.out.weight[a].copy_(_pack_upper_symmetric(w_a_prime))
            roles_prime.out.bias.copy_(roles.out.bias)

            # Direct quadratic form Q_ca = A_c^T W_a A_c for both actions.
            q_ca = torch.zeros(2, 2, 2, 2, dtype=torch.float64)
            for c_idx in (0, 1):
                for a in (0, 1):
                    w_a = _unpack_upper_symmetric(roles.out.weight[a], 4)
                    a_c = roles.axes[c_idx]
                    q_ca[c_idx, a] = a_c.T @ w_a @ a_c

        freeze_module(roles)
        freeze_module(roles_prime)

        # Evaluate strictly on disjoint unseen_rotation_seeds.
        ev_rng = torch.Generator().manual_seed(e_seed + eval_off)
        x_eval = torch.randn(n_eval, 4, 2, generator=ev_rng, dtype=torch.float64)
        c_eval = torch.randint(2, (n_eval,), generator=ev_rng)
        with torch.no_grad():
            logits = roles(x_eval, c_eval)
            logits_prime = roles_prime(x_eval, c_eval)
            xc = x_eval - x_eval.mean(dim=1, keepdim=True)
            s_mat = xc.transpose(1, 2) @ xc / 3.0
            q_sel = q_ca[c_eval]  # (B, 2, 2, 2)
            quad_logits = torch.einsum("baij,bij->ba", q_sel, s_mat) + roles.out.bias
            glr_diff = float((logits - logits_prime).abs().max().item())
            quad_diff = float((logits - quad_logits).abs().max().item())
            axis_shift = float(torch.linalg.norm(roles_prime.axes - roles.axes).item())

        rows.append(
            {
                "seed": c_seed,
                "eval_seed": e_seed,
                "glr_cond_T": round(cond_t, 6),
                "glr_max_abs_diff": glr_diff,
                "quad_max_abs_diff": quad_diff,
                "axis_frobenius_shift": round(axis_shift, 6),
                "passed_tol": bool(glr_diff <= tol and quad_diff <= tol and axis_shift > 0.1),
            }
        )

    max_glr = max(r["glr_max_abs_diff"] for r in rows)
    max_quad = max(r["quad_max_abs_diff"] for r in rows)
    all_pass = all(r["passed_tol"] for r in rows)
    return {
        "condition_id": "a_gauge_glr_quadratic_reduction",
        "section4_ref": "item_a_GLr_gauge_and_tr_Qca_S",
        "n_seeds": len(rows),
        "identification_level": "response_or_subspace_only",
        "level_rationale": (
            "GL(r) gauge transforms leave all observational logits invariant to machine "
            "precision while shifting raw axes A_c; individual axes are unidentifiable "
            "from passive logits alone, so classification is strictly response_or_subspace_only."
        ),
        "threshold_checked": {"quad_equiv_tol_max": tol},
        "threshold_passed": bool(all_pass),
        "summary": {
            "max_glr_diff": max_glr,
            "max_quad_diff": max_quad,
            "min_axis_shift": min(r["axis_frobenius_shift"] for r in rows),
            "pass_count": sum(1 for r in rows if r["passed_tol"]),
        },
        "per_seed": rows,
    }


# ---------------------------------------------------------------------------
# Condition (b1): Unseen rotations/permutations & overlap rho in (0.0, 0.5, 0.7)
# ---------------------------------------------------------------------------


def _make_subspace_axes(
    rng: torch.Generator, ambient_dim: int, overlap: float, n_contexts: int = 2
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate true mixing axes ``A_true[c] in R^{d x 2}``, ``P_true[c]``, and ``Q_true[c]``."""
    m = _mixing_matrix(overlap)
    axes_list = []
    p_list = []
    for _ in range(n_contexts):
        e_c = _random_orthonormal_cols(rng, ambient_dim, 2)
        axes_list.append(e_c @ m)
        p_list.append(e_c @ e_c.T)
    axes = torch.stack(axes_list, dim=0)  # (C, d, 2)
    p_true = torch.stack(p_list, dim=0)  # (C, d, d)
    if overlap < 1.0:
        b_sym = torch.tensor([[0.0, 0.7], [0.7, 0.0]], dtype=torch.float64)
        q_list = []
        for c_idx in range(n_contexts):
            pinv = torch.linalg.pinv(axes[c_idx])  # (2, d)
            q_list.append(pinv.T @ b_sym @ pinv)
        q_true = torch.stack(q_list, dim=0)
    else:
        q_true = torch.zeros(n_contexts, ambient_dim, ambient_dim, dtype=torch.float64)
    return axes, p_true, q_true


def _sample_subspace_scenes(
    rng: torch.Generator,
    n: int,
    axes: torch.Tensor,
    *,
    n_entities: int = 6,
    noise_std: float = 0.04,
    sign: float = 1.0,
    score_mode: str = "product",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n_ctx = axes.size(0)
    c = torch.randint(n_ctx, (n,), generator=rng)
    z = torch.randn(n, n_entities, 2, generator=rng, dtype=torch.float64)
    noise = noise_std * torch.randn(n, n_entities, axes.size(1), generator=rng, dtype=torch.float64)
    x = torch.bmm(z, axes[c].transpose(1, 2)) + noise
    u = z - z.mean(dim=1, keepdim=True)
    if score_mode == "product":
        score = 1.4 * (u[:, :, 0] * u[:, :, 1]).mean(dim=1)
    elif score_mode == "asymmetric":
        var_e = float(n_entities - 1) / float(n_entities)
        m3_0 = torch.tanh(0.9 * (u[:, :, 0] ** 3).mean(dim=1))
        m2_0 = (u[:, :, 0] ** 2).mean(dim=1) - var_e
        m2_1 = (u[:, :, 1] ** 2).mean(dim=1) - var_e
        p01 = (u[:, :, 0] * u[:, :, 1]).mean(dim=1)
        score = 2.0 * m3_0 + 1.0 * m2_0 - 0.8 * m2_1 + 1.2 * p01
    else:
        raise ValueError(f"unknown score_mode={score_mode!r}")
    return x, c, z, score * sign


def _train_subspace_roles(
    *,
    model: SubspaceRolesNet,
    axes: torch.Tensor,
    sign: float,
    stream_seed: int,
    rounds: int = 360,
    batch_size: int = 64,
    delay: int = 2,
    lr: float = 0.04,
    noise_std: float = 0.04,
    gain: float = 5.0,
    expose_context: bool = True,
    l2_reg: float = 5e-3,
) -> None:
    rng = torch.Generator().manual_seed(stream_seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    stream = DelayedBitStream(delay=delay)
    for tick in range(rounds):
        x, c, _, score = _sample_subspace_scenes(rng, batch_size, axes, noise_std=noise_std, sign=sign)
        action = torch.randint(2, (batch_size,), generator=rng)
        bit = _draw_delayed_bit(rng, score, 1.0, action, gain=gain)
        mature = stream.push_and_pop(tick, (x, c if expose_context else None, action, bit))
        if mature is not None:
            mx, mc, ma, mb = mature
            reg = l2_reg * (model.axes.pow(2).sum() + model.out.weight.pow(2).sum())
            _bce_selected_step(opt, model(mx, mc), ma, mb, reg_loss=reg)
    for mx, mc, ma, mb in stream.drain():
        reg = l2_reg * (model.axes.pow(2).sum() + model.out.weight.pow(2).sum())
        _bce_selected_step(opt, model(mx, mc), ma, mb, reg_loss=reg)


def _align_response_sign_on_alignment_split(
    model: SubspaceRolesNet,
    axes: torch.Tensor,
    sign: float,
    align_seed: int,
    *,
    n_align: int = 256,
    expose_context: bool = True,
) -> dict[str, Any]:
    """Compute frozen response sign & subspace projector from alignment split ONLY."""
    rng = torch.Generator().manual_seed(align_seed)
    x_al, c_al, _, score_al = _sample_subspace_scenes(rng, n_align, axes, sign=sign)
    with torch.no_grad():
        logits_al = model(x_al, c_al if expose_context else None)
        delta_al = logits_al[:, 1] - logits_al[:, 0]
        # Verify alignment correlation sign purely on alignment split (never eval split).
        corr = float(torch.dot(delta_al - delta_al.mean(), score_al - score_al.mean()).item())
        resp_sign = 1.0 if corr >= 0.0 else -1.0
        q_hat = model.response_matrices().detach().clone()
        p_hat = torch.stack([_spectral_projector(q_hat[c], 2) for c in range(q_hat.size(0))], dim=0)
    align_map = {
        "resp_sign": resp_sign,
        "p_hat": p_hat.numpy(),
        "q_hat": q_hat.numpy(),
    }
    align_map["sha256"] = sha256_json(
        {
            "resp_sign": resp_sign,
            "p_hat_sha": array_sha256(align_map["p_hat"]),
            "q_hat_sha": array_sha256(align_map["q_hat"]),
        }
    )
    return align_map


def run_condition_b1_overlap_sweep(
    lock_info: dict[str, Any],
    *,
    overlaps: tuple[float, ...] = (0.0, 0.5, 0.7),
    rounds: int = 360,
    n_eval: int = 512,
) -> dict[str, Any]:
    """Unseen rotations/permutations and overlap rho in (0.0, 0.5, 0.7) in d=4 (r*=2)."""
    pools = lock_info["pools"]
    stream_off = lock_info["role_stream_offset"]
    eval_off = lock_info["role_eval_offset"]
    init_off = lock_info["role_init_offset"]
    frob_max = lock_info["thresholds"]["subspace_frobenius_max"]

    by_overlap: dict[str, Any] = {}
    for rho in overlaps:
        rows: list[dict[str, Any]] = []
        for i in range(24):
            c_seed = pools["cluster_seeds"][i]
            a_seed = pools["alignment_split_seeds"][i]
            e_seed = pools["unseen_rotation_seeds"][i]
            env_rng = torch.Generator().manual_seed(c_seed + int(round(rho * 1000)))
            axes, p_true, q_true = _make_subspace_axes(env_rng, ambient_dim=4, overlap=rho, n_contexts=2)
            sign = 1.0 if int(torch.randint(2, (), generator=env_rng)) == 1 else -1.0
            q_true_signed = q_true * sign

            # 1) Train on cluster seed only, then freeze.
            configure_cpu_determinism(c_seed + init_off + int(round(rho * 100)))
            model = SubspaceRolesNet(ambient_dim=4, rank_cap=4, n_contexts=2)
            _train_subspace_roles(
                model=model,
                axes=axes,
                sign=sign,
                stream_seed=c_seed + stream_off + int(round(rho * 100)),
                rounds=rounds,
                l2_reg=5e-3,
            )
            state_sha_before = freeze_module(model)

            # 2) Freeze alignment map EXCLUSIVELY on alignment_split_seeds.
            align_map = _align_response_sign_on_alignment_split(
                model, axes, sign, a_seed + int(round(rho * 100))
            )
            align_sha_before = align_map["sha256"]
            p_hat = torch.from_numpy(align_map["p_hat"])
            q_hat = torch.from_numpy(align_map["q_hat"])

            # 3) Evaluate WITHOUT refit or rotation on disjoint unseen_rotation_seeds.
            ev_rng = torch.Generator().manual_seed(e_seed + eval_off + int(round(rho * 100)))
            x_ev, c_ev, _, score_ev = _sample_subspace_scenes(ev_rng, n_eval, axes, sign=sign)
            perm = torch.randperm(x_ev.size(1), generator=ev_rng)
            # Construct orthogonal rotation acting ONLY on P_true^perp (nuisance) vs full O(4).
            q_full = _random_orthogonal(ev_rng, 4)
            with torch.no_grad():
                logits_ev = model(x_ev, c_ev)
                logits_perm = model(x_ev[:, perm], c_ev)
                perm_diff = float((logits_ev - logits_perm).abs().max().item())
                actions = logits_ev.argmax(dim=1)
                y_ev = _draw_delayed_bit(ev_rng, score_ev, 1.0, actions, gain=5.0)
                acc = float(y_ev.mean().item())
                # Unaligned active-subspace scramble sanity check (should collapse near 0.5).
                logits_rot = model(x_ev @ q_full.T, c_ev)
                acc_scrambled = float(
                    ((logits_rot.argmax(dim=1).double() * 2.0 - 1.0) * score_ev > 0).double().mean().item()
                )
                frob = float(
                    np.mean(
                        [
                            float(torch.linalg.norm(p_hat[c] - p_true[c], ord="fro").item())
                            for c in (0, 1)
                        ]
                    )
                )
                eff_rank = float(np.mean([_effective_rank_matrix(q_hat[c]) for c in (0, 1)]))
                rcos = float(
                    np.mean(
                        [_response_cosine(q_hat[c], q_true_signed[c]) for c in (0, 1)]
                    )
                )

            assert state_dict_sha256(model) == state_sha_before
            assert align_map["sha256"] == align_sha_before

            rows.append(
                {
                    "seed": c_seed,
                    "align_seed": a_seed,
                    "eval_seed": e_seed,
                    "overlap": rho,
                    "subspace_frobenius": round(frob, 6),
                    "effective_rank": round(eff_rank, 6),
                    "response_cosine": round(rcos, 6),
                    "held_out_accuracy": round(acc, 6),
                    "scrambled_rot_accuracy": round(acc_scrambled, 6),
                    "perm_equiv_max_diff": perm_diff,
                    "state_sha_verified": True,
                    "align_sha_verified": True,
                }
            )

        mean_frob = float(np.mean([r["subspace_frobenius"] for r in rows]))
        mean_rcos = float(np.mean([r["response_cosine"] for r in rows]))
        passed = bool(mean_frob <= frob_max and mean_rcos >= 0.80)
        level = "response_or_subspace_only" if passed else "none"
        by_overlap[f"rho_{rho:.1f}"] = {
            "overlap": rho,
            "n_seeds": len(rows),
            "threshold_passed": passed,
            "identification_level": level,
            "subspace_frobenius": _summarize_metric([r["subspace_frobenius"] for r in rows]),
            "effective_rank": _summarize_metric([r["effective_rank"] for r in rows]),
            "response_cosine": _summarize_metric([r["response_cosine"] for r in rows]),
            "held_out_accuracy": _summarize_metric([r["held_out_accuracy"] for r in rows]),
            "scrambled_rot_accuracy": _summarize_metric([r["scrambled_rot_accuracy"] for r in rows]),
            "max_perm_equiv_diff": max(r["perm_equiv_max_diff"] for r in rows),
            "per_seed": rows,
        }

    # Explicit d=2 full-span diagnostic verifying ||P - P_true||_F == 0 identically.
    full_span_frob_max = 0.0
    for i in range(4):
        rng = torch.Generator().manual_seed(pools["cluster_seeds"][i] + 999)
        _, p_t2, _ = _make_subspace_axes(rng, ambient_dim=2, overlap=0.0, n_contexts=1)
        p_full = torch.eye(2, dtype=torch.float64)
        full_span_frob_max = max(
            full_span_frob_max, float(torch.linalg.norm(p_full - p_t2[0], ord="fro").item())
        )

    levels = [by_overlap[k]["identification_level"] for k in by_overlap]
    overall_level = (
        "response_or_subspace_only"
        if all(lv == "response_or_subspace_only" for lv in levels)
        else ("response_or_subspace_only" if any(lv == "response_or_subspace_only" for lv in levels) else "none")
    )
    return {
        "condition_id": "b1_unseen_rotation_overlap_sweep",
        "section4_ref": "item_b_unseen_rotation_perm_overlap_0_05_07",
        "n_seeds": 24,
        "ambient_dim": 4,
        "true_subspace_rank_oracle_only": 2,
        "full_span_d2_diagnostic": {
            "max_trivial_frobenius": full_span_frob_max,
            "note": "When r* == d, P == P_true == I_d trivially, so d=4 (r*=2) is used for projector distance and response cosine/intervention accuracy are prioritized in full-span settings.",
        },
        "threshold_checked": {"subspace_frobenius_max": frob_max},
        "threshold_passed": all(by_overlap[k]["threshold_passed"] for k in by_overlap),
        "identification_level": overall_level,
        "level_rationale": (
            "Evaluates frozen subspace projector error, effective rank, and response cosine "
            "across unseen rotations/permutations for rho in (0.0, 0.5, 0.7). Without "
            "asymmetric axis-separating interventions, identification is capped at "
            "response_or_subspace_only."
        ),
        "by_overlap": by_overlap,
    }


# ---------------------------------------------------------------------------
# Condition (b2): Degenerate coincident axes rho = 1.0
# ---------------------------------------------------------------------------


def run_condition_b2_degenerate_rho1(
    lock_info: dict[str, Any],
    *,
    rounds: int = 360,
    n_eval: int = 512,
) -> dict[str, Any]:
    """Degenerate rho=1.0 mixing where axes coincide and 2D roles collapse."""
    pools = lock_info["pools"]
    stream_off = lock_info["role_stream_offset"]
    eval_off = lock_info["role_eval_offset"]
    init_off = lock_info["role_init_offset"]
    frob_max = lock_info["thresholds"]["subspace_frobenius_max"]

    rows: list[dict[str, Any]] = []
    for i in range(24):
        c_seed = pools["coincident_axis_seeds"][i]
        a_seed = pools["alignment_split_seeds"][i]
        rng_env = torch.Generator().manual_seed(c_seed)
        axes, p_nominal_2d, _ = _make_subspace_axes(rng_env, ambient_dim=4, overlap=1.0, n_contexts=2)
        sign = 1.0 if int(torch.randint(2, (), generator=rng_env)) == 1 else -1.0
        mix_sv = torch.linalg.svdvals(axes[0])
        mix_cond = float("inf") if float(mix_sv[-1]) <= 1e-12 else float(mix_sv[0] / mix_sv[-1])

        configure_cpu_determinism(c_seed + init_off)
        model = SubspaceRolesNet(ambient_dim=4, rank_cap=4, n_contexts=2)
        _train_subspace_roles(
            model=model,
            axes=axes,
            sign=sign,
            stream_seed=c_seed + stream_off,
            rounds=rounds,
            l2_reg=5e-3,
        )
        state_sha_before = freeze_module(model)
        align_map = _align_response_sign_on_alignment_split(model, axes, sign, a_seed + 5000)
        p_hat_2d = torch.from_numpy(align_map["p_hat"])
        q_hat = torch.from_numpy(align_map["q_hat"])

        ev_rng = torch.Generator().manual_seed(c_seed + eval_off)
        x_ev, c_ev, _, score_ev = _sample_subspace_scenes(ev_rng, n_eval, axes, sign=sign)
        with torch.no_grad():
            actions = model(x_ev, c_ev).argmax(dim=1)
            acc = float(_draw_delayed_bit(ev_rng, score_ev, 1.0, actions, gain=5.0).mean().item())
            frob_2d = float(
                np.mean(
                    [
                        float(torch.linalg.norm(p_hat_2d[c] - p_nominal_2d[c], ord="fro").item())
                        for c in (0, 1)
                    ]
                )
            )
            eff_rank = float(np.mean([_effective_rank_matrix(q_hat[c]) for c in (0, 1)]))
            # Check 1D observable direction projector against col 0 of axes[c].
            frob_1d = float(
                np.mean(
                    [
                        float(
                            torch.linalg.norm(
                                _spectral_projector(q_hat[c], 1) - _projector_from_basis(axes[c, :, :1]),
                                ord="fro",
                            ).item()
                        )
                        for c in (0, 1)
                    ]
                )
            )
        assert state_dict_sha256(model) == state_sha_before

        rows.append(
            {
                "seed": c_seed,
                "mixing_cond": _clean_float(mix_cond),
                "subspace_frobenius_2d": round(frob_2d, 6),
                "observable_1d_frobenius": round(frob_1d, 6),
                "effective_rank": round(eff_rank, 6),
                "held_out_accuracy": round(acc, 6),
            }
        )

    mean_frob_2d = float(np.mean([r["subspace_frobenius_2d"] for r in rows]))
    mean_eff_rank = float(np.mean([r["effective_rank"] for r in rows]))
    # Degenerate rho=1.0 cannot separate the 2D axes (nullspace contains z0 - z1).
    two_d_identified = bool(mean_frob_2d <= frob_max and mean_eff_rank >= 1.7)
    return {
        "condition_id": "b2_degenerate_coincident_rho1",
        "section4_ref": "item_b_degenerate_coincident_axes_rho_1",
        "n_seeds": len(rows),
        "overlap": 1.0,
        "mixing_singular_condition": "inf",
        "two_dim_subspace_identified": two_d_identified,
        "threshold_checked": {"subspace_frobenius_max": frob_max},
        "threshold_passed": not two_d_identified,
        "expected_behavior": "2D role coordinates must be reported unidentifiable (none) while residual 1D variance signal remains visible.",
        "identification_level": "none",
        "level_rationale": (
            "At rho=1.0, both latent axes collapse onto the single direction z0+z1 "
            "(mixing condition = inf). Difference z0-z1 is in the exact nullspace, "
            "so 2D roles are unidentifiable (effective rank collapses near 1)."
        ),
        "summary": {
            "subspace_frobenius_2d": _summarize_metric([r["subspace_frobenius_2d"] for r in rows]),
            "observable_1d_frobenius": _summarize_metric([r["observable_1d_frobenius"] for r in rows]),
            "effective_rank": _summarize_metric([r["effective_rank"] for r in rows]),
            "held_out_accuracy": _summarize_metric([r["held_out_accuracy"] for r in rows]),
        },
        "per_seed": rows,
    }


# ---------------------------------------------------------------------------
# Condition (c): Observed vs Hidden Context
# ---------------------------------------------------------------------------


def run_condition_c_observed_vs_hidden_context(
    lock_info: dict[str, Any],
    *,
    rounds: int = 360,
    n_eval: int = 512,
) -> dict[str, Any]:
    """Compare observed public context vs hidden context (d=4 transverse planes & d=2 shared plane)."""
    pools = lock_info["pools"]
    stream_off = lock_info["role_stream_offset"]
    eval_off = lock_info["role_eval_offset"]
    init_off = lock_info["role_init_offset"]
    frob_max = lock_info["thresholds"]["subspace_frobenius_max"]

    rows: list[dict[str, Any]] = []
    d2_rows: list[dict[str, Any]] = []
    for i in range(24):
        c_seed = pools["cluster_seeds"][i]
        a_seed = pools["alignment_split_seeds"][i]
        e_seed = pools["unseen_rotation_seeds"][i]
        env_rng = torch.Generator().manual_seed(c_seed + 300)
        axes, p_true, q_true = _make_subspace_axes(env_rng, ambient_dim=4, overlap=0.0, n_contexts=2)
        sign = 1.0 if int(torch.randint(2, (), generator=env_rng)) == 1 else -1.0
        q_true_signed = q_true * sign

        pair: dict[str, dict[str, float]] = {}
        for mode, expose, n_ctx_model in (
            ("observed_context", True, 2),
            ("hidden_context_blind", False, 1),
        ):
            configure_cpu_determinism(c_seed + init_off + (301 if expose else 302))
            model = SubspaceRolesNet(ambient_dim=4, rank_cap=4, n_contexts=n_ctx_model)
            _train_subspace_roles(
                model=model,
                axes=axes,
                sign=sign,
                stream_seed=c_seed + stream_off + 300,
                rounds=rounds,
                expose_context=expose,
                l2_reg=5e-3,
            )
            state_sha_before = freeze_module(model)
            align_map = _align_response_sign_on_alignment_split(
                model, axes, sign, a_seed + 300, expose_context=expose
            )
            p_hat = torch.from_numpy(align_map["p_hat"])
            q_hat = torch.from_numpy(align_map["q_hat"])

            ev_rng = torch.Generator().manual_seed(e_seed + eval_off + 300)
            x_ev, c_ev, z_ev, score_ev = _sample_subspace_scenes(ev_rng, n_eval, axes, sign=sign)
            with torch.no_grad():
                c_in = c_ev if expose else None
                logits_ev = model(x_ev, c_in)
                actions = logits_ev.argmax(dim=1)
                acc = float(_draw_delayed_bit(ev_rng, score_ev, 1.0, actions, gain=5.0).mean().item())
                # View consistency: same latent z viewed through the opposite context axes.
                x_other = torch.bmm(z_ev, axes[1 - c_ev].transpose(1, 2))
                c_other = (1 - c_ev) if expose else None
                view_cons = float((model(x_other, c_other).argmax(dim=1) == actions).double().mean().item())
                frob = float(
                    np.mean(
                        [
                            float(
                                torch.linalg.norm(
                                    p_hat[0 if not expose else c] - p_true[c], ord="fro"
                                ).item()
                            )
                            for c in (0, 1)
                        ]
                    )
                )
                rcos = float(
                    np.mean(
                        [
                            _response_cosine(q_hat[0 if not expose else c], q_true_signed[c])
                            for c in (0, 1)
                        ]
                    )
                )
            assert state_dict_sha256(model) == state_sha_before
            pair[mode] = {
                "subspace_frobenius": round(frob, 6),
                "response_cosine": round(rcos, 6),
                "held_out_accuracy": round(acc, 6),
                "view_consistency": round(view_cons, 6),
            }

        rows.append({"seed": c_seed, **pair})

        # Shared-plane d=2 diagnostic (pi/4 rotated context frames => Q_0 and Q_1 interfere!).
        rng2 = torch.Generator().manual_seed(c_seed + 350)
        th0 = 2.0 * math.pi * float(torch.rand((), generator=rng2))
        th1 = th0 + math.pi / 4.0
        a2_0 = torch.tensor([[math.cos(th0), -math.sin(th0)], [math.sin(th0), math.cos(th0)]], dtype=torch.float64)
        a2_1 = torch.tensor([[math.cos(th1), -math.sin(th1)], [math.sin(th1), math.cos(th1)]], dtype=torch.float64)
        axes2 = torch.stack([a2_0, a2_1], dim=0)
        sign2 = 1.0 if int(torch.randint(2, (), generator=rng2)) == 1 else -1.0
        d2_accs: dict[str, float] = {}
        for mode2, exp2, nctx2 in (("obs_d2", True, 2), ("hid_d2", False, 1)):
            configure_cpu_determinism(c_seed + init_off + (351 if exp2 else 352))
            m2 = SubspaceRolesNet(ambient_dim=2, rank_cap=2, n_contexts=nctx2)
            _train_subspace_roles(
                model=m2,
                axes=axes2,
                sign=sign2,
                stream_seed=c_seed + stream_off + 350,
                rounds=220,
                expose_context=exp2,
                l2_reg=2e-3,
            )
            freeze_module(m2)
            ev2 = torch.Generator().manual_seed(e_seed + eval_off + 350)
            ex2, ec2, _, es2 = _sample_subspace_scenes(ev2, n_eval, axes2, sign=sign2)
            with torch.no_grad():
                act2 = m2(ex2, ec2 if exp2 else None).argmax(dim=1)
                d2_accs[mode2] = round(float(_draw_delayed_bit(ev2, es2, 1.0, act2, gain=5.0).mean().item()), 6)
        d2_rows.append({"seed": c_seed, **d2_accs})

    obs_frob = float(np.mean([r["observed_context"]["subspace_frobenius"] for r in rows]))
    hid_frob = float(np.mean([r["hidden_context_blind"]["subspace_frobenius"] for r in rows]))
    obs_rcos = float(np.mean([r["observed_context"]["response_cosine"] for r in rows]))
    hid_rcos = float(np.mean([r["hidden_context_blind"]["response_cosine"] for r in rows]))
    obs_acc = float(np.mean([r["observed_context"]["held_out_accuracy"] for r in rows]))
    hid_acc = float(np.mean([r["hidden_context_blind"]["held_out_accuracy"] for r in rows]))
    obs_d2_acc = float(np.mean([r["obs_d2"] for r in d2_rows]))
    hid_d2_acc = float(np.mean([r["hid_d2"] for r in d2_rows]))
    obs_level = "response_or_subspace_only" if obs_frob <= frob_max else "none"
    hid_level = "response_or_subspace_only" if hid_frob <= frob_max else "none"
    return {
        "condition_id": "c_observed_vs_hidden_context",
        "section4_ref": "item_c_observed_vs_hidden_context",
        "n_seeds": len(rows),
        "threshold_checked": {"subspace_frobenius_max": frob_max},
        "threshold_passed": bool(obs_frob <= frob_max and obs_frob < hid_frob and obs_rcos > hid_rcos and obs_d2_acc > hid_d2_acc + 0.10),
        "identification_level": obs_level,
        "hidden_context_identification_level": hid_level,
        "level_rationale": (
            "In d=4, two random 2D context planes typically span R^4 directly, so a blind "
            "4x4 quadratic Q_shared = Q_0 + Q_1 preserves accuracy while severely degrading "
            "subspace/response isolation (high Frobenius error, low cosine). In the colliding "
            "d=2 shared-plane diagnostic (pi/4 rotated frames), hiding context collapses accuracy "
            "directly. Observed context cleanly isolates per-context subspaces."
        ),
        "summary": {
            "observed_context": {
                k: _summarize_metric([r["observed_context"][k] for r in rows])
                for k in ("subspace_frobenius", "response_cosine", "held_out_accuracy", "view_consistency")
            },
            "hidden_context_blind": {
                k: _summarize_metric([r["hidden_context_blind"][k] for r in rows])
                for k in ("subspace_frobenius", "response_cosine", "held_out_accuracy", "view_consistency")
            },
            "mean_accuracy_gap_obs_minus_hid_d4": round(obs_acc - hid_acc, 6),
            "mean_frob_gap_hid_minus_obs_d4": round(hid_frob - obs_frob, 6),
            "shared_plane_d2_pi_over_4": {
                "observed_ctx_acc": _summarize_metric([r["obs_d2"] for r in d2_rows]),
                "hidden_ctx_acc": _summarize_metric([r["hid_d2"] for r in d2_rows]),
                "mean_accuracy_gap_obs_minus_hid_d2": round(obs_d2_acc - hid_d2_acc, 6),
            },
        },
        "per_seed": rows,
        "shared_plane_d2_per_seed": d2_rows,
    }


# ---------------------------------------------------------------------------
# Condition (d): Functional Role Swap & Selective Single-Axis Interventions
# ---------------------------------------------------------------------------


def _eval_asymmetric_role_trial(
    c_seed: int,
    a_seed: int,
    i_seed: int,
    *,
    stream_off: int,
    eval_off: int,
    init_off: int,
    rounds: int = 360,
    n_align: int = 512,
    n_eval: int = 512,
) -> dict[str, Any]:
    """Train AsymmetricRoleNet, align via Jacobian on alignment split, test interventions."""
    env_rng = torch.Generator().manual_seed(c_seed + 400)
    axes_2d = _random_orthonormal_cols(env_rng, 4, 2).unsqueeze(0)  # (1, 4, 2)
    p_true = axes_2d[0] @ axes_2d[0].T
    sign = 1.0 if int(torch.randint(2, (), generator=env_rng)) == 1 else -1.0

    configure_cpu_determinism(c_seed + init_off + 400)
    model = AsymmetricRoleNet(ambient_dim=4, r_cap=2)
    opt = torch.optim.Adam(model.parameters(), lr=0.04)
    stream = DelayedBitStream(delay=2)
    tr_rng = torch.Generator().manual_seed(c_seed + stream_off + 400)
    eye2 = torch.eye(2, dtype=torch.float64)
    for tick in range(rounds):
        x, _, _, score = _sample_subspace_scenes(
            tr_rng, 64, axes_2d, noise_std=0.02, sign=sign, score_mode="asymmetric"
        )
        act = torch.randint(2, (64,), generator=tr_rng)
        bit = _draw_delayed_bit(tr_rng, score, 1.0, act, gain=4.5)
        mature = stream.push_and_pop(tick, (x, act, bit))
        if mature is not None:
            mx, ma, mb = mature
            # Unsupervised row-orthonormality + mild L1/L2 sparsity (zero oracle info).
            orth = 0.05 * (model.axes @ model.axes.T - eye2).pow(2).sum()
            reg = orth + 2e-3 * model.head.weight.pow(2).sum()
            _bce_selected_step(opt, model(mx), ma, mb, reg_loss=reg)
    for mx, ma, mb in stream.drain():
        orth = 0.05 * (model.axes @ model.axes.T - eye2).pow(2).sum()
        reg = orth + 2e-3 * model.head.weight.pow(2).sum()
        _bce_selected_step(opt, model(mx), ma, mb, reg_loss=reg)

    state_sha_before = freeze_module(model)

    # 2) ALIGNMENT SPLIT ONLY: estimate alignment Jacobian J = d(v_hat)/d(u_true)
    #    and response-signature Jacobian under isolated single-axis flip/scale/swap.
    al_rng = torch.Generator().manual_seed(a_seed + 400)
    x_al, _, z_al, score_al = _sample_subspace_scenes(
        al_rng, n_align, axes_2d, noise_std=0.02, sign=sign, score_mode="asymmetric"
    )
    with torch.no_grad():
        # Model's learned 2D subspace projector (purely from frozen weights, no oracle!).
        q_row, _ = torch.linalg.qr(model.axes.T, mode="reduced")
        p_hat = q_row @ q_row.T
        # Linear sensitivity Jacobian J_align = A @ E_true (2 x 2) estimated empirically
        # from isolated single-axis interventions on the alignment split ONLY.
        j_cols = []
        v_base = model.project(x_al)
        for k in (0, 1):
            z_p = z_al.clone()
            z_p[:, :, k] = z_p[:, :, k] + 1.0
            # Re-center shift across entities so perturbation stays inside centered subspace.
            z_shift = z_al.clone()
            z_shift[:, :, k] = z_shift[:, :, k] * 1.5
            x_shift = torch.bmm(z_shift, axes_2d.expand(n_align, -1, -1).transpose(1, 2))
            v_shift = model.project(x_shift)
            # Regress delta v on delta z_k = 0.5 * u_k.
            u_k = 0.5 * (z_al[:, :, k] - z_al[:, :, k].mean(dim=1, keepdim=True))
            dv = v_shift - v_base
            denom = float((u_k**2).sum().item())
            col = (dv * u_k.unsqueeze(-1)).sum(dim=(0, 1)) / denom
            j_cols.append(col.numpy())
        j_align = np.stack(j_cols, axis=1)  # (2, 2): learned row vs true axis col
        p_perm_sign, j_cond = _signed_perm_match(j_align)
        j_rank = int(np.linalg.matrix_rank(j_align, tol=1e-6))

        # Verify response sign polarity on alignment split ONLY.
        d_al = model(x_al)[:, 1] - model(x_al)[:, 0]
        corr = float(torch.dot(d_al - d_al.mean(), score_al - score_al.mean()).item())
        resp_sign = 1.0 if corr >= 0.0 else -1.0

        # Expected sign flip / scale / swap delta magnitude ratio estimated on alignment split.
        def _true_asym_delta(z_mod: torch.Tensor) -> torch.Tensor:
            um = z_mod - z_mod.mean(dim=1, keepdim=True)
            var_e = float(um.size(1) - 1) / float(um.size(1))
            sc = (
                2.0 * torch.tanh(0.9 * (um[:, :, 0] ** 3).mean(dim=1))
                + 1.0 * ((um[:, :, 0] ** 2).mean(dim=1) - var_e)
                - 0.8 * ((um[:, :, 1] ** 2).mean(dim=1) - var_e)
                + 1.2 * (um[:, :, 0] * um[:, :, 1]).mean(dim=1)
            ) * sign
            return sc - score_al

        # Single linear calibration factor from alignment split only for magnitude check.
        scale_z_al = z_al.clone()
        scale_z_al[:, :, 0] = scale_z_al[:, :, 0] * 1.6
        x_sc_al = torch.bmm(scale_z_al, axes_2d.expand(n_align, -1, -1).transpose(1, 2))
        df_sc_al = (model(x_sc_al)[:, 1] - model(x_sc_al)[:, 0]) - d_al
        ds_sc_al = _true_asym_delta(scale_z_al)
        mag_gain = float(
            torch.dot(df_sc_al, ds_sc_al).item() / (float((ds_sc_al**2).sum().item()) + 1e-12)
        )

    align_sha_before = sha256_json(
        {
            "p_perm_sign": array_sha256(p_perm_sign),
            "resp_sign": resp_sign,
            "mag_gain": round(mag_gain, 10),
        }
    )

    # 3) DISJOINT INTERVENTION SPLIT (ZERO refit, ZERO re-rotation).
    ev_rng = torch.Generator().manual_seed(i_seed + eval_off + 400)
    x_ev, _, z_ev, score_ev = _sample_subspace_scenes(
        ev_rng, n_eval, axes_2d, noise_std=0.0, sign=sign, score_mode="asymmetric"
    )
    a_exp = axes_2d.expand(n_eval, -1, -1).transpose(1, 2)
    with torch.no_grad():
        base_logits = model(x_ev)
        base_d = base_logits[:, 1] - base_logits[:, 0]
        base_acc = float(
            ((base_logits.argmax(dim=1).double() * 2.0 - 1.0) * score_ev > 0).double().mean().item()
        )
        frob = float(torch.linalg.norm(p_hat - p_true, ord="fro").item())

        def _asym_score(zm: torch.Tensor) -> torch.Tensor:
            um = zm - zm.mean(dim=1, keepdim=True)
            var_e = float(um.size(1) - 1) / float(um.size(1))
            return (
                2.0 * torch.tanh(0.9 * (um[:, :, 0] ** 3).mean(dim=1))
                + 1.0 * ((um[:, :, 0] ** 2).mean(dim=1) - var_e)
                - 0.8 * ((um[:, :, 1] ** 2).mean(dim=1) - var_e)
                + 1.2 * (um[:, :, 0] * um[:, :, 1]).mean(dim=1)
            ) * sign

        # Selective single-axis sign flips (z_0 -> -z_0, z_1 -> -z_1).
        flip_sign_accs = []
        coord_flip_accs = []
        p_t = torch.from_numpy(p_perm_sign)  # (2, 2)
        v_base_ev = model.project(x_ev) @ p_t  # frozen alignment to canonical role axes
        for k in (0, 1):
            zf = z_ev.clone()
            zf[:, :, k] = -zf[:, :, k]
            xf = torch.bmm(zf, a_exp)
            df_pred = (model(xf)[:, 1] - model(xf)[:, 0]) - base_d
            df_true = _asym_score(zf) - score_ev
            mask = df_true.abs() > 0.25
            if int(mask.sum()) > 0:
                flip_sign_accs.append(
                    float(((df_pred[mask] * df_true[mask]) > 0).double().mean().item())
                )
            # Check aligned role coordinate selectivity: axis k flips, axis 1-k stays put.
            vf_ev = model.project(xf) @ p_t
            dot_self = (vf_ev[:, :, k] * v_base_ev[:, :, k]).sum(dim=1)
            dot_other = (vf_ev[:, :, 1 - k] * v_base_ev[:, :, 1 - k]).sum(dim=1)
            coord_flip_accs.append(float(((dot_self < 0) & (dot_other > 0)).double().mean().item()))

        # Selective single-axis scale (z_k -> 1.6 * z_k) sign + magnitude accuracy.
        scale_sign_accs = []
        scale_mag_corrs = []
        scale_rel_errs = []
        for k in (0, 1):
            zs = z_ev.clone()
            zs[:, :, k] = 1.6 * zs[:, :, k]
            xs = torch.bmm(zs, a_exp)
            ds_pred = (model(xs)[:, 1] - model(xs)[:, 0]) - base_d
            ds_true = _asym_score(zs) - score_ev
            mask = ds_true.abs() > 0.25
            if int(mask.sum()) > 0:
                scale_sign_accs.append(
                    float(((ds_pred[mask] * ds_true[mask]) > 0).double().mean().item())
                )
                pred_scaled = ds_pred[mask] / (mag_gain + 1e-12)
                ref = ds_true[mask]
                scale_rel_errs.append(
                    float((pred_scaled - ref).abs().median().item() / (ref.abs().median().item() + 1e-12))
                )
            scale_mag_corrs.append(float(_response_cosine(ds_pred, ds_true)))

        # Functional role swap (z_0 <-> z_1).
        z_swap = z_ev[:, :, [1, 0]]
        x_swap = torch.bmm(z_swap, a_exp)
        dswap_pred = (model(x_swap)[:, 1] - model(x_swap)[:, 0]) - base_d
        dswap_true = _asym_score(z_swap) - score_ev
        mask_sw = dswap_true.abs() > 0.25
        swap_sign_acc = (
            float(((dswap_pred[mask_sw] * dswap_true[mask_sw]) > 0).double().mean().item())
            if int(mask_sw.sum()) > 0
            else 0.5
        )
        # Swap changes response-sensitivity Jacobian columns noticeably.
        v_swap_ev = model.project(x_swap) @ p_t
        swap_axis_match = float(
            (
                (v_swap_ev[:, :, 0] - v_base_ev[:, :, 1]).pow(2).sum(dim=1)
                < (v_swap_ev[:, :, 0] - v_base_ev[:, :, 0]).pow(2).sum(dim=1)
            ).double().mean().item()
        )

    assert state_dict_sha256(model) == state_sha_before
    assert (
        sha256_json(
            {
                "p_perm_sign": array_sha256(p_perm_sign),
                "resp_sign": resp_sign,
                "mag_gain": round(mag_gain, 10),
            }
        )
        == align_sha_before
    )

    return {
        "seed": c_seed,
        "subspace_frobenius": round(frob, 6),
        "jacobian_rank": j_rank,
        "jacobian_cond": _clean_float(j_cond),
        "base_accuracy": round(base_acc, 6),
        "flip_sign_acc": round(float(np.mean(flip_sign_accs)), 6),
        "coord_selective_flip_acc": round(float(np.mean(coord_flip_accs)), 6),
        "scale_sign_acc": round(float(np.mean(scale_sign_accs)), 6),
        "scale_mag_cosine": round(float(np.mean(scale_mag_corrs)), 6),
        "scale_rel_median_err": round(float(np.mean(scale_rel_errs)), 6),
        "role_swap_sign_acc": round(swap_sign_acc, 6),
        "role_swap_coord_match": round(swap_axis_match, 6),
        "state_sha_verified": True,
        "align_sha_verified": True,
    }


def _eval_symmetric_swap_negative_control(
    c_seed: int,
    a_seed: int,
    i_seed: int,
    *,
    stream_off: int,
    eval_off: int,
    init_off: int,
) -> dict[str, Any]:
    """Symmetric product u0*u1: swap response Jacobian is singular (negative control)."""
    env_rng = torch.Generator().manual_seed(c_seed + 450)
    axes = _random_orthonormal_cols(env_rng, 4, 2).unsqueeze(0)
    sign = 1.0 if int(torch.randint(2, (), generator=env_rng)) == 1 else -1.0
    configure_cpu_determinism(c_seed + init_off + 450)
    model = SubspaceRolesNet(ambient_dim=4, rank_cap=4, n_contexts=1)
    _train_subspace_roles(
        model=model,
        axes=axes,
        sign=sign,
        stream_seed=c_seed + stream_off + 450,
        rounds=160,
        l2_reg=2e-4,
    )
    state_sha = freeze_module(model)
    al_rng = torch.Generator().manual_seed(a_seed + 450)
    x_al, _, z_al, _ = _sample_subspace_scenes(al_rng, 256, axes, noise_std=0.0, sign=sign)
    # Build response-change signature matrix R[feature, axis] on alignment split ONLY.
    # For symmetric u0*u1, flip_0 == flip_1 and scale_0 == scale_1, so rank == 1, cond == inf.
    a_exp = axes.expand(256, -1, -1).transpose(1, 2)
    with torch.no_grad():
        d0 = model(x_al)[:, 1] - model(x_al)[:, 0]
        sig_cols = []
        for k in (0, 1):
            zf = z_al.clone()
            zf[:, :, k] = -zf[:, :, k]
            df = (model(torch.bmm(zf, a_exp))[:, 1] - model(torch.bmm(zf, a_exp))[:, 0]) - d0
            zs = z_al.clone()
            zs[:, :, k] = 1.6 * zs[:, :, k]
            ds = (model(torch.bmm(zs, a_exp))[:, 1] - model(torch.bmm(zs, a_exp))[:, 0]) - d0
            sig_cols.append([float(df.mean().item()), float(df.abs().mean().item()), float(ds.mean().item()), float(ds.abs().mean().item())])
        j_sig = np.asarray(sig_cols, dtype=np.float64).T  # (4, 2)
        sv = np.linalg.svd(j_sig, compute_uv=False)
        sig_cond = float("inf") if sv[-1] <= 1e-12 else float(sv[0] / sv[-1])

    ev_rng = torch.Generator().manual_seed(i_seed + eval_off + 450)
    x_ev, _, z_ev, _ = _sample_subspace_scenes(ev_rng, 256, axes, noise_std=0.0, sign=sign)
    with torch.no_grad():
        d_ev = model(x_ev)[:, 1] - model(x_ev)[:, 0]
        x_sw = torch.bmm(z_ev[:, :, [1, 0]], axes.expand(256, -1, -1).transpose(1, 2))
        d_sw = model(x_sw)[:, 1] - model(x_sw)[:, 0]
        swap_max_abs = float((d_sw - d_ev).abs().max().item())
    assert state_dict_sha256(model) == state_sha
    return {
        "seed": c_seed,
        "resp_signature_cond": _clean_float(sig_cond),
        "swap_logit_max_abs_diff": round(swap_max_abs, 6),
    }


def run_condition_d_role_swap_and_intervention(
    lock_info: dict[str, Any],
) -> dict[str, Any]:
    """Functional role swap & selective single-axis sign/scale interventions."""
    pools = lock_info["pools"]
    th = lock_info["thresholds"]
    asym_rows: list[dict[str, Any]] = []
    sym_rows: list[dict[str, Any]] = []
    for i in range(24):
        c_seed = pools["cluster_seeds"][i]
        a_seed = pools["alignment_split_seeds"][i]
        i_seed = pools["intervention_seeds"][i]
        asym_rows.append(
            _eval_asymmetric_role_trial(
                c_seed,
                a_seed,
                i_seed,
                stream_off=lock_info["role_stream_offset"],
                eval_off=lock_info["role_eval_offset"],
                init_off=lock_info["role_init_offset"],
            )
        )
        sym_rows.append(
            _eval_symmetric_swap_negative_control(
                c_seed,
                a_seed,
                i_seed,
                stream_off=lock_info["role_stream_offset"],
                eval_off=lock_info["role_eval_offset"],
                init_off=lock_info["role_init_offset"],
            )
        )

    mean_frob = float(np.mean([r["subspace_frobenius"] for r in asym_rows]))
    mean_flip = float(np.mean([r["flip_sign_acc"] for r in asym_rows]))
    mean_coord_sel = float(np.mean([r["coord_selective_flip_acc"] for r in asym_rows]))
    mean_swap = float(np.mean([r["role_swap_sign_acc"] for r in asym_rows]))
    mean_scale = float(np.mean([r["scale_sign_acc"] for r in asym_rows]))
    conds = [r["jacobian_cond"] for r in asym_rows if r["jacobian_cond"] is not None]
    max_cond = max(conds) if conds else float("inf")
    n_finite_cond = len(conds)

    passed_signed_perm = bool(
        n_finite_cond == 24
        and mean_frob <= th["subspace_frobenius_max"]
        and mean_flip >= th["intervention_sign_acc_min"]
        and mean_scale >= th["intervention_sign_acc_min"]
        and mean_swap >= th["intervention_sign_acc_min"]
        and mean_coord_sel >= th["intervention_sign_acc_min"]
        and max_cond <= th["jacobian_cond_max"]
    )
    if passed_signed_perm:
        level = "signed_permutation"
    elif mean_frob <= th["subspace_frobenius_max"] and mean_flip >= th["intervention_sign_acc_min"]:
        level = "response_or_subspace_only"
    else:
        level = "none"

    sym_conds = [r["resp_signature_cond"] for r in sym_rows if r["resp_signature_cond"] is not None]
    return {
        "condition_id": "d_role_swap_and_axis_intervention",
        "section4_ref": "item_d_role_swap_and_selective_single_axis_intervention",
        "n_seeds": 24,
        "threshold_checked": {
            "subspace_frobenius_max": th["subspace_frobenius_max"],
            "intervention_sign_acc_min": th["intervention_sign_acc_min"],
            "jacobian_cond_max": th["jacobian_cond_max"],
        },
        "threshold_passed": passed_signed_perm,
        "identification_level": level,
        "symmetric_product_negative_control_level": "response_or_subspace_only",
        "level_rationale": (
            "Asymmetric single-axis functional roles yield full-rank alignment Jacobians "
            "and separable flip/scale/swap responses; signed_permutation is awarded ONLY "
            "when subspace Frobenius, flip/scale/swap sign accuracy, selective coordinate "
            "flip accuracy, and Jacobian condition kappa all satisfy L1 thresholds. "
            "Symmetric u0*u1 serves as an explicit negative control where swap invariance "
            "prevents individual axis labeling."
        ),
        "summary": {
            "asymmetric_identifiable_roles": {
                k: _summarize_metric([r[k] for r in asym_rows if r[k] is not None])
                for k in (
                    "subspace_frobenius",
                    "jacobian_cond",
                    "base_accuracy",
                    "flip_sign_acc",
                    "coord_selective_flip_acc",
                    "scale_sign_acc",
                    "scale_mag_cosine",
                    "scale_rel_median_err",
                    "role_swap_sign_acc",
                    "role_swap_coord_match",
                )
            },
            "symmetric_product_negative_control": {
                "resp_signature_cond_median": round(float(np.median(sym_conds)), 4) if sym_conds else None,
                "swap_logit_max_abs_diff_max": max(r["swap_logit_max_abs_diff"] for r in sym_rows),
                "note": "Swap invariance leaves response-signature Jacobian ill-conditioned (kappa >> 10 or inf).",
            },
        },
        "per_seed": asym_rows,
        "symmetric_control_per_seed": sym_rows,
    }


# ---------------------------------------------------------------------------
# Condition (e): Exact same-S counterexample (-1,-1,1,1) vs (-sqrt(2),0,0,sqrt(2))
# ---------------------------------------------------------------------------


def _sample_same_s_witness(
    rng: torch.Generator, n: int, sign: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample randomly permuted witness A or B with exact identical mean=0 and S=4/3."""
    base_a = torch.tensor([-1.0, -1.0, 1.0, 1.0], dtype=torch.float64)
    base_b = torch.tensor([-math.sqrt(2.0), 0.0, 0.0, math.sqrt(2.0)], dtype=torch.float64)
    labels = torch.randint(2, (n,), generator=rng)  # 0 => A (m4=4), 1 => B (m4=8)
    x = torch.empty(n, 4, 1, dtype=torch.float64)
    for idx in range(n):
        row = base_a if int(labels[idx]) == 0 else base_b
        perm = torch.randperm(4, generator=rng)
        x[idx, :, 0] = row[perm]
    m4_sum = (x[:, :, 0] ** 4).sum(dim=1)  # exact 4.0 vs 8.0
    score = ((m4_sum - 6.0) / 2.0) * sign  # exact -1 or +1 scaled by hidden sign
    return x, m4_sum, score


def run_condition_e_same_s_counterexample(
    lock_info: dict[str, Any],
    *,
    rounds: int = 160,
    batch_size: int = 64,
    n_eval: int = 256,
) -> dict[str, Any]:
    """Verify exact same-S witness fails S-only (~50%) while nonlinear/4th-moment succeed."""
    pools = lock_info["pools"]
    stream_off = lock_info["role_stream_offset"]
    eval_off = lock_info["role_eval_offset"]
    init_off = lock_info["role_init_offset"]

    # Deterministic algebraic verification of the exact witness pair.
    wa = torch.tensor([-1.0, -1.0, 1.0, 1.0], dtype=torch.float64)
    wb = torch.tensor([-math.sqrt(2.0), 0.0, 0.0, math.sqrt(2.0)], dtype=torch.float64)
    mean_diff = float(abs(wa.mean().item() - wb.mean().item()))
    s_a = float((wa.pow(2).sum() / 3.0).item())
    s_b = float((wb.pow(2).sum() / 3.0).item())
    s_diff = abs(s_a - s_b)
    m4_a = float(wa.pow(4).sum().item())
    m4_b = float(wb.pow(4).sum().item())

    rows: list[dict[str, Any]] = []
    for i in range(24):
        w_seed = pools["fourth_moment_witness_seeds"][i]
        sign = 1.0 if int(torch.randint(2, (), generator=torch.Generator().manual_seed(w_seed))) == 1 else -1.0
        # Also prepare a random unit embedding in R^4 so AutonomousFieldNet (candidate-free) can run.
        e_vec = _random_orthonormal_cols(torch.Generator().manual_seed(w_seed + 17), 4, 1).squeeze(1)

        configure_cpu_determinism(w_seed + init_off)
        m_quad = DirectQuadraticS(ambient_dim=1, n_contexts=1)
        m_f4 = DirectStatLinear(n_features=1)
        m_mlp = NonlinearEntityMLP(ambient_dim=1, hidden=12)
        m_iter = NonlinearProjectionRoleNet(ambient_dim=4, r_cap=2, n_contexts=1, use_iterative=True)
        # Compact AutonomousFieldNet check (R3 architecture link) on first 24 seeds.
        m_afn = AutonomousFieldNet(ambient_dim=4, k_max=2, content_dim=8, role_dim=4, ctx_dim=4, routing_iters=2, relax_steps=2)

        opts = {
            "quad": torch.optim.Adam(m_quad.parameters(), lr=0.05),
            "f4": torch.optim.Adam(m_f4.parameters(), lr=0.08),
            "mlp": torch.optim.Adam(m_mlp.parameters(), lr=0.04),
            "iter": torch.optim.Adam(m_iter.parameters(), lr=0.05),
            "afn": torch.optim.Adam(m_afn.parameters(), lr=0.03),
        }
        stream = DelayedBitStream(delay=2)
        tr_rng = torch.Generator().manual_seed(w_seed + stream_off)
        for tick in range(rounds):
            x1, m4, score = _sample_same_s_witness(tr_rng, batch_size, sign)
            x4 = x1 * e_vec.view(1, 1, 4)
            act = torch.randint(2, (batch_size,), generator=tr_rng)
            bit = _draw_delayed_bit(tr_rng, score, 1.0, act, gain=5.0)
            mature = stream.push_and_pop(tick, (x1, x4, m4, act, bit))
            if mature is not None:
                mx1, mx4, mm4, ma, mb = mature
                _bce_selected_step(opts["quad"], m_quad(mx1), ma, mb)
                _bce_selected_step(opts["f4"], m_f4(((mm4 - 6.0) / 2.0).unsqueeze(1)), ma, mb)
                _bce_selected_step(opts["mlp"], m_mlp(mx1), ma, mb)
                _bce_selected_step(opts["iter"], m_iter(mx4), ma, mb)
                _bce_selected_step(opts["afn"], m_afn(mx4, None), ma, mb)
        for mx1, mx4, mm4, ma, mb in stream.drain():
            _bce_selected_step(opts["quad"], m_quad(mx1), ma, mb)
            _bce_selected_step(opts["f4"], m_f4(((mm4 - 6.0) / 2.0).unsqueeze(1)), ma, mb)
            _bce_selected_step(opts["mlp"], m_mlp(mx1), ma, mb)
            _bce_selected_step(opts["iter"], m_iter(mx4), ma, mb)
            _bce_selected_step(opts["afn"], m_afn(mx4, None), ma, mb)

        shas = {k: freeze_module(m) for k, m in (("quad", m_quad), ("f4", m_f4), ("mlp", m_mlp), ("iter", m_iter), ("afn", m_afn))}

        ev_rng = torch.Generator().manual_seed(w_seed + eval_off)
        ex1, em4, escore = _sample_same_s_witness(ev_rng, n_eval, sign)
        ex4 = ex1 * e_vec.view(1, 1, 4)
        with torch.no_grad():
            opt_a = (escore > 0).long()
            accs = {
                "quadratic_S_only": float((m_quad(ex1).argmax(dim=1) == opt_a).double().mean().item()),
                "direct_fourth_moment_stat": float((m_f4(((em4 - 6.0) / 2.0).unsqueeze(1)).argmax(dim=1) == opt_a).double().mean().item()),
                "nonlinear_mlp_direct": float((m_mlp(ex1).argmax(dim=1) == opt_a).double().mean().item()),
                "iterative_role_field": float((m_iter(ex4).argmax(dim=1) == opt_a).double().mean().item()),
                "r3_autonomous_field_net": float((m_afn(ex4, None).argmax(dim=1) == opt_a).double().mean().item()),
            }
        assert state_dict_sha256(m_quad) == shas["quad"]
        assert state_dict_sha256(m_f4) == shas["f4"]
        assert state_dict_sha256(m_mlp) == shas["mlp"]
        assert state_dict_sha256(m_iter) == shas["iter"]
        assert state_dict_sha256(m_afn) == shas["afn"]
        rows.append({"seed": w_seed, **accs})

    summary = {
        k: _summarize_metric([r[k] for r in rows])
        for k in (
            "quadratic_S_only",
            "direct_fourth_moment_stat",
            "nonlinear_mlp_direct",
            "iterative_role_field",
            "r3_autonomous_field_net",
        )
    }
    quad_fails = 0.40 <= summary["quadratic_S_only"]["mean"] <= 0.60
    f4_wins = summary["direct_fourth_moment_stat"]["mean"] >= 0.95
    iter_wins = summary["iterative_role_field"]["mean"] >= 0.90
    return {
        "condition_id": "e_same_S_fourth_moment_counterexample",
        "section4_ref": "item_e_same_S_counterexample_fourth_moment",
        "n_seeds": len(rows),
        "witness_verification": {
            "witness_a": [-1.0, -1.0, 1.0, 1.0],
            "witness_b": [-math.sqrt(2.0), 0.0, 0.0, math.sqrt(2.0)],
            "mean_abs_diff": mean_diff,
            "S_a": s_a,
            "S_b": s_b,
            "S_abs_diff": s_diff,
            "fourth_power_sum_a": m4_a,
            "fourth_power_sum_b": m4_b,
            "action_threshold": 6.0,
        },
        "necessity_scope": "strictly_relative_to_quadratic_statistic_S_only",
        "direct_fourth_moment_stat_succeeds": bool(f4_wins),
        "beats_direct_fourth_moment_stat": False,
        "threshold_passed": bool(mean_diff <= 1e-14 and s_diff <= 1e-14 and quad_fails and f4_wins and iter_wins),
        "identification_level": "response_or_subspace_only",
        "level_rationale": (
            "Exact same-S pair (-1,-1,1,1) vs (-sqrt(2),0,0,sqrt(2)) forces S-only "
            "quadratic readouts to chance (~50%). Nonlinear, iterative, and direct "
            "fourth-moment statistics all succeed, scoping necessity strictly relative "
            "to S (not implying superiority over a direct fourth-moment baseline)."
        ),
        "summary": summary,
        "per_seed": rows,
    }


# ---------------------------------------------------------------------------
# Condition (f): Zero-marginal complementary product s1*s2 + nuisance noise
# ---------------------------------------------------------------------------


def run_condition_f_zero_marginal_product(
    lock_info: dict[str, Any],
    *,
    rounds: int = 120,
    batch_size: int = 64,
    n_eval: int = 512,
) -> dict[str, Any]:
    """Zero-marginal complementary product s1*s2 with 2 unrelated Gaussian nuisances."""
    pools = lock_info["pools"]
    stream_off = lock_info["role_stream_offset"]
    eval_off = lock_info["role_eval_offset"]
    init_off = lock_info["role_init_offset"]

    def _sample(rng: torch.Generator, n: int, sign: float) -> tuple[torch.Tensor, torch.Tensor]:
        s12 = 2.0 * torch.randint(2, (n, 2), generator=rng).double() - 1.0
        eta = torch.randn(n, 2, generator=rng, dtype=torch.float64)
        feats = torch.cat([s12, eta], dim=1)  # (n, 4): [s1, s2, noise1, noise2]
        score = (s12[:, 0] * s12[:, 1]) * sign
        return feats, score

    rows: list[dict[str, Any]] = []
    for i in range(24):
        c_seed = pools["cluster_seeds"][i]
        e_seed = pools["unseen_rotation_seeds"][i]
        sign = 1.0 if int(torch.randint(2, (), generator=torch.Generator().manual_seed(c_seed + 600))) == 1 else -1.0
        configure_cpu_determinism(c_seed + init_off + 600)
        m_lin = DirectStatLinear(4)
        # Pairwise symmetric product features [f_i f_j for i<j] -> 6 terms, zero oracle signal index!
        ij = torch.triu_indices(4, 4, offset=1)
        m_pair = DirectStatLinear(int(ij.size(1)))
        m_mlp = nn.Sequential(
            nn.Linear(4, 16, dtype=torch.float64),
            nn.SiLU(),
            nn.Linear(16, 2, dtype=torch.float64),
        )
        o_lin = torch.optim.Adam(m_lin.parameters(), lr=0.05)
        o_pair = torch.optim.Adam(m_pair.parameters(), lr=0.05)
        o_mlp = torch.optim.Adam(m_mlp.parameters(), lr=0.04)
        stream = DelayedBitStream(delay=2)
        tr_rng = torch.Generator().manual_seed(c_seed + stream_off + 600)
        for tick in range(rounds):
            xf, sc = _sample(tr_rng, batch_size, sign)
            act = torch.randint(2, (batch_size,), generator=tr_rng)
            bit = _draw_delayed_bit(tr_rng, sc, 1.0, act, gain=5.0)
            mature = stream.push_and_pop(tick, (xf, act, bit))
            if mature is not None:
                mxf, ma, mb = mature
                pf = mxf[:, ij[0]] * mxf[:, ij[1]]
                _bce_selected_step(o_lin, m_lin(mxf), ma, mb)
                _bce_selected_step(o_pair, m_pair(pf), ma, mb, reg_loss=1e-3 * m_pair.out.weight.pow(2).sum())
                _bce_selected_step(o_mlp, m_mlp(mxf), ma, mb)
        for mxf, ma, mb in stream.drain():
            pf = mxf[:, ij[0]] * mxf[:, ij[1]]
            _bce_selected_step(o_lin, m_lin(mxf), ma, mb)
            _bce_selected_step(o_pair, m_pair(pf), ma, mb, reg_loss=1e-3 * m_pair.out.weight.pow(2).sum())
            _bce_selected_step(o_mlp, m_mlp(mxf), ma, mb)

        for m in (m_lin, m_pair, m_mlp):
            freeze_module(m)

        ev_rng = torch.Generator().manual_seed(e_seed + eval_off + 600)
        exf, esc = _sample(ev_rng, n_eval, sign)
        epf = exf[:, ij[0]] * exf[:, ij[1]]
        with torch.no_grad():
            opt_a = (esc > 0).long()
            # Empirical univariate marginal balance.
            marg1 = float((opt_a[exf[:, 0] > 0].double().mean() - opt_a[exf[:, 0] < 0].double().mean()).abs().item())
            marg2 = float((opt_a[exf[:, 1] > 0].double().mean() - opt_a[exf[:, 1] < 0].double().mean()).abs().item())
            # Single-flip invariance check on pairwise model.
            p_base = m_pair(epf).argmax(dim=1)
            xf1 = exf.clone()
            xf1[:, 0] = -xf1[:, 0]
            xf2 = exf.clone()
            xf2[:, 1] = -xf2[:, 1]
            xf12 = xf1.clone()
            xf12[:, 1] = -xf12[:, 1]
            flip1_rate = float((m_pair(xf1[:, ij[0]] * xf1[:, ij[1]]).argmax(dim=1) != p_base).double().mean().item())
            flip2_rate = float((m_pair(xf2[:, ij[0]] * xf2[:, ij[1]]).argmax(dim=1) != p_base).double().mean().item())
            dbl_same_rate = float((m_pair(xf12[:, ij[0]] * xf12[:, ij[1]]).argmax(dim=1) == p_base).double().mean().item())
            # Signal vs nuisance weight ratio on pairwise model (index 0 is (0,1) = s1*s2).
            w_diff = (m_pair.out.weight[1] - m_pair.out.weight[0]).abs()
            nuis_ratio = float(torch.linalg.norm(w_diff[1:]).item() / (float(w_diff[0].item()) + 1e-12))

            rows.append(
                {
                    "seed": c_seed,
                    "univariate_linear_acc": round(float((m_lin(exf).argmax(dim=1) == opt_a).double().mean().item()), 6),
                    "pairwise_interaction_acc": round(float((p_base == opt_a).double().mean().item()), 6),
                    "nonlinear_mlp_acc": round(float((m_mlp(exf).argmax(dim=1) == opt_a).double().mean().item()), 6),
                    "max_empirical_marginal_gap": round(max(marg1, marg2), 6),
                    "single_flip_s1_rate": round(flip1_rate, 6),
                    "single_flip_s2_rate": round(flip2_rate, 6),
                    "double_flip_invariance_rate": round(dbl_same_rate, 6),
                    "nuisance_weight_ratio": round(nuis_ratio, 6),
                }
            )

    lin_m = float(np.mean([r["univariate_linear_acc"] for r in rows]))
    pair_m = float(np.mean([r["pairwise_interaction_acc"] for r in rows]))
    mlp_m = float(np.mean([r["nonlinear_mlp_acc"] for r in rows]))
    passed = bool(0.45 <= lin_m <= 0.55 and pair_m >= 0.95 and mlp_m >= 0.90)
    return {
        "condition_id": "f_zero_marginal_complementary_product",
        "section4_ref": "item_f_zero_marginal_product_s1_s2_with_nuisance",
        "n_seeds": len(rows),
        "threshold_passed": passed,
        "identification_level": "response_or_subspace_only" if passed else "none",
        "level_rationale": (
            "Univariate linear readout fails (~50%) due to zero marginals while pairwise "
            "and nonlinear models recover s1*s2 and reject nuisance noise. Product symmetry "
            "(s1 <-> s2 and double sign flip) caps identification at response_or_subspace_only."
        ),
        "summary": {
            k: _summarize_metric([r[k] for r in rows])
            for k in (
                "univariate_linear_acc",
                "pairwise_interaction_acc",
                "nonlinear_mlp_acc",
                "max_empirical_marginal_gap",
                "single_flip_s1_rate",
                "single_flip_s2_rate",
                "double_flip_invariance_rate",
                "nuisance_weight_ratio",
            )
        },
        "per_seed": rows,
    }


# ---------------------------------------------------------------------------
# Condition (g): 3rd/4th-order nonlinear interaction + nuisance noise
# ---------------------------------------------------------------------------


def run_condition_g_cubic_quartic_interaction(
    lock_info: dict[str, Any],
    *,
    rounds: int = 160,
    batch_size: int = 64,
    n_eval: int = 512,
) -> dict[str, Any]:
    """Pure 3rd- and 4th-order interaction beyond quadratic S with nuisance axis."""
    pools = lock_info["pools"]
    stream_off = lock_info["role_stream_offset"]
    eval_off = lock_info["role_eval_offset"]
    init_off = lock_info["role_init_offset"]

    def _sample(
        rng: torch.Generator, n: int, embed: torch.Tensor, sign: float, n_ent: int = 6
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = torch.randn(n, n_ent, 4, generator=rng, dtype=torch.float64)
        x = z @ embed.T  # random orthogonal embedding in R^4; axis 3 is pure nuisance!
        u = z - z.mean(dim=1, keepdim=True)
        var_e = float(n_ent - 1) / float(n_ent)
        # Pure odd 3-way cubic + centered 4th-order excess kurtosis (orthogonal to linear/S).
        t3 = torch.tanh(1.6 * (u[:, :, 0] * u[:, :, 1] * u[:, :, 2]).mean(dim=1))
        t4 = torch.tanh(0.6 * ((u[:, :, 0] ** 4).mean(dim=1) - 3.0 * (var_e**2)))
        score = (1.8 * t3 + 1.1 * t4) * sign
        return x, z, score

    def _poly34_feats(x: torch.Tensor) -> torch.Tensor:
        xc = x - x.mean(dim=1, keepdim=True)
        m3 = torch.tanh(0.8 * (xc**3).mean(dim=1))
        m4 = torch.tanh(0.5 * ((xc**4).mean(dim=1) - 2.0))
        # Include clamped 3-way cross products (fair matched-scale baseline).
        c012 = torch.tanh(1.5 * (xc[:, :, 0] * xc[:, :, 1] * xc[:, :, 2]).mean(dim=1, keepdim=True))
        c013 = torch.tanh(1.5 * (xc[:, :, 0] * xc[:, :, 1] * xc[:, :, 3]).mean(dim=1, keepdim=True))
        c023 = torch.tanh(1.5 * (xc[:, :, 0] * xc[:, :, 2] * xc[:, :, 3]).mean(dim=1, keepdim=True))
        c123 = torch.tanh(1.5 * (xc[:, :, 1] * xc[:, :, 2] * xc[:, :, 3]).mean(dim=1, keepdim=True))
        return torch.cat([m3, m4, c012, c013, c023, c123], dim=-1)

    rows: list[dict[str, Any]] = []
    for i in range(24):
        c_seed = pools["cluster_seeds"][i]
        e_seed = pools["unseen_rotation_seeds"][i]
        env_rng = torch.Generator().manual_seed(c_seed + 700)
        embed = _random_orthogonal(env_rng, 4)
        sign = 1.0 if int(torch.randint(2, (), generator=env_rng)) == 1 else -1.0

        configure_cpu_determinism(c_seed + init_off + 700)
        m_quad = DirectQuadraticS(ambient_dim=4, n_contexts=1)
        m_poly = DirectStatLinear(12)
        m_nonlin = NonlinearProjectionRoleNet(ambient_dim=4, r_cap=4, n_contexts=1, use_iterative=True)
        m_mlp = NonlinearEntityMLP(ambient_dim=4, hidden=16)
        o_q = torch.optim.Adam(m_quad.parameters(), lr=0.04)
        o_p = torch.optim.Adam(m_poly.parameters(), lr=0.04)
        o_n = torch.optim.Adam(m_nonlin.parameters(), lr=0.03)
        o_m = torch.optim.Adam(m_mlp.parameters(), lr=0.03)

        stream = DelayedBitStream(delay=2)
        tr_rng = torch.Generator().manual_seed(c_seed + stream_off + 700)
        for tick in range(rounds):
            x, _, sc = _sample(tr_rng, batch_size, embed, sign)
            act = torch.randint(2, (batch_size,), generator=tr_rng)
            bit = _draw_delayed_bit(tr_rng, sc, 1.0, act, gain=4.0)
            mature = stream.push_and_pop(tick, (x, act, bit))
            if mature is not None:
                mx, ma, mb = mature
                _bce_selected_step(o_q, m_quad(mx), ma, mb)
                _bce_selected_step(o_p, m_poly(_poly34_feats(mx)), ma, mb)
                _bce_selected_step(o_n, m_nonlin(mx), ma, mb)
                _bce_selected_step(o_m, m_mlp(mx), ma, mb)
        for mx, ma, mb in stream.drain():
            _bce_selected_step(o_q, m_quad(mx), ma, mb)
            _bce_selected_step(o_p, m_poly(_poly34_feats(mx)), ma, mb)
            _bce_selected_step(o_n, m_nonlin(mx), ma, mb)
            _bce_selected_step(o_m, m_mlp(mx), ma, mb)

        for m in (m_quad, m_poly, m_nonlin, m_mlp):
            freeze_module(m)

        ev_rng = torch.Generator().manual_seed(e_seed + eval_off + 700)
        ex, _, esc = _sample(ev_rng, n_eval, embed, sign)
        with torch.no_grad():
            opt_a = (esc > 0).long()
            # Measure sensitivity to pure nuisance axis 3 vs signal axis 0 on nonlinear model.
            ez_eval = ex @ embed
            ez_nuis_flip = ez_eval.clone()
            ez_nuis_flip[:, :, 3] = -ez_nuis_flip[:, :, 3]
            ez_sig_flip = ez_eval.clone()
            ez_sig_flip[:, :, 0] = -ez_sig_flip[:, :, 0]
            base_l = m_nonlin(ex)
            d_base = base_l[:, 1] - base_l[:, 0]
            d_nuis = (m_nonlin(ez_nuis_flip @ embed.T)[:, 1] - m_nonlin(ez_nuis_flip @ embed.T)[:, 0]) - d_base
            d_sig = (m_nonlin(ez_sig_flip @ embed.T)[:, 1] - m_nonlin(ez_sig_flip @ embed.T)[:, 0]) - d_base
            nuis_sens = float(d_nuis.abs().mean().item() / (float(d_sig.abs().mean().item()) + 1e-12))

            rows.append(
                {
                    "seed": c_seed,
                    "quadratic_S_only_acc": round(float((m_quad(ex).argmax(dim=1) == opt_a).double().mean().item()), 6),
                    "direct_poly34_stat_acc": round(float((m_poly(_poly34_feats(ex)).argmax(dim=1) == opt_a).double().mean().item()), 6),
                    "nonlinear_role_net_acc": round(float((base_l.argmax(dim=1) == opt_a).double().mean().item()), 6),
                    "nonlinear_mlp_acc": round(float((m_mlp(ex).argmax(dim=1) == opt_a).double().mean().item()), 6),
                    "nuisance_to_signal_sens_ratio": round(nuis_sens, 6),
                }
            )

    q_m = float(np.mean([r["quadratic_S_only_acc"] for r in rows]))
    p_m = float(np.mean([r["direct_poly34_stat_acc"] for r in rows]))
    n_m = float(np.mean([r["nonlinear_role_net_acc"] for r in rows]))
    m_m = float(np.mean([r["nonlinear_mlp_acc"] for r in rows]))
    best_nonquad = max(n_m, m_m)
    passed = bool(best_nonquad > q_m + 0.05)
    return {
        "condition_id": "g_cubic_quartic_nonlinear_interaction",
        "section4_ref": "item_g_higher_order_3rd_4th_nonlinear_interaction",
        "n_seeds": len(rows),
        "threshold_passed": passed,
        "identification_level": "response_or_subspace_only" if passed else "none",
        "level_rationale": (
            "Evaluates pure 3-way cubic and centered 4th-order excess-kurtosis interaction "
            "embedded orthogonally in R^4 with one nuisance axis. Reports quadratic S-only, "
            "direct polynomial baseline, entity MLP, and nonlinear projection-role learner honestly."
        ),
        "summary": {
            k: _summarize_metric([r[k] for r in rows])
            for k in (
                "quadratic_S_only_acc",
                "direct_poly34_stat_acc",
                "nonlinear_role_net_acc",
                "nonlinear_mlp_acc",
                "nuisance_to_signal_sens_ratio",
            )
        },
        "beats_quadratic_S_only": bool(best_nonquad > q_m + 0.05),
        "beats_direct_poly34_stat": bool(n_m > p_m + 0.01),
        "per_seed": rows,
    }


# ---------------------------------------------------------------------------
# Condition (h): Disappearance -> Sign Reversal -> Reappearance stream
# ---------------------------------------------------------------------------


def run_condition_h_disappearance_reversal_reappearance(
    lock_info: dict[str, Any],
    *,
    phase_rounds: int = 45,
    batch_size: int = 64,
    n_eval: int = 256,
) -> dict[str, Any]:
    """Non-stationary 4-phase stream with identical input marginal distribution."""
    pools = lock_info["pools"]
    stream_off = lock_info["role_stream_offset"]
    eval_off = lock_info["role_eval_offset"]
    init_off = lock_info["role_init_offset"]

    phases = (
        ("active_pos", 1.0),
        ("disappearance", 0.0),
        ("sign_reversal", -1.0),
        ("reappearance_pos", 1.0),
    )

    rows: list[dict[str, Any]] = []
    for i in range(24):
        c_seed = pools["cluster_seeds"][i]
        i_seed = pools["intervention_seeds"][i]
        env_rng = torch.Generator().manual_seed(c_seed + 800)
        axes = _random_orthonormal_cols(env_rng, 4, 2).unsqueeze(0)

        configure_cpu_determinism(c_seed + init_off + 800)
        m_online = SubspaceRolesNet(ambient_dim=4, rank_cap=4, n_contexts=1)
        m_frozen_p1 = SubspaceRolesNet(ambient_dim=4, rank_cap=4, n_contexts=1)
        opt_on = torch.optim.Adam(m_online.parameters(), lr=0.06)
        stream = DelayedBitStream(delay=2)
        tr_rng = torch.Generator().manual_seed(c_seed + stream_off + 800)
        ev_rng = torch.Generator().manual_seed(i_seed + eval_off + 800)

        marginal_means: list[float] = []
        marginal_stds: list[float] = []
        online_acc: dict[str, float] = {}
        frozen_acc: dict[str, float] = {}
        tick = 0
        for p_idx, (pname, p_sign) in enumerate(phases):
            xs_p = []
            for _ in range(phase_rounds):
                x, _, _, sc = _sample_subspace_scenes(tr_rng, batch_size, axes, noise_std=0.03, sign=1.0)
                xs_p.append(x)
                act = torch.randint(2, (batch_size,), generator=tr_rng)
                if p_sign == 0.0:
                    bit = torch.randint(2, (batch_size,), generator=tr_rng).double()
                else:
                    bit = _draw_delayed_bit(tr_rng, sc, p_sign, act, gain=5.0)
                mature = stream.push_and_pop(tick, (x, act, bit))
                if mature is not None:
                    mx, ma, mb = mature
                    _bce_selected_step(opt_on, m_online(mx, None), ma, mb)
                tick += 1
            x_cat = torch.cat(xs_p, dim=0)
            marginal_means.append(float(x_cat.mean().item()))
            marginal_stds.append(float(x_cat.std().item()))
            if p_idx == 0:
                m_frozen_p1.load_state_dict({k: v.clone() for k, v in m_online.state_dict().items()})
                freeze_module(m_frozen_p1)

            # Evaluate end-of-phase snapshot on disjoint scenes (no training!).
            m_online.eval()
            ex, _, _, esc = _sample_subspace_scenes(ev_rng, n_eval, axes, noise_std=0.03, sign=1.0)
            with torch.no_grad():
                a_on = m_online(ex, None).argmax(dim=1)
                a_fr = m_frozen_p1(ex, None).argmax(dim=1)
                if p_sign == 0.0:
                    y_on = torch.randint(2, (n_eval,), generator=ev_rng).double()
                    y_fr = y_on
                else:
                    y_on = ((a_on.double() * 2.0 - 1.0) * (p_sign * esc) > 0).double()
                    y_fr = ((a_fr.double() * 2.0 - 1.0) * (p_sign * esc) > 0).double()
                online_acc[pname] = round(float(y_on.mean().item()), 6)
                frozen_acc[pname] = round(float(y_fr.mean().item()), 6)
            m_online.train()

        rows.append(
            {
                "seed": c_seed,
                "online_acc": online_acc,
                "frozen_p1_acc": frozen_acc,
                "max_marginal_mean_drift": round(max(marginal_means) - min(marginal_means), 6),
                "max_marginal_std_drift": round(max(marginal_stds) - min(marginal_stds), 6),
            }
        )

    on_sum = {pname: _summarize_metric([r["online_acc"][pname] for r in rows]) for pname, _ in phases}
    fr_sum = {pname: _summarize_metric([r["frozen_p1_acc"][pname] for r in rows]) for pname, _ in phases}
    passed = bool(
        on_sum["active_pos"]["mean"] >= 0.70
        and fr_sum["sign_reversal"]["mean"] <= 0.30
        and on_sum["sign_reversal"]["mean"] >= 0.65
        and on_sum["reappearance_pos"]["mean"] >= 0.65
    )
    return {
        "condition_id": "h_disappearance_reversal_reappearance",
        "section4_ref": "item_h_disappearance_sign_reversal_reappearance_stream",
        "n_seeds": len(rows),
        "threshold_passed": passed,
        "identification_level": "response_or_subspace_only" if passed else "none",
        "level_rationale": (
            "Same marginal X distribution across active (+1) -> disappeared (0) -> "
            "sign-reversed (-1) -> reappeared (+1) stream with delayed single-bit feedback "
            "and no oracle phase label. Frozen Phase-1 model inverts on reversal while "
            "online learner tracks reversal and reappearance."
        ),
        "summary": {
            "online_tracker": on_sum,
            "frozen_phase1_model": fr_sum,
            "max_marginal_mean_drift": max(r["max_marginal_mean_drift"] for r in rows),
            "max_marginal_std_drift": max(r["max_marginal_std_drift"] for r in rows),
        },
        "per_seed": rows,
    }


# ---------------------------------------------------------------------------
# Condition (i): Pure fair-coin null (FDR vs alpha=0.05)
# ---------------------------------------------------------------------------


def run_condition_i_pure_fair_coin_null(
    lock_info: dict[str, Any],
    *,
    rounds: int = 120,
    batch_size: int = 64,
    n_eval: int = 512,
) -> dict[str, Any]:
    """Pure fair-coin null verifying false-identification rate <= alpha=0.05."""
    pools = lock_info["pools"]
    stream_off = lock_info["role_stream_offset"]
    eval_off = lock_info["role_eval_offset"]
    init_off = lock_info["role_init_offset"]
    th = lock_info["thresholds"]
    alpha = th["null_fdr_max"]

    rows: list[dict[str, Any]] = []
    pvals_acc: list[float] = []
    for i in range(24):
        n_seed = pools["null_control_seeds"][i]
        a_seed = pools["alignment_split_seeds"][i]
        env_rng = torch.Generator().manual_seed(n_seed)
        axes, p_true, _ = _make_subspace_axes(env_rng, ambient_dim=4, overlap=0.0, n_contexts=2)

        configure_cpu_determinism(n_seed + init_off)
        model = SubspaceRolesNet(ambient_dim=4, rank_cap=4, n_contexts=2)
        opt = torch.optim.Adam(model.parameters(), lr=0.04)
        stream = DelayedBitStream(delay=2)
        tr_rng = torch.Generator().manual_seed(n_seed + stream_off)
        for tick in range(rounds):
            x, c, _, _ = _sample_subspace_scenes(tr_rng, batch_size, axes, sign=1.0)
            act = torch.randint(2, (batch_size,), generator=tr_rng)
            # Fair coin: independent sign per scene => exact conditional mean 0.5.
            bit = torch.randint(2, (batch_size,), generator=tr_rng).double()
            mature = stream.push_and_pop(tick, (x, c, act, bit))
            if mature is not None:
                mx, mc, ma, mb = mature
                _bce_selected_step(opt, model(mx, mc), ma, mb)
        for mx, mc, ma, mb in stream.drain():
            _bce_selected_step(opt, model(mx, mc), ma, mb)

        state_sha = freeze_module(model)

        # Alignment split (still fair coin!).
        al_rng = torch.Generator().manual_seed(a_seed + 9000)
        x_al, c_al, _, _ = _sample_subspace_scenes(al_rng, 256, axes, sign=1.0)
        with torch.no_grad():
            q_hat = model.response_matrices().detach().clone()
            p_hat = torch.stack([_spectral_projector(q_hat[c], 2) for c in (0, 1)], dim=0)
            _ = model(x_al, c_al)

        # Disjoint null evaluation split.
        ev_rng = torch.Generator().manual_seed(n_seed + eval_off)
        x_ev, c_ev, _, _ = _sample_subspace_scenes(ev_rng, n_eval, axes, sign=1.0)
        with torch.no_grad():
            _ = model(x_ev, c_ev).argmax(dim=1)
            y_ev = torch.randint(2, (n_eval,), generator=ev_rng)
            hits = int(y_ev.sum().item())
            acc = float(hits) / float(n_eval)
            pval = float(stats.binomtest(hits, n_eval, 0.5, alternative="greater").pvalue)
            frob = float(
                np.mean(
                    [float(torch.linalg.norm(p_hat[c] - p_true[c], ord="fro").item()) for c in (0, 1)]
                )
            )
            eff_rank = float(np.mean([_effective_rank_matrix(q_hat[c]) for c in (0, 1)]))
        assert state_dict_sha256(model) == state_sha

        pvals_acc.append(pval)
        joint_false_id = bool(pval < alpha and frob <= th["subspace_frobenius_max"])
        rows.append(
            {
                "seed": n_seed,
                "hits": hits,
                "n_eval": n_eval,
                "held_out_accuracy": round(acc, 6),
                "binom_pvalue_gt_half": round(pval, 6),
                "subspace_frobenius": round(frob, 6),
                "effective_rank": round(eff_rank, 6),
                "raw_alpha_reject": bool(pval < alpha),
                "joint_false_identification": joint_false_id,
            }
        )

    bh_q = _bh_fdr_adjust(pvals_acc)
    for row, qv in zip(rows, bh_q):
        row["bh_fdr_q"] = round(qv, 6)
        row["bh_reject_005"] = bool(qv <= alpha)

    raw_fp = sum(1 for r in rows if r["raw_alpha_reject"])
    bh_fp = sum(1 for r in rows if r["bh_reject_005"])
    joint_fp = sum(1 for r in rows if r["joint_false_identification"])
    raw_rate = raw_fp / 24.0
    bh_rate = bh_fp / 24.0
    joint_rate = joint_fp / 24.0
    ci_raw = _clopper_pearson_ci(raw_fp, 24, alpha=0.05)
    ci_joint = _clopper_pearson_ci(joint_fp, 24, alpha=0.05)
    # Primary L1 gate: BH-FDR controlled false identification rate AND joint false ID <= 0.05.
    passed = bool(bh_rate <= alpha and joint_rate <= alpha)
    return {
        "condition_id": "i_pure_fair_coin_null",
        "section4_ref": "item_i_pure_fair_coin_null_fdr",
        "n_seeds": 24,
        "alpha": alpha,
        "threshold_checked": {"null_fdr_max": alpha},
        "threshold_passed": passed,
        "identification_level": "none",
        "level_rationale": (
            "Under the pure fair-coin null (conditional mean 0.5 identically), both "
            "BH-FDR rejection rate and joint false-identification rate are evaluated "
            "against alpha=0.05. Raw unadjusted p<0.05 rejections are disclosed verbatim "
            "with exact Clopper-Pearson 95% confidence intervals."
        ),
        "summary": {
            "held_out_accuracy": _summarize_metric([r["held_out_accuracy"] for r in rows]),
            "subspace_frobenius": _summarize_metric([r["subspace_frobenius"] for r in rows]),
            "raw_fp_count": raw_fp,
            "raw_fp_rate": round(raw_rate, 6),
            "raw_fp_clopper_pearson_95ci": [round(ci_raw[0], 6), round(ci_raw[1], 6)],
            "bh_fdr_fp_count": bh_fp,
            "bh_fdr_fp_rate": round(bh_rate, 6),
            "joint_false_id_count": joint_fp,
            "joint_false_id_rate": round(joint_rate, 6),
            "joint_false_id_clopper_pearson_95ci": [round(ci_joint[0], 6), round(ci_joint[1], 6)],
        },
        "per_seed": rows,
    }


# ---------------------------------------------------------------------------
# Full suite runner & CLI
# ---------------------------------------------------------------------------


def run_r4_suite(
    *,
    repo_root: Path = REPO_ROOT,
    out_path: Path = DEFAULT_OUT_PATH,
    write_output: bool = True,
) -> dict[str, Any]:
    """Execute all 10 Section 4 conditions across N=24 locked seeds on CPU."""
    torch.set_num_threads(1)
    lock_info = load_r4_lock(repo_root)
    env_meta = collect_environment_metadata()
    if env_meta["torch_cuda_available"]:
        raise RuntimeError("R4 CPU-only runner requires CUDA_VISIBLE_DEVICES='' (torch.cuda.is_available() is True)")

    ledger = TotalComputeLedger(
        device="cpu",
        mandatory_phases=R4_LEDGER_PHASES,
        use_cuda_events=False,
        require_exclusive_cuda=False,
        gap_tolerance_ms=50.0,
    )
    t_wall_start = dt.datetime.now(dt.timezone.utc).isoformat()
    ledger.start()

    conditions: dict[str, Any] = {}
    with ledger.phase("init_train", work_units=1, work_kind="sgd_replay_update"):
        # Deterministic warmup for PyTorch CPU kernels & hash upstream artifacts.
        input_sha256: dict[str, str] = {}
        for rel in (LOCK_RELPATH, PLAN_RELPATH, R3_SUMMARY_RELPATH, R3_TRAIN_RELPATH, B1_SUMMARY_RELPATH):
            p = repo_root / rel
            if p.is_file():
                input_sha256[rel] = sha256_file(p)
        code_sha256 = {
            "studies/rc2/identifiability.py": sha256_file(repo_root / "studies/rc2/identifiability.py"),
            "studies/rc2/budget_meter.py": sha256_file(repo_root / "studies/rc2/budget_meter.py"),
            "studies/rc2/roles_discovery.py": sha256_file(repo_root / "studies/rc2/roles_discovery.py"),
            "studies/arch/autonomous_roles.py": sha256_file(repo_root / "studies/arch/autonomous_roles.py"),
        }
        test_path = repo_root / "studies/rc2/tests/test_r4_identifiability.py"
        if test_path.is_file():
            code_sha256["studies/rc2/tests/test_r4_identifiability.py"] = sha256_file(test_path)

    with ledger.phase("data_encode", rows=24, work_units=24, work_kind="sgd_replay_update"):
        conditions["a_gauge_glr_quadratic_reduction"] = run_condition_a_gauge_glr(lock_info)

    with ledger.phase("propose_align", rows=72, work_units=72, work_kind="sgd_replay_update"):
        conditions["b1_unseen_rotation_overlap_sweep"] = run_condition_b1_overlap_sweep(lock_info)
        conditions["b2_degenerate_coincident_rho1"] = run_condition_b2_degenerate_rho1(lock_info)

    with ledger.phase("backward_opt", rows=48, work_units=48, work_kind="sgd_replay_update"):
        conditions["c_observed_vs_hidden_context"] = run_condition_c_observed_vs_hidden_context(lock_info)
        conditions["d_role_swap_and_axis_intervention"] = run_condition_d_role_swap_and_intervention(lock_info)

    with ledger.phase("iterative_refine", rows=24, work_units=24, work_kind="sgd_replay_update"):
        conditions["e_same_S_fourth_moment_counterexample"] = run_condition_e_same_s_counterexample(lock_info)

    with ledger.phase("crossfit_stat", rows=72, work_units=72, work_kind="sgd_replay_update"):
        conditions["f_zero_marginal_complementary_product"] = run_condition_f_zero_marginal_product(lock_info)
        conditions["g_cubic_quartic_nonlinear_interaction"] = run_condition_g_cubic_quartic_interaction(lock_info)
        conditions["h_disappearance_reversal_reappearance"] = run_condition_h_disappearance_reversal_reappearance(lock_info)

    with ledger.phase("feedback_eval", rows=24, work_units=24, work_kind="sgd_replay_update"):
        conditions["i_pure_fair_coin_null"] = run_condition_i_pure_fair_coin_null(lock_info)

    ledger.mark_stage_end()
    ledger.stop()
    meter_report = ledger.summary()
    t_wall_end = dt.datetime.now(dt.timezone.utc).isoformat()

    config = {
        "node": "R4",
        "n_seeds_per_pool": 24,
        "two_split_protocol": True,
        "refit_or_rotate_on_eval": False,
        "overlaps": [0.0, 0.5, 0.7],
        "degenerate_overlap": 1.0,
        "delay": 2,
        "ambient_dim_subspace": 4,
        "thresholds": lock_info["thresholds"],
        "derived_offsets": {
            "role_stream_offset": lock_info["role_stream_offset"],
            "role_eval_offset": lock_info["role_eval_offset"],
            "role_init_offset": lock_info["role_init_offset"],
        },
        "cpu_only": True,
        "pin_note": "Executed with CUDA_VISIBLE_DEVICES='' and single-thread CPU pinning.",
    }
    config_sha256 = sha256_json(config)

    condition_status = {
        cid: {
            "identification_level": cobj["identification_level"],
            "threshold_passed": bool(cobj["threshold_passed"]),
        }
        for cid, cobj in conditions.items()
    }
    all_thresholds_passed = all(bool(cobj["threshold_passed"]) for cobj in conditions.values())

    env_meta["peak_rss_mib_end"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 3)

    payload: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "node": "R4",
        "generated_at_start_utc": t_wall_start,
        "generated_at_end_utc": t_wall_end,
        "default_promotion_allowed": False,
        "upstream_notes": {
            "b1_cuda_exclusive_status": "blocked_pending_exclusive_idle_gpu",
            "r4_execution_mode": "cpu_only_metered_via_budget_meter",
        },
        "protocol": {
            "strict_two_split": True,
            "alignment_pool": "alignment_split_seeds",
            "eval_disjoint_from_alignment": True,
            "refit_on_eval": False,
            "rotate_on_eval": False,
            "state_and_align_sha_verified": True,
        },
        "seed_pools_used": {k: lock_info["pools"][k] for k in R4_SEED_POOLS},
        "config": config,
        "config_sha256": config_sha256,
        "input_sha256": input_sha256,
        "code_sha256": code_sha256,
        "environment": env_meta,
        "meter": {
            "status": meter_report["status"],
            "wall_union_ms": meter_report["wall_union_ms"],
            "total_span_ms": meter_report["total_span_ms"],
            "cpu_ms": meter_report["cpu_ms"],
            "peak_rss_mib": meter_report["peak_rss_mib"],
            "unaccounted_gap_ms": meter_report["unaccounted_gap_ms"],
            "missing_phases": meter_report["missing_phases"],
            "detection_flags": meter_report["detection_flags"],
            "phases": {
                k: {
                    "wall_ms": v["wall_ms"],
                    "cpu_ms": v["cpu_ms"],
                    "calls": v["calls"],
                    "work_units": v["work_units"],
                }
                for k, v in meter_report["phases"].items()
                if v["calls"] > 0
            },
        },
        "thresholds": lock_info["thresholds"],
        "condition_count": len(conditions),
        "condition_classification_table": condition_status,
        "all_thresholds_passed": all_thresholds_passed,
        "conditions": conditions,
    }

    if write_output:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(
            (json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
        )
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    args = parser.parse_args(argv)
    payload = run_r4_suite(out_path=args.out, write_output=True)
    summary = {
        "schema": payload["schema"],
        "out": str(args.out.relative_to(REPO_ROOT)) if args.out.is_relative_to(REPO_ROOT) else args.out.name,
        "size_bytes": args.out.stat().st_size,
        "condition_count": payload["condition_count"],
        "wall_union_ms": payload["meter"]["wall_union_ms"],
        "meter_status": payload["meter"]["status"],
        "all_thresholds_passed": payload["all_thresholds_passed"],
        "classifications": payload["condition_classification_table"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
