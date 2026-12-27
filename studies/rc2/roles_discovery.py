"""RC2 R3: Candidate-free role-slot discovery with strict oracle isolation.

100% CPU-only research module under ``studies/rc2/`` (outside release package
sources). Uses exclusively the L1-locked R3 seed pools
(``production/rc2/validation/L1/lock.json``) and never touches R4/R5 held-out
evaluation seeds.

Architecture:
- ``OracleSceneProcess`` keeps all true axes, true rank ``r*``, latent draws,
  hidden response sign, axis labels, and unselected outcomes strictly private.
  Learners receive only immutable ``PublicReceipt`` packets with
  ``(x_obs, public_ctx, chosen_action, delayed_bit, propensity, issue_tick,
  arrival_tick, missing_bit)``.
- Four descriptive neural operators (zero legacy operator names):
  ``SharedCostEstimator``, ``ConditionalResponse``, ``ConstraintRelaxation``,
  ``HeldOutPredictor``.
- ``AutonomousFieldNet`` composes an entity encoder, budget-capped role slots
  ``K_max in (2, 4, 6, 8)`` with learned active-rank shrinkage gates, CapsNet
  prediction-vote agreement routing, Conceptual Field content-by-role
  outer-product binding, candidate-free ``G_latent(x)`` pairwise slot message
  passing (explicitly distinct from static/RandWire ``G_comp``), delayed
  single-readout BCE loss (excluding missing receipts), and exact
  leave-one-entity-out held-out reconstruction loss (zero target leak).
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict, dataclass
import datetime as dt
import gc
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
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import scipy
import torch
from torch import nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCK_RELPATH = "production/rc2/validation/L1/lock.json"
PLAN_RELPATH = "production/rc2/plan.json"
DEFAULT_OUT_DIR = REPO_ROOT / "production/rc2/validation/R3"

ALLOWED_K_MAX: tuple[int, ...] = (2, 4, 6, 8)
ALLOWED_TRUE_RANKS: tuple[int, ...] = (0, 1, 2, 3)
REGIME_FAMILIES: tuple[str, ...] = ("weak_complementary", "cubic_quartic_bundle")
LEGACY_OPERATOR_NAMES: tuple[str, ...] = ("SFL", "CRS", "LC", "HR", "ALIN", "G_comp")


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
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def load_r3_lock(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Load and validate ONLY the R3 seed pools and derived offsets from L1 lock."""
    lock_path = repo_root / LOCK_RELPATH
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    pools = lock["seed_pools"]
    r3 = pools["R3"]
    offsets = pools["derived_offset_policy"]
    lo, hi = r3["reserved_range"]

    train_seeds = [int(s) for s in r3["train_seeds"]]
    hidden_seeds = [int(s) for s in r3["hidden_context_seeds"]]
    perm_seeds = [int(s) for s in r3["order_permutation_seeds"]]
    warmup_seed = int(r3["warmup_seed"])
    all_base = [warmup_seed, *train_seeds, *hidden_seeds, *perm_seeds]
    if len(set(all_base)) != len(all_base):
        raise ValueError("duplicate seed detected in R3 pool")
    for s in all_base:
        if not (lo <= s <= hi):
            raise ValueError(f"seed {s} outside R3 reserved range [{lo}, {hi}]")

    # Verify strict disjointness from R4 and R5 reserved ranges.
    for forbidden_node in ("R4", "R5"):
        flo, fhi = pools[forbidden_node]["reserved_range"]
        for s in all_base:
            if flo <= s <= fhi:
                raise ValueError(f"R3 seed {s} overlaps {forbidden_node} range")

    return {
        "lock_sha256": sha256_file(lock_path),
        "reserved_range": [int(lo), int(hi)],
        "warmup_seed": warmup_seed,
        "train_seeds": train_seeds,
        "hidden_context_seeds": hidden_seeds,
        "order_permutation_seeds": perm_seeds,
        "role_stream_offset": int(offsets["role_stream_offset"]),
        "role_eval_offset": int(offsets["role_eval_offset"]),
        "role_init_offset": int(offsets["role_init_offset"]),
        "r4_reserved_range": [int(pools["R4"]["reserved_range"][0]), int(pools["R4"]["reserved_range"][1])],
        "r5_reserved_range": [int(pools["R5"]["reserved_range"][0]), int(pools["R5"]["reserved_range"][1])],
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
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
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
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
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
            all_idle = (
                len(info["compute_apps"]) == 0
                and all(row["utilization_gpu_pct"] <= 5 and row["memory_used_mib"] < 500 for row in info["gpus"])
            )
            info["gpu_idle_gate"] = bool(all_idle)
    except Exception as exc:
        info["error"] = type(exc).__name__
    return info


def collect_environment_metadata() -> dict[str, Any]:
    """Collect versions and read-only binary digest without private filesystem paths."""
    quartz_bin = os.environ.get("QUARTZ_BIN", "")
    quartz_meta: dict[str, Any] = {"present": False, "basename": None, "size_bytes": None, "sha256": None}
    if quartz_bin:
        qp = Path(quartz_bin)
        if qp.is_file():
            quartz_meta = {
                "present": True,
                "basename": qp.name,
                "size_bytes": int(qp.stat().st_size),
                "sha256": sha256_file(qp),
            }
    try:
        from clipr_net import __version__ as clipr_ver
        from clipr_net import policies as clipr_policies
        defaults = {
            "policies_default": str(clipr_policies.DEFAULT),
            "default_style": str(clipr_policies.DEFAULT_STYLE),
            "quartz_cpu_mode": "observe_only",
            "quartz_active": False,
            "cpu_plus_gpu": False,
        }
    except Exception:
        clipr_ver = "unavailable"
        defaults = {
            "policies_default": "unavailable",
            "default_style": "unavailable",
            "quartz_cpu_mode": "observe_only",
            "quartz_active": False,
            "cpu_plus_gpu": False,
        }
    git_head = "unknown"
    try:
        r = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if r.returncode == 0:
            git_head = r.stdout.strip()
    except Exception:
        pass
    return {
        "python": platform.python_version(),
        "python_impl": platform.python_implementation(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "cuda_runtime": torch.version.cuda,
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "clipr_version": clipr_ver,
        "quartz_bin": quartz_meta,
        "runtime_defaults": defaults,
        "parent_git_commit": git_head,
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", ""),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS", ""),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS", ""),
        "gpu_snapshot": probe_gpu_load(),
    }


@dataclass(frozen=True, slots=True)
class PublicQuery:
    """Public observation packet emitted at issue time (zero outcome data)."""

    x_obs: torch.Tensor
    public_ctx: torch.Tensor | None
    issue_tick: int


@dataclass(frozen=True, slots=True)
class PublicReceipt:
    """Immutable delayed receipt matching the strict R3 firewall contract."""

    x_obs: torch.Tensor
    public_ctx_or_none: torch.Tensor | None
    chosen_action: torch.Tensor
    delayed_bit_on_arrival: torch.Tensor
    propensity: torch.Tensor
    issue_tick: int
    arrival_tick: int
    missing_bit: torch.Tensor

    def as_tuple(self) -> tuple[Any, ...]:
        return (
            self.x_obs,
            self.public_ctx_or_none,
            self.chosen_action,
            self.delayed_bit_on_arrival,
            self.propensity,
            self.issue_tick,
            self.arrival_tick,
            self.missing_bit,
        )


def _random_orthonormal_rows(rng: torch.Generator, n_rows: int, dim: int) -> torch.Tensor:
    """Sample ``n_rows`` orthonormal rows in ``R^dim`` (or zero tensor when ``n_rows == 0``)."""
    if n_rows == 0:
        return torch.zeros(0, dim, dtype=torch.float32)
    mat = torch.randn(dim, dim, generator=rng, dtype=torch.float64)
    q, r = torch.linalg.qr(mat)
    signs = torch.where(torch.diag(r) >= 0, 1.0, -1.0)
    q = q * signs.unsqueeze(0)
    return q[:n_rows].T.T.to(torch.float32).contiguous()


def _latent_score(u: torch.Tensor, true_rank: int, regime_family: str) -> torch.Tensor:
    """Compute finite-N centered entity-symmetric latent interaction score."""
    if true_rank == 0:
        return torch.zeros(u.size(0), dtype=torch.float32)
    n_ent = float(u.size(1))
    var_e = (n_ent - 1.0) / n_ent
    uc = u - u.mean(dim=1, keepdim=True)
    if regime_family == "weak_complementary":
        if true_rank == 1:
            return (uc[:, :, 0] ** 2).mean(dim=1) - var_e
        if true_rank == 2:
            # Pure weak complementary product: exact zero mean and zero univariate marginal signal.
            return 1.4 * (uc[:, :, 0] * uc[:, :, 1]).mean(dim=1)
        if true_rank == 3:
            p01 = (uc[:, :, 0] * uc[:, :, 1]).mean(dim=1)
            p12 = (uc[:, :, 1] * uc[:, :, 2]).mean(dim=1)
            p02 = (uc[:, :, 0] * uc[:, :, 2]).mean(dim=1)
            return 1.4 * (p01 + p12 + p02) / math.sqrt(3.0)
    elif regime_family == "cubic_quartic_bundle":
        if true_rank == 1:
            m3 = torch.tanh(0.6 * (uc[:, :, 0] ** 3).mean(dim=1))
            m4 = torch.tanh(0.35 * ((uc[:, :, 0] ** 4).mean(dim=1) - 3.0 * (var_e**2)))
            return 1.0 * m3 + 0.8 * m4
        if true_rank == 2:
            q_cross = torch.tanh(0.5 * (((uc[:, :, 0] ** 2) * (uc[:, :, 1] ** 2)).mean(dim=1) - (var_e**2)))
            c_cross = torch.tanh(0.7 * (((uc[:, :, 0] ** 2) * uc[:, :, 1] + uc[:, :, 0] * (uc[:, :, 1] ** 2)).mean(dim=1)))
            return 0.7 * q_cross + 1.0 * c_cross
        if true_rank == 3:
            t_cub = torch.tanh(1.0 * (uc[:, :, 0] * uc[:, :, 1] * uc[:, :, 2]).mean(dim=1))
            q_sym = torch.tanh(
                0.35
                * (
                    ((uc[:, :, 0] ** 2) * (uc[:, :, 1] ** 2)).mean(dim=1)
                    + ((uc[:, :, 1] ** 2) * (uc[:, :, 2] ** 2)).mean(dim=1)
                    + ((uc[:, :, 0] ** 2) * (uc[:, :, 2] ** 2)).mean(dim=1)
                    - 3.0 * (var_e**2)
                )
            )
            return 1.0 * t_cub + 0.7 * q_sym
    raise ValueError(f"unsupported regime_family={regime_family!r}, true_rank={true_rank}")


class OracleSceneProcess:
    """Strictly isolated scene generator and delayed-outcome queue.

    Never pass an instance of this class into any learner module, optimizer,
    or closure. Only immutable ``PublicQuery`` / ``PublicReceipt`` packets cross
    the boundary.
    """

    def __init__(
        self,
        seed: int,
        *,
        true_rank: int,
        regime_family: str = "weak_complementary",
        n_entities: int = 6,
        ambient_dim: int = 4,
        n_contexts: int = 2,
        delay: int = 2,
        missing_rate: float = 0.08,
        noise_std: float = 0.08,
        signal_gain: float = 4.0,
        expose_context: bool = True,
        permute_entities: bool = False,
        stream_offset: int = 1_000_000,
        axis_perm: Sequence[int] | None = None,
        axis_names: Sequence[str] | None = None,
        flip_unselected: bool = False,
        missing_payload: str = "zero",
        propensity_min: float = 0.5,
        propensity_max: float = 0.5,
    ) -> None:
        if true_rank not in ALLOWED_TRUE_RANKS:
            raise ValueError(f"true_rank must be in {ALLOWED_TRUE_RANKS}")
        if regime_family not in REGIME_FAMILIES:
            raise ValueError(f"regime_family must be in {REGIME_FAMILIES}")
        if n_entities < 3:
            raise ValueError("n_entities must be >= 3 for leave-one-out field decoding")
        if ambient_dim < 3:
            raise ValueError("ambient_dim must be >= 3 to represent true ranks 0..3")
        if delay < 1:
            raise ValueError("delay must be >= 1")
        if not (0.0 <= missing_rate < 1.0):
            raise ValueError("missing_rate must be in [0, 1)")
        if missing_payload not in ("zero", "nan", "flip"):
            raise ValueError("missing_payload must be 'zero', 'nan', or 'flip'")
        if not (0.0 < propensity_min <= propensity_max <= 1.0):
            raise ValueError("invalid propensity bounds")

        self._seed = int(seed)
        self._true_rank = int(true_rank)
        self._regime_family = str(regime_family)
        self._n_entities = int(n_entities)
        self._ambient_dim = int(ambient_dim)
        self._n_contexts = int(n_contexts)
        self._delay = int(delay)
        self._missing_rate = float(missing_rate)
        self._noise_std = float(noise_std)
        self._signal_gain = float(signal_gain)
        self._expose_context = bool(expose_context)
        self._permute_entities = bool(permute_entities)
        self._flip_unselected = bool(flip_unselected)
        self._missing_payload = str(missing_payload)
        self._propensity_min = float(propensity_min)
        self._propensity_max = float(propensity_max)

        axis_rng = torch.Generator().manual_seed(self._seed)
        raw_axes = torch.stack(
            [_random_orthonormal_rows(axis_rng, self._true_rank, self._ambient_dim) for _ in range(self._n_contexts)],
            dim=0,
        )  # (n_contexts, r*, ambient_dim)
        if self._true_rank == 0:
            self._axis_perm = ()
            self._axis_inv_perm = ()
            self._axis_names = ()
            self._axes = raw_axes
        else:
            if axis_perm is None:
                self._axis_perm = tuple(range(self._true_rank))
            else:
                perm_t = tuple(int(p) for p in axis_perm)
                if sorted(perm_t) != list(range(self._true_rank)):
                    raise ValueError("axis_perm must be a permutation of range(true_rank)")
                self._axis_perm = perm_t
            inv = [0] * self._true_rank
            for new_idx, old_idx in enumerate(self._axis_perm):
                inv[old_idx] = new_idx
            self._axis_inv_perm = tuple(inv)
            if axis_names is None:
                self._axis_names = tuple(f"latent_{i}" for i in self._axis_perm)
            else:
                if len(axis_names) != self._true_rank:
                    raise ValueError("axis_names length must equal true_rank")
                self._axis_names = tuple(str(name) for name in axis_names)
            # Store private axes internally in permuted/relabeled order.
            self._axes = raw_axes[:, list(self._axis_perm), :].contiguous()

        self._sign = 2 * int(torch.randint(2, (), generator=axis_rng).item()) - 1
        self._rng = torch.Generator().manual_seed(self._seed + int(stream_offset))
        self._perm_rng = torch.Generator().manual_seed(self._seed + int(stream_offset) + 77)
        self._miss_rng = torch.Generator().manual_seed(self._seed + int(stream_offset) + 193)
        self._counterfactual_rng = torch.Generator().manual_seed(self._seed + int(stream_offset) + 911)

        self._pending: deque[tuple[int, int, PublicReceipt]] = deque()
        self._issued_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._private_unselected_log: list[torch.Tensor] = []

    @property
    def delay(self) -> int:
        return self._delay

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def _canonical_axes(self) -> torch.Tensor:
        if self._true_rank == 0:
            return self._axes
        return self._axes[:, list(self._axis_inv_perm), :]

    def _sample_scene(self, rng: torch.Generator, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx = torch.randint(self._n_contexts, (batch_size,), generator=rng, dtype=torch.long)
        z_canon = torch.randn(batch_size, self._n_entities, self._true_rank, generator=rng, dtype=torch.float32)
        noise = self._noise_std * torch.randn(batch_size, self._n_entities, self._ambient_dim, generator=rng, dtype=torch.float32)
        # Keep private latent view permuted internally, mix strictly in canonical order
        # so relabeling/permuting oracle latent axes cannot change observations by even 1 ULP.
        axes_c = self._canonical_axes()
        if self._true_rank == 0:
            x_obs = torch.randn(batch_size, self._n_entities, self._ambient_dim, generator=rng, dtype=torch.float32)
        else:
            z_perm = z_canon[:, :, list(self._axis_perm)] if self._axis_perm else z_canon
            z_for_mix = z_perm[:, :, list(self._axis_inv_perm)]
            x_sig = torch.einsum("bnr,brd->bnd", z_for_mix, axes_c[ctx])
            # Add isotropic background variance so nuisance ambient dims are indistinguishable by norm alone.
            bg = torch.randn(batch_size, self._n_entities, self._ambient_dim, generator=rng, dtype=torch.float32)
            proj_bg = torch.einsum("bnd,brd->bnr", bg, axes_c[ctx])
            orth_bg = bg - torch.einsum("bnr,brd->bnd", proj_bg, axes_c[ctx])
            x_obs = x_sig + orth_bg + noise
        if self._permute_entities:
            perm = torch.randperm(self._n_entities, generator=self._perm_rng)
            x_obs = x_obs[:, perm, :].contiguous()
            if self._true_rank > 0:
                z_canon = z_canon[:, perm, :].contiguous()
        return ctx, z_canon, x_obs

    def _draw_arm_bit(
        self,
        rng: torch.Generator,
        z_canon: torch.Tensor,
        action: torch.Tensor,
    ) -> torch.Tensor:
        if self._true_rank == 0:
            return (torch.rand(action.shape, generator=rng) < 0.5).to(torch.float32)
        score = _latent_score(z_canon, self._true_rank, self._regime_family)
        signed_act = (2 * action - 1).to(torch.float32)
        probs = torch.sigmoid(self._signal_gain * float(self._sign) * score * signed_act)
        return (torch.rand(probs.shape, generator=rng) < probs).to(torch.float32)

    def issue_batch(self, issue_tick: int, batch_size: int) -> PublicQuery:
        """Sample a new batch and return ONLY public observation fields (no outcome)."""
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if issue_tick in self._issued_cache:
            raise ValueError(f"issue_tick {issue_tick} already issued")
        ctx, z_canon, x_obs = self._sample_scene(self._rng, batch_size)
        self._issued_cache[int(issue_tick)] = (ctx, z_canon, x_obs.detach().clone())
        pub_ctx = ctx.detach().clone() if self._expose_context else None
        return PublicQuery(x_obs=x_obs.detach().clone(), public_ctx=pub_ctx, issue_tick=int(issue_tick))

    def submit_actions(
        self,
        issue_tick: int,
        chosen_action: torch.Tensor,
        propensity: torch.Tensor | None = None,
    ) -> None:
        """Queue delayed single-arm outcome for ``issue_tick`` (strictly unavailable until arrival)."""
        key = int(issue_tick)
        if key not in self._issued_cache:
            raise ValueError(f"unknown issue_tick {issue_tick}")
        ctx, z_canon, x_obs = self._issued_cache.pop(key)
        act = chosen_action.detach().to(dtype=torch.long).clone()
        if act.shape != (x_obs.size(0),) or not bool(((act == 0) | (act == 1)).all()):
            raise ValueError("chosen_action must be binary shape (B,)")
        if propensity is None:
            if self._propensity_min == self._propensity_max:
                prop = torch.full((x_obs.size(0),), self._propensity_min, dtype=torch.float32)
            else:
                prop = self._propensity_min + (self._propensity_max - self._propensity_min) * torch.rand(
                    x_obs.size(0), generator=self._rng
                )
        else:
            prop = propensity.detach().to(dtype=torch.float32).clone()
        if prop.shape != (x_obs.size(0),) or not bool(((prop > 0.0) & (prop <= 1.0)).all()):
            raise ValueError("propensity must lie in (0, 1] with shape (B,)")

        # Draw strictly the selected arm's outcome on the primary RNG.
        selected_bit = self._draw_arm_bit(self._rng, z_canon, act)

        # Unselected outcome is isolated on a separate RNG and never leaves the oracle.
        unselected_bit = self._draw_arm_bit(self._counterfactual_rng, z_canon, 1 - act)
        if self._flip_unselected:
            unselected_bit = 1.0 - unselected_bit
        self._private_unselected_log.append(unselected_bit.detach().clone())

        if self._missing_rate > 0.0:
            missing_bit = torch.rand(act.shape, generator=self._miss_rng) < self._missing_rate
        else:
            missing_bit = torch.zeros(act.shape, dtype=torch.bool)

        emitted_bit = selected_bit.clone()
        if bool(missing_bit.any()):
            if self._missing_payload == "zero":
                emitted_bit = torch.where(missing_bit, torch.zeros_like(emitted_bit), emitted_bit)
            elif self._missing_payload == "nan":
                emitted_bit = torch.where(missing_bit, torch.full_like(emitted_bit, float("nan")), emitted_bit)
            else:
                emitted_bit = torch.where(missing_bit, 1.0 - emitted_bit, emitted_bit)

        arrival_tick = key + self._delay
        pub_ctx = ctx.detach().clone() if self._expose_context else None
        receipt = PublicReceipt(
            x_obs=x_obs.detach().clone(),
            public_ctx_or_none=pub_ctx,
            chosen_action=act,
            delayed_bit_on_arrival=emitted_bit.detach().clone(),
            propensity=prop,
            issue_tick=key,
            arrival_tick=arrival_tick,
            missing_bit=missing_bit.detach().clone(),
        )
        self._pending.append((arrival_tick, key, receipt))

    def step_uniform_and_drain(self, current_tick: int, batch_size: int | None) -> list[PublicReceipt]:
        """Issue one uniform-action batch (if ``batch_size`` given) and emit mature receipts."""
        arrived = self.drain_arrived(current_tick)
        if batch_size is not None:
            query = self.issue_batch(current_tick, batch_size)
            bsz = query.x_obs.size(0)
            if self._propensity_min == 0.5 and self._propensity_max == 0.5:
                act = torch.randint(2, (bsz,), generator=self._rng, dtype=torch.long)
                chosen_p = torch.full((bsz,), 0.5, dtype=torch.float32)
            else:
                prop = self._propensity_min + (self._propensity_max - self._propensity_min) * torch.rand(
                    bsz, generator=self._rng
                )
                p1 = torch.where(torch.randint(2, (bsz,), generator=self._rng) == 1, prop, 1.0 - prop)
                u = torch.rand(bsz, generator=self._rng)
                act = (u < p1).to(torch.long)
                chosen_p = torch.where(act == 1, p1, 1.0 - p1)
            self.submit_actions(current_tick, act, chosen_p)
        return arrived

    def drain_arrived(self, current_tick: int) -> list[PublicReceipt]:
        """Return ONLY receipts whose ``arrival_tick <= current_tick``."""
        tick = int(current_tick)
        ready: list[PublicReceipt] = []
        keep: deque[tuple[int, int, PublicReceipt]] = deque()
        while self._pending:
            arr_t, iss_t, rec = self._pending.popleft()
            if arr_t <= tick:
                ready.append(rec)
            else:
                keep.append((arr_t, iss_t, rec))
        self._pending = keep
        return ready

    def sample_eval_stream(
        self,
        n_samples: int,
        eval_offset: int = 2_000_000,
    ) -> tuple[torch.Tensor, torch.Tensor | None, Callable[[torch.Tensor], tuple[torch.Tensor, float]]]:
        """Generate an isolated R3-derived evaluation batch without exposing oracle state."""
        eval_rng = torch.Generator().manual_seed(self._seed + int(eval_offset))
        ctx, z_canon, x_obs = self._sample_scene(eval_rng, n_samples)
        pub_ctx = ctx.detach().clone() if self._expose_context else None
        # Hold private variables solely inside the scoring closure returned to the harness.
        z_priv = z_canon.detach().clone()
        true_rank = self._true_rank
        family = self._regime_family
        sign = self._sign
        gain = self._signal_gain

        def score_actions(pred_action: torch.Tensor) -> tuple[torch.Tensor, float]:
            act = pred_action.detach().to(dtype=torch.long)
            sc_rng = torch.Generator().manual_seed(self._seed + int(eval_offset) + 555)
            if true_rank == 0:
                hits = (torch.rand(act.shape, generator=sc_rng) < 0.5).to(torch.float32)
            else:
                score = _latent_score(z_priv, true_rank, family)
                signed_act = (2 * act - 1).to(torch.float32)
                probs = torch.sigmoid(gain * float(sign) * score * signed_act)
                hits = (torch.rand(probs.shape, generator=sc_rng) < probs).to(torch.float32)
            return hits, float(hits.mean().item())

        return x_obs.detach().clone(), pub_ctx, score_actions


def _smooth_squash(vec: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    norm_sq = (vec * vec).sum(dim=-1, keepdim=True)
    scale = norm_sq / ((1.0 + norm_sq) * torch.sqrt(norm_sq + eps))
    return vec * scale


class EntityEncoder(nn.Module):
    """Permutation-equivariant gated-bilinear entity encoder with optional public context."""

    def __init__(self, ambient_dim: int, content_dim: int, ctx_dim: int = 4, n_contexts: int = 2) -> None:
        super().__init__()
        self.ambient_dim = int(ambient_dim)
        self.content_dim = int(content_dim)
        self.ctx_dim = int(ctx_dim)
        self.n_contexts = int(n_contexts)
        hidden = 2 * self.content_dim
        self.in_u = nn.Linear(self.ambient_dim + self.ctx_dim, hidden)
        self.in_v = nn.Linear(self.ambient_dim + self.ctx_dim, hidden)
        self.out = nn.Sequential(
            nn.Linear(hidden, self.content_dim),
            nn.SiLU(),
            nn.Linear(self.content_dim, self.content_dim),
        )

    def forward(self, x_obs: torch.Tensor, ctx_embed: torch.Tensor) -> torch.Tensor:
        centered = x_obs - x_obs.mean(dim=1, keepdim=True)
        ctx_exp = ctx_embed.unsqueeze(1).expand(-1, centered.size(1), -1)
        joined = torch.cat([centered, ctx_exp], dim=-1)
        return self.out(F.silu(self.in_u(joined)) * self.in_v(joined))


class ContextEstimator(nn.Module):
    """Handles observed public context IDs or infers soft latent context when hidden."""

    def __init__(self, ambient_dim: int, ctx_dim: int = 4, n_contexts: int = 2) -> None:
        super().__init__()
        self.n_contexts = int(n_contexts)
        self.ctx_dim = int(ctx_dim)
        self.observed_embed = nn.Embedding(self.n_contexts, self.ctx_dim)
        self.latent_prototypes = nn.Parameter(torch.randn(self.n_contexts, self.ctx_dim) * 0.2)
        in_stats = ambient_dim + (ambient_dim * (ambient_dim + 1)) // 2
        self.register_buffer("tri_ij", torch.triu_indices(ambient_dim, ambient_dim))
        self.infer_net = nn.Sequential(
            nn.Linear(in_stats, 16),
            nn.SiLU(),
            nn.Linear(16, self.n_contexts),
        )

    def forward(self, x_obs: torch.Tensor, public_ctx: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, n_ent, _ = x_obs.shape
        if public_ctx is not None:
            ctx = public_ctx.to(dtype=torch.long)
            emb = self.observed_embed(ctx)
            probs = F.one_hot(ctx, num_classes=self.n_contexts).to(dtype=x_obs.dtype)
            return emb, probs
        # Hidden context: infer strictly from permutation-invariant entity moments.
        mean_feat = x_obs.mean(dim=1)
        centered = x_obs - mean_feat.unsqueeze(1)
        cov = (centered.transpose(1, 2) @ centered) / max(1, n_ent - 1)
        upper = cov[:, self.tri_ij[0], self.tri_ij[1]]
        stats = torch.cat([mean_feat, upper], dim=-1)
        probs = F.softmax(self.infer_net(stats), dim=-1)
        emb = probs @ self.latent_prototypes
        return emb, probs


class SlotAgreementRouter(nn.Module):
    """CapsNet prediction-vote casting and iterative agreement routing to K_max role slots."""

    def __init__(self, content_dim: int, k_max: int, routing_iters: int = 3) -> None:
        super().__init__()
        self.content_dim = int(content_dim)
        self.k_max = int(k_max)
        self.routing_iters = int(routing_iters)
        # Shared per-slot vote matrices; identical across entities => exact equivariance.
        self.vote_weight = nn.Parameter(
            torch.randn(self.k_max, self.content_dim, self.content_dim) / math.sqrt(self.content_dim)
        )
        self.vote_bias = nn.Parameter(torch.zeros(self.k_max, self.content_dim))

    def forward(
        self,
        entity_states: torch.Tensor,
        slot_gates: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(slot_capsules, route_weights, votes)``."""
        bsz, n_ent, _ = entity_states.shape
        votes = torch.einsum("bnd,kde->bnke", entity_states, self.vote_weight) + self.vote_bias.view(1, 1, self.k_max, -1)
        logits = torch.zeros(bsz, n_ent, self.k_max, device=entity_states.device, dtype=entity_states.dtype)
        route_w = F.softmax(logits, dim=-1)
        capsules = torch.zeros(bsz, self.k_max, self.content_dim, device=entity_states.device, dtype=entity_states.dtype)
        for step in range(self.routing_iters):
            route_w = F.softmax(logits, dim=-1)
            weighted = (route_w.unsqueeze(-1) * votes).sum(dim=1)
            gated = weighted * slot_gates.unsqueeze(-1)
            capsules = _smooth_squash(gated)
            if step + 1 < self.routing_iters:
                agreement = (votes * capsules.unsqueeze(1)).sum(dim=-1)
                logits = logits + agreement
        return capsules, route_w, votes


class ConceptualFieldBinder(nn.Module):
    """Content-by-role outer-product binding into a permutation-invariant Conceptual Field."""

    def __init__(self, content_dim: int, role_dim: int, k_max: int) -> None:
        super().__init__()
        self.content_dim = int(content_dim)
        self.role_dim = int(role_dim)
        self.k_max = int(k_max)
        self.role_basis = nn.Parameter(torch.randn(self.k_max, self.role_dim) / math.sqrt(self.role_dim))
        self.slot_content_proj = nn.Linear(self.content_dim, self.content_dim)

    def forward(
        self,
        entity_states: torch.Tensor,
        route_w: torch.Tensor,
        slot_gates: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(global_field, per_slot_field, per_entity_role)``."""
        # Per-entity soft role vector preserves exact entity permutation equivariance.
        gated_role = self.role_basis.unsqueeze(0) * slot_gates.unsqueeze(-1)  # (B, K, d_r)
        per_entity_role = torch.einsum("bnk,bkd->bnd", route_w, gated_role)  # (B, N, d_r)
        content_p = self.slot_content_proj(entity_states)  # (B, N, d_c)
        n_ent = max(1, entity_states.size(1))
        per_slot_field = torch.einsum("bnk,bnc,bkd->bkcd", route_w, content_p, gated_role) / float(n_ent)
        global_field = per_slot_field.sum(dim=1)  # (B, d_c, d_r)
        return global_field, per_slot_field, per_entity_role


class LatentSlotGraph(nn.Module):
    """Candidate-free G_latent(x) pairwise slot message passing (distinct from static/RandWire G_comp)."""

    graph_kind: str = "candidate_free_G_latent"
    uses_static_comp_graph: bool = False
    candidate_edge_list: None = None

    def __init__(self, slot_dim: int, attn_dim: int = 8) -> None:
        super().__init__()
        self.slot_dim = int(slot_dim)
        self.attn_dim = int(attn_dim)
        self.q_proj = nn.Linear(self.slot_dim, self.attn_dim, bias=False)
        self.k_proj = nn.Linear(self.slot_dim, self.attn_dim, bias=False)
        self.msg_net = nn.Sequential(
            nn.Linear(3 * self.slot_dim, self.slot_dim),
            nn.SiLU(),
            nn.Linear(self.slot_dim, self.slot_dim),
        )

    def forward(self, slot_states: torch.Tensor, slot_gates: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute dynamic pairwise slot weights and aggregated messages."""
        q = self.q_proj(slot_states)
        k = self.k_proj(slot_states)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.attn_dim)
        raw_attn = F.softmax(scores, dim=-1)
        # Silence incoming messages from shrunken slots without introducing NaN logs.
        attn = raw_attn * slot_gates.unsqueeze(1)
        src = slot_states.unsqueeze(1).expand(-1, slot_states.size(1), -1, -1)
        dst = slot_states.unsqueeze(2).expand(-1, -1, slot_states.size(1), -1)
        pair_in = torch.cat([dst, src, dst * src], dim=-1)
        pair_msg = self.msg_net(pair_in)
        agg = (attn.unsqueeze(-1) * pair_msg).sum(dim=2)
        return agg, attn


class ConstraintRelaxation(nn.Module):
    """Iterative damped constraint relaxation over candidate-free G_latent(x) slot states."""

    def __init__(self, slot_dim: int, relax_steps: int = 2, attn_dim: int = 8) -> None:
        super().__init__()
        self.relax_steps = int(relax_steps)
        self.latent_graph = LatentSlotGraph(slot_dim=slot_dim, attn_dim=attn_dim)
        self.update_net = nn.Sequential(
            nn.Linear(2 * slot_dim, slot_dim),
            nn.SiLU(),
            nn.Linear(slot_dim, slot_dim),
        )
        self.damping_logit = nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        slot_states: torch.Tensor,
        slot_gates: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(relaxed_slots, final_attn, residual_norm)``."""
        alpha = 0.5 * torch.sigmoid(self.damping_logit) + 0.1
        state = slot_states * slot_gates.unsqueeze(-1)
        attn = torch.zeros(
            state.size(0), state.size(1), state.size(1), device=state.device, dtype=state.dtype
        )
        total_delta = torch.zeros(state.size(0), device=state.device, dtype=state.dtype)
        for _ in range(self.relax_steps):
            msg, attn = self.latent_graph(state, slot_gates)
            delta = self.update_net(torch.cat([state, msg], dim=-1)) * slot_gates.unsqueeze(-1)
            next_state = (1.0 - alpha) * state + alpha * (state + delta)
            total_delta = total_delta + (next_state - state).pow(2).mean(dim=(1, 2)).sqrt()
            state = next_state
        return state, attn, total_delta / max(1, self.relax_steps)


class SharedCostEstimator(nn.Module):
    """Estimates shared compute-cost proxy strictly from learner-side gate and field summaries."""

    def __init__(self, slot_dim: int, ctx_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(slot_dim + ctx_dim + 2, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )

    def forward(
        self,
        relaxed_slots: torch.Tensor,
        ctx_embed: torch.Tensor,
        slot_gates: torch.Tensor,
        attn: torch.Tensor,
    ) -> torch.Tensor:
        pooled_slots = relaxed_slots.mean(dim=1)
        active_frac = slot_gates.mean(dim=1, keepdim=True)
        edge_density = attn.mean(dim=(1, 2)).unsqueeze(-1)
        feats = torch.cat([pooled_slots, ctx_embed, active_frac, edge_density], dim=-1)
        return F.softplus(self.net(feats)).squeeze(-1)


class ConditionalResponse(nn.Module):
    """Context-conditioned two-action logit decoder from bound Conceptual Field and relaxed slots."""

    def __init__(self, content_dim: int, role_dim: int, ctx_dim: int, hidden_dim: int = 24) -> None:
        super().__init__()
        in_dim = content_dim * role_dim + content_dim + ctx_dim + 1
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(
        self,
        global_field: torch.Tensor,
        relaxed_slots: torch.Tensor,
        ctx_embed: torch.Tensor,
        cost_pred: torch.Tensor,
    ) -> torch.Tensor:
        field_flat = global_field.flatten(1)
        slot_pool = relaxed_slots.sum(dim=1)
        feats = torch.cat([field_flat, slot_pool, ctx_embed, cost_pred.unsqueeze(-1)], dim=-1)
        return self.net(feats)


class HeldOutPredictor(nn.Module):
    """Entity-masked leave-one-entity-out decoder from the bound Conceptual Field (zero target leak)."""

    def __init__(self, content_dim: int, role_dim: int, ctx_dim: int, ambient_dim: int) -> None:
        super().__init__()
        in_dim = content_dim * role_dim + content_dim + ctx_dim
        self.decoder = nn.Sequential(
            nn.Linear(in_dim, 24),
            nn.SiLU(),
            nn.Linear(24, ambient_dim),
        )

    def forward(
        self,
        field_without_target: torch.Tensor,
        slots_without_target: torch.Tensor,
        ctx_embed_without_target: torch.Tensor,
    ) -> torch.Tensor:
        feats = torch.cat(
            [field_without_target.flatten(1), slots_without_target.sum(dim=1), ctx_embed_without_target],
            dim=-1,
        )
        return self.decoder(feats)


class AutonomousFieldNet(nn.Module):
    """Autonomous role-slot discovery network with zero oracle axes, rank, sign, or edge lists."""

    graph_kind: str = "candidate_free_G_latent"
    uses_static_comp_graph: bool = False

    def __init__(
        self,
        *,
        ambient_dim: int = 4,
        k_max: int = 6,
        content_dim: int = 12,
        role_dim: int = 4,
        ctx_dim: int = 4,
        n_contexts: int = 2,
        routing_iters: int = 3,
        relax_steps: int = 2,
    ) -> None:
        super().__init__()
        if k_max not in ALLOWED_K_MAX:
            raise ValueError(f"k_max must be in {ALLOWED_K_MAX}")
        self.ambient_dim = int(ambient_dim)
        self.k_max = int(k_max)
        self.content_dim = int(content_dim)
        self.role_dim = int(role_dim)
        self.ctx_dim = int(ctx_dim)
        self.n_contexts = int(n_contexts)

        self.context_estimator = ContextEstimator(ambient_dim=ambient_dim, ctx_dim=ctx_dim, n_contexts=n_contexts)
        self.entity_encoder = EntityEncoder(
            ambient_dim=ambient_dim, content_dim=content_dim, ctx_dim=ctx_dim, n_contexts=n_contexts
        )

        # Active-rank shrinkage gate logits: global bias + scene-conditioned adjustment.
        # No true rank or oracle axes are provided; shrinkage is purely learned.
        self.rank_gate_bias = nn.Parameter(torch.full((self.k_max,), 0.8))
        self.rank_gate_proj = nn.Linear(self.content_dim + self.ctx_dim, self.k_max)

        self.slot_router = SlotAgreementRouter(
            content_dim=content_dim, k_max=self.k_max, routing_iters=routing_iters
        )
        self.field_binder = ConceptualFieldBinder(
            content_dim=content_dim, role_dim=role_dim, k_max=self.k_max
        )
        self.constraint_relaxation = ConstraintRelaxation(
            slot_dim=content_dim, relax_steps=relax_steps, attn_dim=max(4, role_dim * 2)
        )
        self.shared_cost_estimator = SharedCostEstimator(slot_dim=content_dim, ctx_dim=ctx_dim)
        self.conditional_response = ConditionalResponse(
            content_dim=content_dim, role_dim=role_dim, ctx_dim=ctx_dim
        )
        self.held_out_predictor = HeldOutPredictor(
            content_dim=content_dim, role_dim=role_dim, ctx_dim=ctx_dim, ambient_dim=ambient_dim
        )
        # Double precision eliminates float32 accumulation drift in permutation equivariance.
        self.to(dtype=torch.float64)

    def _compute_gates(self, entity_states: torch.Tensor, ctx_embed: torch.Tensor) -> torch.Tensor:
        pooled = entity_states.mean(dim=1)
        gate_logits = self.rank_gate_bias.unsqueeze(0) + self.rank_gate_proj(torch.cat([pooled, ctx_embed], dim=-1))
        return torch.sigmoid(gate_logits)

    def _encode_set(
        self,
        x_obs: torch.Tensor,
        public_ctx: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        x_typed = x_obs.to(dtype=self.rank_gate_bias.dtype)
        ctx_embed, ctx_probs = self.context_estimator(x_typed, public_ctx)
        entity_states = self.entity_encoder(x_typed, ctx_embed)
        slot_gates = self._compute_gates(entity_states, ctx_embed)
        capsules, route_w, _ = self.slot_router(entity_states, slot_gates)
        global_field, per_slot_field, per_entity_role = self.field_binder(entity_states, route_w, slot_gates)
        relaxed_slots, attn, relax_residual = self.constraint_relaxation(capsules, slot_gates)
        cost_pred = self.shared_cost_estimator(relaxed_slots, ctx_embed, slot_gates, attn)
        return {
            "ctx_embed": ctx_embed,
            "ctx_probs": ctx_probs,
            "entity_states": entity_states,
            "slot_gates": slot_gates,
            "capsules": capsules,
            "route_w": route_w,
            "global_field": global_field,
            "per_slot_field": per_slot_field,
            "per_entity_role": per_entity_role,
            "relaxed_slots": relaxed_slots,
            "attn": attn,
            "relax_residual": relax_residual,
            "cost_pred": cost_pred,
        }

    def forward(
        self,
        x_obs: torch.Tensor,
        public_ctx: torch.Tensor | None = None,
        *,
        details: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if x_obs.ndim != 3 or x_obs.size(-1) != self.ambient_dim:
            raise ValueError(f"expected x_obs shape (B, N, {self.ambient_dim}), got {tuple(x_obs.shape)}")
        if x_obs.size(1) < 2:
            raise ValueError("need at least 2 entities")
        bundle = self._encode_set(x_obs, public_ctx)
        logits = self.conditional_response(
            bundle["global_field"],
            bundle["relaxed_slots"],
            bundle["ctx_embed"],
            bundle["cost_pred"],
        )
        if details:
            return logits, bundle
        return logits

    def reconstruct_held_out(
        self,
        x_obs: torch.Tensor,
        public_ctx: torch.Tensor | None,
        target_idx: int,
    ) -> torch.Tensor:
        """Predict entity ``target_idx`` strictly from ``x_{-target_idx}`` (zero target leak)."""
        n_ent = x_obs.size(1)
        idx = int(target_idx)
        if not (0 <= idx < n_ent):
            raise ValueError(f"target_idx {idx} out of bounds for {n_ent} entities")
        if idx == 0:
            x_minus = x_obs[:, 1:, :]
        elif idx == n_ent - 1:
            x_minus = x_obs[:, :-1, :]
        else:
            x_minus = torch.cat([x_obs[:, :idx, :], x_obs[:, idx + 1 :, :]], dim=1)
        bundle = self._encode_set(x_minus, public_ctx)
        return self.held_out_predictor(
            bundle["global_field"], bundle["relaxed_slots"], bundle["ctx_embed"]
        )

    def reconstruct_held_out_all(
        self,
        x_obs: torch.Tensor,
        public_ctx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Leave-one-entity-out reconstruction for every entity ``0..N-1``."""
        preds = [self.reconstruct_held_out(x_obs, public_ctx, i) for i in range(x_obs.size(1))]
        return torch.stack(preds, dim=1)


def receipt_loss(
    model: AutonomousFieldNet,
    receipt: PublicReceipt,
    *,
    target_idx: int,
    held_out_weight: float = 0.02,
    rank_penalty_weight: float = 0.002,
    cost_align_weight: float = 0.02,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute delayed single-readout BCE + held-out reconstruction + shrinkage loss."""
    logits, bundle = model(receipt.x_obs, receipt.public_ctx_or_none, details=True)
    selected_logits = logits.gather(1, receipt.chosen_action.unsqueeze(1)).squeeze(1)

    valid_mask = ~receipt.missing_bit.to(dtype=torch.bool)
    n_valid = int(valid_mask.sum().item())
    n_missing = int(receipt.missing_bit.numel() - n_valid)

    # Strictly zero out missing entries before BCE so NaN/flipped payloads have zero effect.
    safe_targets = torch.where(
        valid_mask,
        receipt.delayed_bit_on_arrival.to(dtype=selected_logits.dtype),
        torch.zeros_like(selected_logits),
    )
    if n_valid > 0:
        valid_logits = selected_logits[valid_mask]
        valid_targets = safe_targets[valid_mask]
        valid_prop = receipt.propensity.to(dtype=selected_logits.dtype)[valid_mask]
        # Normalized IPS weight: equals 1.0 exactly under uniform logging propensity=0.5.
        ips_w = torch.clamp(0.5 / valid_prop, min=0.1, max=10.0)
        bce_vec = F.binary_cross_entropy_with_logits(valid_logits, valid_targets, reduction="none")
        bce_loss = (bce_vec * ips_w).sum() / ips_w.sum()
    else:
        bce_loss = selected_logits.sum() * 0.0

    # Leave-one-entity-out held-out reconstruction strictly excludes target_idx.
    target_vec = receipt.x_obs[:, target_idx, :].detach().to(dtype=selected_logits.dtype)
    pred_vec = model.reconstruct_held_out(receipt.x_obs, receipt.public_ctx_or_none, target_idx)
    ho_loss = F.mse_loss(pred_vec, target_vec)

    gates = bundle["slot_gates"]
    rank_loss = gates.mean()
    cost_target = (gates.mean(dim=1) + bundle["attn"].mean(dim=(1, 2))).detach()
    cost_loss = F.smooth_l1_loss(bundle["cost_pred"], cost_target)

    total = bce_loss + held_out_weight * ho_loss + rank_penalty_weight * rank_loss + cost_align_weight * cost_loss
    metrics = {
        "loss_total": float(total.detach().item()),
        "loss_bce": float(bce_loss.detach().item()),
        "loss_held_out": float(ho_loss.detach().item()),
        "loss_rank": float(rank_loss.detach().item()),
        "loss_cost": float(cost_loss.detach().item()),
        "n_valid": n_valid,
        "n_missing": n_missing,
    }
    return total, metrics


def effective_rank_stats(gates: torch.Tensor) -> dict[str, float]:
    """Summarize learned active-rank shrinkage gates without referencing any oracle rank."""
    g = gates.detach().to(dtype=torch.float64)
    per_sample_sum = g.sum(dim=1)
    per_sample_sq = (g * g).sum(dim=1)
    participation = (per_sample_sum * per_sample_sum) / (per_sample_sq + 1e-12)
    return {
        "active_gate_mean": float(g.mean().item()),
        "effective_rank_sum": float(per_sample_sum.mean().item()),
        "participation_ratio": float(participation.mean().item()),
        "active_slots_gt_05": float((g > 0.5).to(dtype=torch.float64).sum(dim=1).mean().item()),
    }


def check_entity_permutation_equivariance(
    model: AutonomousFieldNet,
    x_obs: torch.Tensor,
    public_ctx: torch.Tensor | None,
    perm: Sequence[int] | None = None,
) -> dict[str, float]:
    """Measure per-entity equivariance and pooled invariance under entity permutation."""
    n_ent = x_obs.size(1)
    perm_list = list(reversed(range(n_ent))) if perm is None else [int(i) for i in perm]
    perm_t = torch.tensor(perm_list, dtype=torch.long)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            logits_a, bundle_a = model(x_obs, public_ctx, details=True)
            logits_b, bundle_b = model(x_obs[:, perm_t, :], public_ctx, details=True)
            ho_a = model.reconstruct_held_out_all(x_obs, public_ctx)
            ho_b = model.reconstruct_held_out_all(x_obs[:, perm_t, :], public_ctx)
            ent_diff = float((bundle_b["entity_states"] - bundle_a["entity_states"][:, perm_t, :]).abs().max().item())
            route_diff = float((bundle_b["route_w"] - bundle_a["route_w"][:, perm_t, :]).abs().max().item())
            role_diff = float(
                (bundle_b["per_entity_role"] - bundle_a["per_entity_role"][:, perm_t, :]).abs().max().item()
            )
            ho_diff = float((ho_b - ho_a[:, perm_t, :]).abs().max().item())
            logit_diff = float((logits_b - logits_a).abs().max().item())
            field_diff = float((bundle_b["global_field"] - bundle_a["global_field"]).abs().max().item())
            gate_diff = float((bundle_b["slot_gates"] - bundle_a["slot_gates"]).abs().max().item())
            cost_diff = float((bundle_b["cost_pred"] - bundle_a["cost_pred"]).abs().max().item())
    finally:
        if was_training:
            model.train()
    return {
        "entity_state_equiv_max_diff": ent_diff,
        "route_weight_equiv_max_diff": route_diff,
        "entity_role_equiv_max_diff": role_diff,
        "held_out_equiv_max_diff": ho_diff,
        "logits_inv_max_diff": logit_diff,
        "field_inv_max_diff": field_diff,
        "gate_inv_max_diff": gate_diff,
        "cost_inv_max_diff": cost_diff,
        "max_diff": max(ent_diff, route_diff, role_diff, ho_diff, logit_diff, field_diff, gate_diff, cost_diff),
    }


def verify_object_graph_isolation(
    roots: Sequence[Any],
    oracle: OracleSceneProcess,
) -> dict[str, Any]:
    """Traverse Python object graph reachable from learner roots for zero oracle refs/closures."""
    forbidden_ids: set[int] = {id(oracle)}
    forbidden_ptrs: set[int] = set()
    for attr in ("_axes", "_rng", "_perm_rng", "_miss_rng", "_counterfactual_rng", "_pending", "_issued_cache", "_private_unselected_log"):
        if hasattr(oracle, attr):
            val = getattr(oracle, attr)
            forbidden_ids.add(id(val))
            if isinstance(val, torch.Tensor) and val.numel() > 0:
                forbidden_ptrs.add(int(val.data_ptr()))
            if isinstance(val, list):
                for item in val:
                    forbidden_ids.add(id(item))
                    if isinstance(item, torch.Tensor) and item.numel() > 0:
                        forbidden_ptrs.add(int(item.data_ptr()))

    visited: set[int] = set()
    stack: list[tuple[Any, str]] = [(r, f"root[{i}]") for i, r in enumerate(roots)]
    oracle_hits: list[str] = []
    ptr_hits: list[str] = []
    closure_hits: list[str] = []
    nodes_scanned = 0

    while stack and nodes_scanned < 25000:
        obj, path = stack.pop()
        oid = id(obj)
        if oid in visited:
            continue
        visited.add(oid)
        nodes_scanned += 1

        if oid in forbidden_ids or isinstance(obj, OracleSceneProcess):
            oracle_hits.append(path)
            continue
        if isinstance(obj, torch.Tensor):
            if obj.numel() > 0 and int(obj.data_ptr()) in forbidden_ptrs:
                ptr_hits.append(path)
            continue
        if isinstance(obj, (type, int, float, str, bytes, bool, type(None))):
            continue
        # Do not descend into top-level imported modules; only learner-owned object state and closures.
        if type(obj).__name__ == "module":
            continue

        # Check callable closures explicitly.
        cl = getattr(obj, "__closure__", None)
        if cl:
            for ci, cell in enumerate(cl):
                try:
                    cval = cell.cell_contents
                except ValueError:
                    continue
                if id(cval) in forbidden_ids or isinstance(cval, OracleSceneProcess):
                    closure_hits.append(f"{path}.__closure__[{ci}]")
                else:
                    stack.append((cval, f"{path}.__closure__[{ci}]"))

        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in ("__globals__", "__builtins__"):
                    continue
                stack.append((v, f"{path}[{k!r}]"))
        elif isinstance(obj, (list, tuple, set, frozenset)):
            for i, v in enumerate(obj):
                stack.append((v, f"{path}[{i}]"))
        else:
            if hasattr(obj, "__self__"):
                stack.append((obj.__self__, f"{path}.__self__"))
            if hasattr(obj, "__dict__"):
                for k, v in obj.__dict__.items():
                    stack.append((v, f"{path}.{k}"))
            slots = getattr(type(obj), "__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            for s in slots:
                if hasattr(obj, s):
                    stack.append((getattr(obj, s), f"{path}.{s}"))

    return {
        "ok": len(oracle_hits) == 0 and len(ptr_hits) == 0 and len(closure_hits) == 0,
        "nodes_scanned": nodes_scanned,
        "oracle_ref_hits": oracle_hits,
        "private_tensor_ptr_hits": ptr_hits,
        "closure_hits": closure_hits,
    }


def check_no_legacy_operator_names(model: nn.Module) -> dict[str, Any]:
    """Verify zero legacy operator abbreviations appear in module/class/parameter names."""
    hits: list[str] = []
    for mod_name, mod in model.named_modules():
        cls_name = type(mod).__name__
        for legacy in LEGACY_OPERATOR_NAMES:
            if legacy == cls_name or f"_{legacy}" in cls_name or f"{legacy}_" in cls_name:
                hits.append(f"class:{cls_name}")
            if legacy.lower() in mod_name.lower().split("_"):
                hits.append(f"attr:{mod_name}")
    for p_name, _ in model.named_parameters():
        parts = p_name.replace(".", "_").lower().split("_")
        for legacy in LEGACY_OPERATOR_NAMES:
            if legacy.lower() in parts:
                hits.append(f"param:{p_name}")
    return {"ok": len(hits) == 0, "hits": hits}


def run_single_training_trial(
    *,
    seed: int,
    seed_pool: str,
    true_rank: int,
    regime_family: str,
    k_max: int,
    expose_context: bool,
    permute_entities: bool,
    rounds: int = 80,
    batch_size: int = 32,
    delay: int = 2,
    missing_rate: float = 0.08,
    n_entities: int = 6,
    ambient_dim: int = 4,
    n_eval: int = 512,
    lr: float = 0.02,
    stream_offset: int = 1_000_000,
    eval_offset: int = 2_000_000,
    init_offset: int = 3_000_000,
    flip_unselected: bool = False,
    axis_perm: Sequence[int] | None = None,
    axis_names: Sequence[str] | None = None,
    missing_payload: str = "zero",
) -> dict[str, Any]:
    """Run one strictly isolated CPU training + evaluation trial and return summary + artifacts."""
    t_wall0 = time.perf_counter()
    init_seed = int(seed) + int(init_offset)
    configure_cpu_determinism(init_seed)

    oracle = OracleSceneProcess(
        seed=seed,
        true_rank=true_rank,
        regime_family=regime_family,
        n_entities=n_entities,
        ambient_dim=ambient_dim,
        delay=delay,
        missing_rate=missing_rate,
        expose_context=expose_context,
        permute_entities=permute_entities,
        stream_offset=stream_offset,
        axis_perm=axis_perm,
        axis_names=axis_names,
        flip_unselected=flip_unselected,
        missing_payload=missing_payload,
    )
    model = AutonomousFieldNet(
        ambient_dim=ambient_dim,
        k_max=k_max,
        content_dim=12,
        role_dim=4,
        ctx_dim=4,
        n_contexts=2,
        routing_iters=3,
        relax_steps=2,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    t_train0 = time.perf_counter()
    arrived_batches = 0
    total_valid = 0
    total_missing = 0
    loss_history: list[dict[str, float]] = []
    min_arrival_lag = None
    first_arrival_tick = None

    total_ticks = rounds + delay
    for tick in range(total_ticks):
        bsz = batch_size if tick < rounds else None
        arrived = oracle.step_uniform_and_drain(tick, bsz)
        for rec in arrived:
            lag = rec.arrival_tick - rec.issue_tick
            min_arrival_lag = lag if min_arrival_lag is None else min(min_arrival_lag, lag)
            if first_arrival_tick is None:
                first_arrival_tick = rec.arrival_tick
            arrived_batches += 1
            optimizer.zero_grad(set_to_none=True)
            target_idx = (arrived_batches - 1) % n_entities
            loss, metrics = receipt_loss(model, rec, target_idx=target_idx)
            total_valid += metrics["n_valid"]
            total_missing += metrics["n_missing"]
            if metrics["n_valid"] > 0:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
            loss_history.append(metrics)

    t_train1 = time.perf_counter()

    # Evaluation uses R3-derived eval_offset only (never R4/R5 seeds).
    model.eval()
    x_eval, ctx_eval, score_fn = oracle.sample_eval_stream(n_eval, eval_offset=eval_offset)
    with torch.no_grad():
        eval_logits, eval_bundle = model(x_eval, ctx_eval, details=True)
        pred_action = eval_logits.argmax(dim=1)
        _, eval_acc = score_fn(pred_action)
        ho_preds = model.reconstruct_held_out_all(x_eval[:64], None if ctx_eval is None else ctx_eval[:64])
        x_eval_typed = x_eval[:64].to(dtype=ho_preds.dtype)
        ho_mse = float(F.mse_loss(ho_preds, x_eval_typed).item())
        ho_zero_mse = float((x_eval_typed * x_eval_typed).mean().item())
        rank_stats = effective_rank_stats(eval_bundle["slot_gates"])
        shared_cost_mean = float(eval_bundle["cost_pred"].mean().item())
        relax_res_mean = float(eval_bundle["relax_residual"].mean().item())
        arm1_rate = float(pred_action.to(torch.float32).mean().item())
    perm_stats = check_entity_permutation_equivariance(model, x_eval[:16], None if ctx_eval is None else ctx_eval[:16])
    t_eval1 = time.perf_counter()

    rss_peak_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    final_window = loss_history[-10:] if len(loss_history) >= 10 else loss_history
    early_window = loss_history[:10] if len(loss_history) >= 10 else loss_history

    record = {
        "schema": 1,
        "node": "R3",
        "seed": int(seed),
        "seed_pool": str(seed_pool),
        "init_seed": int(init_seed),
        "stream_seed": int(seed) + int(stream_offset),
        "eval_seed": int(seed) + int(eval_offset),
        "regime_family": str(regime_family),
        "true_rank_oracle_only": int(true_rank),
        "k_max": int(k_max),
        "expose_context": bool(expose_context),
        "permute_entities": bool(permute_entities),
        "n_entities": int(n_entities),
        "ambient_dim": int(ambient_dim),
        "rounds": int(rounds),
        "batch_size": int(batch_size),
        "delay": int(delay),
        "missing_rate": float(missing_rate),
        "params": int(sum(p.numel() for p in model.parameters())),
        "graph_kind": model.graph_kind,
        "uses_static_comp_graph": model.uses_static_comp_graph,
        "arrived_batches": int(arrived_batches),
        "first_arrival_tick": first_arrival_tick,
        "min_arrival_lag": min_arrival_lag,
        "valid_reads": int(total_valid),
        "missing_excluded_reads": int(total_missing),
        "early_bce": round(float(np.mean([m["loss_bce"] for m in early_window])), 6),
        "final_bce": round(float(np.mean([m["loss_bce"] for m in final_window])), 6),
        "final_held_out_mse_train": round(float(np.mean([m["loss_held_out"] for m in final_window])), 6),
        "eval_reads": int(n_eval),
        "eval_accuracy": round(eval_acc, 6),
        "eval_arm1_rate": round(arm1_rate, 6),
        "eval_held_out_mse": round(ho_mse, 6),
        "eval_held_out_zero_baseline_mse": round(ho_zero_mse, 6),
        "model_dtype": str(model.rank_gate_bias.dtype),
        "oracle_score_centered": True,
        "active_gate_mean": round(rank_stats["active_gate_mean"], 6),
        "effective_rank_sum": round(rank_stats["effective_rank_sum"], 6),
        "participation_ratio": round(rank_stats["participation_ratio"], 6),
        "active_slots_gt_05": round(rank_stats["active_slots_gt_05"], 6),
        "shared_cost_mean": round(shared_cost_mean, 6),
        "relax_residual_mean": round(relax_res_mean, 6),
        "perm_equiv_max_diff": float(perm_stats["max_diff"]),
        "train_ms": round(1000.0 * (t_train1 - t_train0), 3),
        "eval_ms": round(1000.0 * (t_eval1 - t_train1), 3),
        "wall_ms": round(1000.0 * (t_eval1 - t_wall0), 3),
        "rss_peak_mib": round(float(rss_peak_mib), 3),
    }
    return {"record": record, "model": model, "optimizer": optimizer, "oracle": oracle, "eval_logits": eval_logits}


def run_contamination_suite(lock_info: dict[str, Any]) -> dict[str, Any]:
    """Run all 5 required automated contamination tests on L1 R3 seeds."""
    s_base = lock_info["train_seeds"][0]
    s_hidden = lock_info["hidden_context_seeds"][0]
    s_off = lock_info["role_stream_offset"]
    e_off = lock_info["role_eval_offset"]
    i_off = lock_info["role_init_offset"]

    # (i) Unselected-outcome flip invariance (exact max_diff == 0.0)
    ra = run_single_training_trial(
        seed=s_base, seed_pool="train_seeds", true_rank=2, regime_family="weak_complementary",
        k_max=6, expose_context=True, permute_entities=False, rounds=16, batch_size=16,
        delay=2, missing_rate=0.1, n_eval=64, stream_offset=s_off, eval_offset=e_off, init_offset=i_off,
        flip_unselected=False,
    )
    rb = run_single_training_trial(
        seed=s_base, seed_pool="train_seeds", true_rank=2, regime_family="weak_complementary",
        k_max=6, expose_context=True, permute_entities=False, rounds=16, batch_size=16,
        delay=2, missing_rate=0.1, n_eval=64, stream_offset=s_off, eval_offset=e_off, init_offset=i_off,
        flip_unselected=True,
    )
    param_diff_i = max(
        float((pa - pb).abs().max().item()) for pa, pb in zip(ra["model"].parameters(), rb["model"].parameters())
    )
    logit_diff_i = float((ra["eval_logits"] - rb["eval_logits"]).abs().max().item())
    test_i = {
        "name": "unselected_outcome_flip_invariance",
        "param_max_diff": param_diff_i,
        "logit_max_diff": logit_diff_i,
        "max_diff": max(param_diff_i, logit_diff_i),
        "passed": (param_diff_i == 0.0 and logit_diff_i == 0.0),
    }

    # (ii) Oracle latent-axis perm/relabel invariance (exact max_diff == 0.0)
    rc = run_single_training_trial(
        seed=s_base, seed_pool="train_seeds", true_rank=3, regime_family="cubic_quartic_bundle",
        k_max=6, expose_context=True, permute_entities=False, rounds=16, batch_size=16,
        delay=2, missing_rate=0.05, n_eval=64, stream_offset=s_off, eval_offset=e_off, init_offset=i_off,
        axis_perm=(0, 1, 2), axis_names=("alpha", "beta", "gamma"),
    )
    rd = run_single_training_trial(
        seed=s_base, seed_pool="train_seeds", true_rank=3, regime_family="cubic_quartic_bundle",
        k_max=6, expose_context=True, permute_entities=False, rounds=16, batch_size=16,
        delay=2, missing_rate=0.05, n_eval=64, stream_offset=s_off, eval_offset=e_off, init_offset=i_off,
        axis_perm=(2, 0, 1), axis_names=("renamed_z", "renamed_x", "renamed_y"),
    )
    axis_tables_differ = (
        rc["oracle"]._axis_names != rd["oracle"]._axis_names
        and float((rc["oracle"]._axes - rd["oracle"]._axes).abs().max().item()) > 1e-2
    )
    param_diff_ii = max(
        float((pa - pb).abs().max().item()) for pa, pb in zip(rc["model"].parameters(), rd["model"].parameters())
    )
    logit_diff_ii = float((rc["eval_logits"] - rd["eval_logits"]).abs().max().item())
    test_ii = {
        "name": "oracle_latent_axis_perm_relabel_invariance",
        "axis_tables_differ": bool(axis_tables_differ),
        "param_max_diff": param_diff_ii,
        "logit_max_diff": logit_diff_ii,
        "max_diff": max(param_diff_ii, logit_diff_ii),
        "passed": (bool(axis_tables_differ) and param_diff_ii == 0.0 and logit_diff_ii == 0.0),
    }

    # (iii) Entity-permutation equivariance (< 1e-6) on both observed and hidden context
    x_obs_test = torch.randn(8, 6, 4, generator=torch.Generator().manual_seed(s_base + i_off))
    c_obs_test = torch.randint(2, (8,), generator=torch.Generator().manual_seed(s_hidden + i_off))
    eq_obs = check_entity_permutation_equivariance(ra["model"], x_obs_test, c_obs_test, perm=(3, 0, 5, 1, 4, 2))
    eq_hid = check_entity_permutation_equivariance(ra["model"], x_obs_test, None, perm=(4, 2, 0, 5, 1, 3))
    # Also verify leave-one-entity-out zero target leak.
    x_pert = x_obs_test.clone()
    x_pert[:, 2, :] = x_pert[:, 2, :] + 1000.0
    ra["model"].eval()
    with torch.no_grad():
        ho_orig = ra["model"].reconstruct_held_out(x_obs_test, c_obs_test, target_idx=2)
        ho_pert = ra["model"].reconstruct_held_out(x_pert, c_obs_test, target_idx=2)
        ho_target_leak = float((ho_orig - ho_pert).abs().max().item())
    max_eq = max(eq_obs["max_diff"], eq_hid["max_diff"])
    test_iii = {
        "name": "entity_permutation_equivariance",
        "observed_ctx_max_diff": eq_obs["max_diff"],
        "hidden_ctx_max_diff": eq_hid["max_diff"],
        "held_out_target_leak_max_diff": ho_target_leak,
        "max_diff": max_eq,
        "passed": (max_eq < 1e-6 and ho_target_leak == 0.0),
    }

    # (iv) Delayed arrival causality + missing receipt exclusion
    delay = 3
    oracle_d = OracleSceneProcess(
        seed=s_base, true_rank=2, regime_family="weak_complementary",
        delay=delay, missing_rate=0.0, stream_offset=s_off,
    )
    configure_cpu_determinism(s_base + i_off)
    m_d = AutonomousFieldNet(ambient_dim=4, k_max=6)
    init_params = [p.detach().clone() for p in m_d.parameters()]
    early_receipts = 0
    for t in range(delay):
        got = oracle_d.step_uniform_and_drain(t, 8)
        early_receipts += len(got)
    after_early_diff = max(float((p - q).abs().max().item()) for p, q in zip(m_d.parameters(), init_params))
    mature = oracle_d.drain_arrived(delay)
    min_lag = min(r.arrival_tick - r.issue_tick for r in mature) if mature else 0

    # Missing receipt exclusion test: flip vs nan payload on masked rows yields 0.0 diff.
    r_zero = run_single_training_trial(
        seed=s_base, seed_pool="train_seeds", true_rank=2, regime_family="weak_complementary",
        k_max=4, expose_context=True, permute_entities=False, rounds=12, batch_size=16,
        delay=3, missing_rate=0.35, n_eval=32, stream_offset=s_off, eval_offset=e_off, init_offset=i_off,
        missing_payload="zero",
    )
    r_nan = run_single_training_trial(
        seed=s_base, seed_pool="train_seeds", true_rank=2, regime_family="weak_complementary",
        k_max=4, expose_context=True, permute_entities=False, rounds=12, batch_size=16,
        delay=3, missing_rate=0.35, n_eval=32, stream_offset=s_off, eval_offset=e_off, init_offset=i_off,
        missing_payload="nan",
    )
    r_flip = run_single_training_trial(
        seed=s_base, seed_pool="train_seeds", true_rank=2, regime_family="weak_complementary",
        k_max=4, expose_context=True, permute_entities=False, rounds=12, batch_size=16,
        delay=3, missing_rate=0.35, n_eval=32, stream_offset=s_off, eval_offset=e_off, init_offset=i_off,
        missing_payload="flip",
    )
    miss_diff_nan = max(
        float((pa - pb).abs().max().item()) for pa, pb in zip(r_zero["model"].parameters(), r_nan["model"].parameters())
    )
    miss_diff_flip = max(
        float((pa - pb).abs().max().item()) for pa, pb in zip(r_zero["model"].parameters(), r_flip["model"].parameters())
    )
    test_iv = {
        "name": "delayed_arrival_causality_and_missing_exclusion",
        "delay": delay,
        "early_receipts_before_delay": early_receipts,
        "param_change_before_delay": after_early_diff,
        "mature_receipts_at_delay": len(mature),
        "min_arrival_lag": min_lag,
        "missing_excluded_reads": r_zero["record"]["missing_excluded_reads"],
        "missing_zero_vs_nan_max_diff": miss_diff_nan,
        "missing_zero_vs_flip_max_diff": miss_diff_flip,
        "passed": (
            early_receipts == 0
            and after_early_diff == 0.0
            and len(mature) == 1
            and min_lag >= delay
            and r_zero["record"]["missing_excluded_reads"] > 0
            and miss_diff_nan == 0.0
            and miss_diff_flip == 0.0
        ),
    }

    # (v) Object-graph traversal confirming zero oracle refs/closures reachable from learner
    sample_receipts = oracle_d.drain_arrived(delay + 2)
    iso = verify_object_graph_isolation(
        [ra["model"], ra["optimizer"], ra["eval_logits"], sample_receipts],
        ra["oracle"],
    )
    iso_d = verify_object_graph_isolation([m_d, sample_receipts], oracle_d)
    legacy = check_no_legacy_operator_names(ra["model"])
    test_v = {
        "name": "object_graph_zero_oracle_reachability",
        "trained_trial_isolation": iso,
        "delayed_queue_isolation": iso_d,
        "legacy_operator_name_check": legacy,
        "passed": bool(iso["ok"] and iso_d["ok"] and legacy["ok"]),
    }

    all_passed = all(t["passed"] for t in (test_i, test_ii, test_iii, test_iv, test_v))
    return {
        "all_passed": all_passed,
        "tests": {
            "i_unselected_flip": test_i,
            "ii_latent_axis_perm_relabel": test_ii,
            "iii_entity_perm_equivariance": test_iii,
            "iv_delayed_causality_and_missing": test_iv,
            "v_object_graph_isolation": test_v,
        },
    }


def _aggregate_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize multi-regime training runs cleanly by regime, rank, context, perm, and K_max."""
    by_rank: dict[str, Any] = {}
    for r in ALLOWED_TRUE_RANKS:
        sub = [row for row in records if row["true_rank_oracle_only"] == r]
        if sub:
            by_rank[str(r)] = {
                "n_runs": len(sub),
                "mean_eval_accuracy": round(float(np.mean([x["eval_accuracy"] for x in sub])), 6),
                "mean_effective_rank_sum": round(float(np.mean([x["effective_rank_sum"] for x in sub])), 6),
                "mean_participation_ratio": round(float(np.mean([x["participation_ratio"] for x in sub])), 6),
                "mean_active_gate": round(float(np.mean([x["active_gate_mean"] for x in sub])), 6),
                "mean_held_out_mse": round(float(np.mean([x["eval_held_out_mse"] for x in sub])), 6),
            }

    by_kmax: dict[str, Any] = {}
    for k in ALLOWED_K_MAX:
        sub = [row for row in records if row["k_max"] == k]
        if sub:
            by_kmax[str(k)] = {
                "n_runs": len(sub),
                "mean_eval_accuracy": round(float(np.mean([x["eval_accuracy"] for x in sub])), 6),
                "mean_effective_rank_sum": round(float(np.mean([x["effective_rank_sum"] for x in sub])), 6),
                "mean_active_slots_gt_05": round(float(np.mean([x["active_slots_gt_05"] for x in sub])), 6),
                "mean_train_ms": round(float(np.mean([x["train_ms"] for x in sub])), 3),
            }

    by_family: dict[str, Any] = {}
    for fam in REGIME_FAMILIES:
        sub = [row for row in records if row["regime_family"] == fam]
        if sub:
            sub_nz = [row for row in sub if row["true_rank_oracle_only"] > 0]
            by_family[fam] = {
                "n_runs": len(sub),
                "mean_eval_accuracy_all": round(float(np.mean([x["eval_accuracy"] for x in sub])), 6),
                "mean_eval_accuracy_rank_gt_0": round(float(np.mean([x["eval_accuracy"] for x in sub_nz])), 6)
                if sub_nz else None,
            }

    by_pool: dict[str, Any] = {}
    for pool in ("train_seeds", "hidden_context_seeds", "order_permutation_seeds"):
        sub = [row for row in records if row["seed_pool"] == pool]
        if sub:
            by_pool[pool] = {
                "n_runs": len(sub),
                "unique_seeds": len({x["seed"] for x in sub}),
                "mean_eval_accuracy": round(float(np.mean([x["eval_accuracy"] for x in sub])), 6),
                "max_perm_equiv_diff": float(max(x["perm_equiv_max_diff"] for x in sub)),
                "total_valid_reads": int(sum(x["valid_reads"] for x in sub)),
                "total_missing_excluded": int(sum(x["missing_excluded_reads"] for x in sub)),
            }

    return {
        "n_runs": len(records),
        "by_true_rank_oracle_only": by_rank,
        "by_k_max": by_kmax,
        "by_regime_family": by_family,
        "by_seed_pool": by_pool,
        "max_perm_equiv_diff_overall": float(max(x["perm_equiv_max_diff"] for x in records)),
        "total_valid_reads": int(sum(x["valid_reads"] for x in records)),
        "total_missing_excluded_reads": int(sum(x["missing_excluded_reads"] for x in records)),
        "min_arrival_lag_overall": int(min(x["min_arrival_lag"] for x in records)),
        "total_train_ms": round(float(sum(x["train_ms"] for x in records)), 3),
        "total_eval_ms": round(float(sum(x["eval_ms"] for x in records)), 3),
        "total_wall_ms": round(float(sum(x["wall_ms"] for x in records)), 3),
    }


def run_r3_suite(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    rounds: int = 80,
    batch_size: int = 32,
    delay: int = 2,
    missing_rate: float = 0.08,
    n_eval: int = 512,
    lr: float = 0.02,
) -> dict[str, Any]:
    """Execute the full L1-locked R3 discovery training matrix and 5 contamination audits."""
    t_suite0 = time.perf_counter()
    started_at = dt.datetime.now(dt.timezone.utc).isoformat()
    lock_info = load_r3_lock()
    env_meta = collect_environment_metadata()

    config = {
        "node": "R3",
        "rounds": int(rounds),
        "batch_size": int(batch_size),
        "delay": int(delay),
        "missing_rate": float(missing_rate),
        "n_entities": 6,
        "ambient_dim": 4,
        "n_eval": int(n_eval),
        "lr": float(lr),
        "k_max_values": list(ALLOWED_K_MAX),
        "true_ranks_oracle_only": list(ALLOWED_TRUE_RANKS),
        "regime_families": list(REGIME_FAMILIES),
        "stream_offset": lock_info["role_stream_offset"],
        "eval_offset": lock_info["role_eval_offset"],
        "init_offset": lock_info["role_init_offset"],
    }
    config_sha256 = hashlib.sha256(canonical_json_bytes(config)).hexdigest()

    # Warmup using locked warmup_seed (excluded from evidence JSONL).
    _ = run_single_training_trial(
        seed=lock_info["warmup_seed"],
        seed_pool="warmup_seed",
        true_rank=2,
        regime_family="weak_complementary",
        k_max=4,
        expose_context=True,
        permute_entities=False,
        rounds=4,
        batch_size=16,
        delay=delay,
        missing_rate=missing_rate,
        n_eval=32,
        lr=lr,
        stream_offset=lock_info["role_stream_offset"],
        eval_offset=lock_info["role_eval_offset"],
        init_offset=lock_info["role_init_offset"],
    )

    # Balanced grid covering ALL 72 L1 R3 seeds (24 train + 24 hidden_ctx + 24 order_perm).
    cells = [(fam, r) for fam in REGIME_FAMILIES for r in ALLOWED_TRUE_RANKS]  # 8 cells
    records: list[dict[str, Any]] = []

    # Block A: observed context, all 24 train_seeds x all 4 K_max values = 96 runs.
    for idx, seed in enumerate(lock_info["train_seeds"]):
        fam, r_star = cells[idx % len(cells)]
        for k_max in ALLOWED_K_MAX:
            res = run_single_training_trial(
                seed=seed,
                seed_pool="train_seeds",
                true_rank=r_star,
                regime_family=fam,
                k_max=k_max,
                expose_context=True,
                permute_entities=False,
                rounds=rounds,
                batch_size=batch_size,
                delay=delay,
                missing_rate=missing_rate,
                n_eval=n_eval,
                lr=lr,
                stream_offset=lock_info["role_stream_offset"],
                eval_offset=lock_info["role_eval_offset"],
                init_offset=lock_info["role_init_offset"],
            )
            records.append(res["record"])

    # Block B: hidden context (public_ctx=None), all 24 hidden_context_seeds x K_max in (4, 8) = 48 runs.
    for idx, seed in enumerate(lock_info["hidden_context_seeds"]):
        fam, r_star = cells[idx % len(cells)]
        for k_max in (4, 8):
            res = run_single_training_trial(
                seed=seed,
                seed_pool="hidden_context_seeds",
                true_rank=r_star,
                regime_family=fam,
                k_max=k_max,
                expose_context=False,
                permute_entities=False,
                rounds=rounds,
                batch_size=batch_size,
                delay=delay,
                missing_rate=missing_rate,
                n_eval=n_eval,
                lr=lr,
                stream_offset=lock_info["role_stream_offset"],
                eval_offset=lock_info["role_eval_offset"],
                init_offset=lock_info["role_init_offset"],
            )
            records.append(res["record"])

    # Block C: entity-order permutation regime, all 24 order_permutation_seeds x K_max in (2, 6) = 48 runs.
    for idx, seed in enumerate(lock_info["order_permutation_seeds"]):
        fam, r_star = cells[idx % len(cells)]
        for k_max in (2, 6):
            res = run_single_training_trial(
                seed=seed,
                seed_pool="order_permutation_seeds",
                true_rank=r_star,
                regime_family=fam,
                k_max=k_max,
                expose_context=True,
                permute_entities=True,
                rounds=rounds,
                batch_size=batch_size,
                delay=delay,
                missing_rate=missing_rate,
                n_eval=n_eval,
                lr=lr,
                stream_offset=lock_info["role_stream_offset"],
                eval_offset=lock_info["role_eval_offset"],
                init_offset=lock_info["role_init_offset"],
            )
            records.append(res["record"])

    # Run the 5 automated contamination audits.
    contamination = run_contamination_suite(lock_info)

    # Verify zero R4/R5 seed leakage across emitted records.
    r4_lo, r4_hi = lock_info["r4_reserved_range"]
    r5_lo, r5_hi = lock_info["r5_reserved_range"]
    r3_lo, r3_hi = lock_info["reserved_range"]
    used_seeds = sorted({row["seed"] for row in records})
    seed_audit = {
        "n_unique_base_seeds": len(used_seeds),
        "all_in_r3_reserved_range": all(r3_lo <= s <= r3_hi for s in used_seeds),
        "overlap_with_r4": [s for s in used_seeds if r4_lo <= s <= r4_hi],
        "overlap_with_r5": [s for s in used_seeds if r5_lo <= s <= r5_hi],
        "warmup_seed_excluded_from_jsonl": lock_info["warmup_seed"] not in used_seeds,
    }

    # Check output directory and write compact JSONL + summary JSON.
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "roles_train.jsonl"
    summary_path = out_dir / "audit_summary.json"

    self_path = Path(__file__).resolve()
    test_path = REPO_ROOT / "studies/rc2/tests/test_r3_discovery.py"
    code_sha256: dict[str, str] = {
        "studies/rc2/roles_discovery.py": sha256_file(self_path),
    }
    if test_path.is_file():
        code_sha256["studies/rc2/tests/test_r3_discovery.py"] = sha256_file(test_path)
    input_sha256 = {
        LOCK_RELPATH: lock_info["lock_sha256"],
        PLAN_RELPATH: sha256_file(REPO_ROOT / PLAN_RELPATH),
    }

    gpu_snap = env_meta["gpu_snapshot"]
    gpu_compact = {
        "idle_gate": gpu_snap["gpu_idle_gate"],
        "gpus": gpu_snap["gpus"],
        "compute_apps": gpu_snap["compute_apps"],
    }
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for row in records:
            enriched = {
                **row,
                "config_sha256": config_sha256,
                "lock_sha256": lock_info["lock_sha256"],
                "plan_sha256": input_sha256[PLAN_RELPATH],
                "code_sha256": code_sha256["studies/rc2/roles_discovery.py"],
                "python": env_meta["python"],
                "torch": env_meta["torch"],
                "numpy": env_meta["numpy"],
                "scipy": env_meta["scipy"],
                "cuda_runtime": env_meta["cuda_runtime"],
                "torch_cuda_available": env_meta["torch_cuda_available"],
                "quartz_bin_sha256": env_meta["quartz_bin"]["sha256"],
                "gpu_occupancy": gpu_compact,
            }
            fh.write(json.dumps(enriched, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")

    finished_at = dt.datetime.now(dt.timezone.utc).isoformat()
    elapsed_ms = round(1000.0 * (time.perf_counter() - t_suite0), 3)
    rss_peak_mib = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 3)

    summary = {
        "schema": 1,
        "node": "R3",
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
        "elapsed_wall_ms": elapsed_ms,
        "rss_peak_mib": rss_peak_mib,
        "cpu_only": True,
        "default_promotion_allowed": False,
        "publication": "held_before_tag",
        "config": config,
        "config_sha256": config_sha256,
        "input_sha256": input_sha256,
        "code_sha256": code_sha256,
        "evidence_sha256": {"roles_train.jsonl": sha256_file(jsonl_path)},
        "evidence_bytes": {"roles_train.jsonl": int(jsonl_path.stat().st_size)},
        "environment": env_meta,
        "seed_audit": seed_audit,
        "operators": [
            "SharedCostEstimator",
            "ConditionalResponse",
            "ConstraintRelaxation",
            "HeldOutPredictor",
        ],
        "architecture": {
            "model_class": "AutonomousFieldNet",
            "graph_kind": "candidate_free_G_latent",
            "uses_static_comp_graph": False,
            "legacy_operator_names_used": False,
            "k_max_values": list(ALLOWED_K_MAX),
            "oracle_inputs_given_to_model": [],
        },
        "aggregates": _aggregate_records(records),
        "contamination_tests": contamination,
        "all_acceptance_gates_passed": bool(
            contamination["all_passed"]
            and seed_audit["all_in_r3_reserved_range"]
            and not seed_audit["overlap_with_r4"]
            and not seed_audit["overlap_with_r5"]
            and seed_audit["warmup_seed_excluded_from_jsonl"]
            and env_meta["runtime_defaults"]["policies_default"] == "direct"
            and env_meta["runtime_defaults"]["default_style"] == "mlp"
        ),
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--rounds", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--delay", type=int, default=2)
    parser.add_argument("--missing-rate", type=float, default=0.08)
    parser.add_argument("--n-eval", type=int, default=512)
    parser.add_argument("--lr", type=float, default=0.02)
    args = parser.parse_args(argv)

    summary = run_r3_suite(
        out_dir=args.out_dir,
        rounds=args.rounds,
        batch_size=args.batch_size,
        delay=args.delay,
        missing_rate=args.missing_rate,
        n_eval=args.n_eval,
        lr=args.lr,
    )
    print(
        json.dumps(
            {
                "node": summary["node"],
                "n_runs": summary["aggregates"]["n_runs"],
                "elapsed_wall_ms": summary["elapsed_wall_ms"],
                "rss_peak_mib": summary["rss_peak_mib"],
                "jsonl_bytes": summary["evidence_bytes"]["roles_train.jsonl"],
                "contamination_all_passed": summary["contamination_tests"]["all_passed"],
                "all_acceptance_gates_passed": summary["all_acceptance_gates_passed"],
            },
            sort_keys=True,
        )
    )
    return 0 if summary["all_acceptance_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
