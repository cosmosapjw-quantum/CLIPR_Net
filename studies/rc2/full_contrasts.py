"""RC2 R5 full architecture vs simple-baseline contrasts and lineage ablations.

Runs ALL N=24 L1-locked R5 cluster seeds (44050001..44050024) on single-thread
CPU across BOTH locked equal-total-compute budgets (350.0 ms and 700.0 ms), with
balanced Latin-square arm ordering driven by the locked budget order seeds.

Five multi-regime delayed one-bit feedback tasks (unselected arm's outcome is
never revealed to the learner):
  - overlap_0.7_quadratic     : two-context latent covariance (rho=0.7, noise 0.06)
  - same_S_fourth_moment      : exact (-1,-1,1,1) vs (-sqrt(2),0,0,sqrt(2)) witness
                                sharing mean=0 and covariance S=(4/3)I
  - role_swap_complementary   : balanced content*role binding swapped by context
  - sign_reversal_reentry     : 3-block (+s, -s, +s) reversal and re-entry stream
  - null                      : fair per-scene random sign (conditional mean 0.50)

Ten mandatory Section 6 baselines:
  threshold_fixed_stat, direct_mlp, direct_quadratic, direct_fourth_moment,
  fixed_role_proj, learned_role_proj, relational_no_iter,
  clipr_selective_reentry, random_bundle_search, exact_full_enum_small.

Seven mandatory lineage component removal & decision-intervention ablations:
  ablate_capsnet_routing, ablate_cf_binding, ablate_alin_graph, ablate_gnn_msg,
  ablate_randwire_gcomp, ablate_attention_skip, ablate_iterative_reconstruct.

Three explicit equal-edge / dense-masking structural controls:
  alin_fixed_ring, alin_random_graph, attn_dense_mask_only.

Every run is metered via ``studies.rc2.budget_meter.TotalComputeLedger`` across
all 14 Section 5 cost phases with ``ResidualBudgetRunner`` permitting only
productive parameter-updating replay steps. Violating runs are retained verbatim
and flagged ``time_unmatched_invalid_for_superiority``. Whenever reconstruction
activation count is zero, activated reconstruction effect is recorded strictly
as ``"unestimated_zero_exposure"``.

Research-only module. Keeps runtime defaults unchanged:
``policies.DEFAULT == "direct"``, ``DEFAULT_STYLE == "mlp"``, Quartz CPU
``observe_only``, active=OFF, cpu_plus_gpu=OFF.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from clipr_net import policies
from clipr_net.alin import build_comp_graph, build_fixed_latent_edges
from clipr_net.model import squash
from studies.arch.autonomous_roles import Direct, Roles, _axes, _read, _scene
from studies.arch.role_budget import Quadratic
from studies.rc2.budget_meter import (
    INVALID_SUPERIORITY_STATUS,
    REPO_ROOT,
    SECTION5_PHASES,
    ResidualBudgetRunner,
    ResidualStepResult,
    TotalComputeLedger,
    collect_versions_and_defaults,
    evaluate_timing_ratio_gate,
    sha256_file,
    sha256_json,
)

SCHEMA_VERSION = "clipr_rc2_r5_v1"
NODE_ID = "R5"
LOCK_RELPATH = "production/rc2/validation/L1/lock.json"
PLAN_RELPATH = "production/rc2/plan.json"
DEFAULT_OUT_DIR = REPO_ROOT / "production/rc2/validation/R5"
DEFAULT_JSONL_PATH = DEFAULT_OUT_DIR / "contrasts.jsonl"
DEFAULT_SUMMARY_PATH = DEFAULT_OUT_DIR / "summary.json"
UNESTIMATED_ZERO_EXPOSURE = "unestimated_zero_exposure"

ALPHA = 0.05
DELTA_MIN_ACC = 0.01
BOOTSTRAP_RESAMPLES = 4000
STAGE_FRACTION = 0.94
REGIME_SAFETY_MARGIN_NS = 10_000_000

REGIMES: tuple[str, ...] = (
    "overlap_0.7_quadratic",
    "same_S_fourth_moment",
    "role_swap_complementary",
    "sign_reversal_reentry",
    "null",
)

BASELINES_10: tuple[str, ...] = (
    "threshold_fixed_stat",
    "direct_mlp",
    "direct_quadratic",
    "direct_fourth_moment",
    "fixed_role_proj",
    "learned_role_proj",
    "relational_no_iter",
    "clipr_selective_reentry",
    "random_bundle_search",
    "exact_full_enum_small",
)

SIMPLE_BASELINES: tuple[str, ...] = (
    "threshold_fixed_stat",
    "direct_mlp",
    "direct_quadratic",
    "direct_fourth_moment",
    "fixed_role_proj",
    "learned_role_proj",
    "relational_no_iter",
)

ABLATIONS_7: tuple[str, ...] = (
    "ablate_capsnet_routing",
    "ablate_cf_binding",
    "ablate_alin_graph",
    "ablate_gnn_msg",
    "ablate_randwire_gcomp",
    "ablate_attention_skip",
    "ablate_iterative_reconstruct",
)

EXTRA_CONTROLS_3: tuple[str, ...] = (
    "alin_fixed_ring",
    "alin_random_graph",
    "attn_dense_mask_only",
)

ALL_ARMS: tuple[str, ...] = BASELINES_10 + ABLATIONS_7 + EXTRA_CONTROLS_3

LINEAGE_ARMS: frozenset[str] = frozenset(
    ("relational_no_iter", "clipr_selective_reentry") + ABLATIONS_7 + EXTRA_CONTROLS_3
)

_CODE_FILES: tuple[str, ...] = (
    "studies/rc2/full_contrasts.py",
    "studies/rc2/budget_meter.py",
    "studies/arch/autonomous_roles.py",
    "studies/arch/role_budget.py",
    "src/clipr_net/alin.py",
    "src/clipr_net/capsule.py",
    "src/clipr_net/model.py",
)

_PAIR_INDICES_8: tuple[tuple[int, int], ...] = tuple(
    (i, j) for i in range(8) for j in range(i + 1, 8)
)  # 28 exact order-2 pairs over 4 slots * 2 channels.


def _derive_uint31(tag: str, *parts: Any) -> int:
    """Deterministic 31-bit seed strictly outside reserved L1 integer range."""
    raw = ":".join([SCHEMA_VERSION, tag, *(str(p) for p in parts)]).encode("utf-8")
    val = int.from_bytes(hashlib.sha256(raw).digest()[:4], "big") & 0x7FFFFFFF
    if 44_000_000 <= val <= 44_999_999:
        val ^= 0x40000000
    return max(1, val)


def _sanitize_project_name(raw_cmd: str) -> str:
    """Keep only safe project basenames without filesystem paths."""
    if not raw_cmd:
        return "unknown"
    parts = Path(raw_cmd.strip()).parts
    for known in ("quartz_v13_20261220", "MOSAIC-ODE"):
        if known in parts:
            return known
    return Path(raw_cmd.strip()).name or "unknown"


def probe_gpu_idle_gate(wait_s: float = 5.0) -> dict[str, Any]:
    """Run two nvidia-smi checks ``wait_s`` apart with path-sanitized labels."""
    checks: list[dict[str, Any]] = []
    for idx in range(2):
        if idx > 0 and wait_s > 0.0:
            time.sleep(wait_s)
        entry: dict[str, Any] = {
            "check_index": idx + 1,
            "nvidia_smi_ok": False,
            "gpu_name": None,
            "utilization_gpu_pct": None,
            "memory_used_mib": None,
            "memory_total_mib": None,
            "compute_apps": [],
            "idle": False,
        }
        try:
            gproc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            aproc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,process_name,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if gproc.returncode == 0 and gproc.stdout.strip():
                line = gproc.stdout.strip().splitlines()[0]
                cols = [c.strip() for c in line.split(",")]
                if len(cols) >= 4:
                    util = int(float(cols[1]))
                    mem_u = int(float(cols[2]))
                    mem_t = int(float(cols[3]))
                    apps: list[dict[str, Any]] = []
                    if aproc.returncode == 0 and aproc.stdout.strip():
                        for aline in aproc.stdout.strip().splitlines():
                            acols = [c.strip() for c in aline.split(",")]
                            if len(acols) >= 3 and acols[0].isdigit():
                                apps.append(
                                    {
                                        "pid": int(acols[0]),
                                        "project": _sanitize_project_name(acols[1]),
                                        "used_memory_mib": int(float(acols[2])),
                                    }
                                )
                    entry.update(
                        {
                            "nvidia_smi_ok": True,
                            "gpu_name": cols[0],
                            "utilization_gpu_pct": util,
                            "memory_used_mib": mem_u,
                            "memory_total_mib": mem_t,
                            "compute_apps": apps,
                            "idle": (len(apps) == 0 and util <= 5 and mem_u < 500),
                        }
                    )
        except Exception as exc:
            entry["error_type"] = type(exc).__name__
        checks.append(entry)
    return {
        "gate_idle": all(c.get("idle", False) for c in checks),
        "wait_s": float(wait_s),
        "checks": checks,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "pin_policy": "CUDA_VISIBLE_DEVICES='' taskset -c 2 (away from external cores 10, 11)"
        if not all(c.get("idle", False) for c in checks)
        else "idle_gpu_permitted",
    }


def load_r5_lock(lock_path: Path | None = None) -> dict[str, Any]:
    """Load and validate the L1-locked R5 protocol and seed pool."""
    path = lock_path if lock_path is not None else (REPO_ROOT / LOCK_RELPATH)
    data = json.loads(path.read_text(encoding="utf-8"))
    pool = data["seed_pools"]["R5"]
    seeds = [int(s) for s in pool["cluster_seeds"]]
    lo, hi = (int(pool["reserved_range"][0]), int(pool["reserved_range"][1]))
    if len(seeds) != 24 or len(set(seeds)) != 24:
        raise ValueError(f"expected 24 unique R5 cluster seeds, got {len(seeds)}")
    if not all(lo <= s <= hi for s in seeds):
        raise ValueError("R5 cluster seeds fall outside reserved range")
    budgets = data["protocol"]["budgets_ms"]
    gates = data["protocol"]["timing_validity_gates"]
    mult = data["protocol"]["multiplicity"]
    return {
        "lock_sha256": sha256_file(path),
        "seeds": seeds,
        "reserved_range": [lo, hi],
        "short_budget_ms": float(budgets["short_budget_ms"]),
        "long_budget_ms": float(budgets["long_budget_ms"]),
        "short_budget_order_seed": int(pool["short_budget_order_seed"]),
        "long_budget_order_seed": int(pool["long_budget_order_seed"]),
        "bootstrap_seed": int(pool["bootstrap_seed"]),
        "bootstrap_resamples": int(mult["bootstrap_resamples"]),
        "holm_alpha": float(mult["holm_bonferroni_alpha"]),
        "delta_min": float(data["protocol"]["delta_min"]["R5"]["value"]),
        "median_max": float(gates["median_ratio_max"]),
        "p90_max": float(gates["p90_ratio_max"]),
        "hard_misses_max": int(gates["hard_misses"]),
        "stage_misses_max": int(gates["stage_misses"]),
    }


def balanced_latin_order(arms: tuple[str, ...], n_seeds: int, order_seed: int) -> list[list[str]]:
    """Build a balanced cyclic Latin-square arm order across ``n_seeds``."""
    m = len(arms)
    rng = random.Random(int(order_seed))
    col_perm = list(arms)
    rng.shuffle(col_perm)
    row_shifts = [i % m for i in range(n_seeds)]
    rng.shuffle(row_shifts)
    orders: list[list[str]] = []
    for shift in row_shifts:
        orders.append([col_perm[(j + shift) % m] for j in range(m)])
    return orders


# ---------------------------------------------------------------------------
# Multi-regime delayed one-bit feedback generators (private oracle isolated).
# ---------------------------------------------------------------------------

def _witness_pairs(n: int, rng: torch.Generator, noise_std: float = 0.02) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact docs/rc2_ko.md fourth-moment witness: shared mean=0 & S=(4/3)I.

    Witness A: x0=(-1,-1,1,1), x1=(-1,1,-1,1)  -> sum(x0^4)=4, sum(x1^4)=4
    Witness B: x0=(-sqrt(2),0,0,sqrt(2)), x1=(0,-sqrt(2),sqrt(2),0) -> sum=8
    Context c=0 uses rotation 0; c=1 rotates by pi/4 so context swaps m4 gap.
    """
    s2 = math.sqrt(2.0)
    wa = torch.tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]], dtype=torch.float32)
    wb = torch.tensor([[-s2, 0.0], [0.0, -s2], [0.0, s2], [s2, 0.0]], dtype=torch.float32)
    is_b = torch.randint(2, (n,), generator=rng)  # 0=A, 1=B
    c = torch.randint(2, (n,), generator=rng)
    base = torch.where(is_b[:, None, None].bool(), wb.unsqueeze(0), wa.unsqueeze(0)).clone()
    # Random permutation over the 4 slots (purely order-agnostic).
    perm_keys = torch.rand(n, 4, generator=rng)
    perm_idx = perm_keys.argsort(dim=1)
    base = torch.gather(base, 1, perm_idx.unsqueeze(-1).expand(-1, -1, 2))
    # Random independent channel sign flips preserve S=(4/3)I and m4 sums.
    flips = 2 * torch.randint(2, (n, 1, 2), generator=rng).float() - 1.0
    base = base * flips
    # Context rotation: theta_0 = 0, theta_1 = pi/4.
    inv_s2 = 1.0 / s2
    rot1 = torch.tensor([[inv_s2, -inv_s2], [inv_s2, inv_s2]], dtype=torch.float32)
    x_rot = base @ rot1.T
    x = torch.where(c[:, None, None].bool(), x_rot, base)
    if noise_std > 0.0:
        x = x + noise_std * torch.randn(x.shape, generator=rng)
    # Signed latent signal: +1 for B, -1 for A (m4_A=4 vs m4_B=8 -> (m4-6)/2 = +-1).
    latent = (2 * is_b - 1).float()
    return c, latent, x


def _role_swap_scenes(n: int, rng: torch.Generator, noise_std: float = 0.03) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Balanced content*role complementary binding; unary marginals are identically 0."""
    c = torch.randint(2, (n,), generator=rng)
    u = 2 * torch.randint(2, (n, 4), generator=rng).float() - 1.0
    r = 2 * torch.randint(2, (n, 4), generator=rng).float() - 1.0
    # Center mean across slots lightly only when computing readout; preserve raw zero-mean.
    prod = (u * r).mean(dim=1)
    # Rotate by fixed non-axis angle so single raw coordinates never carry marginal signal.
    ang = 0.35
    ca, sa = math.cos(ang), math.sin(ang)
    mix = torch.tensor([[ca, -sa], [sa, ca]], dtype=torch.float32)
    raw = torch.stack([u, r], dim=-1) @ mix.T
    # Context swaps role alignment sign (0 -> +prod, 1 -> -prod).
    ctx_sign = 1.0 - 2.0 * c.float()
    x = raw + noise_std * torch.randn(raw.shape, generator=rng)
    latent = ctx_sign * prod
    return c, latent, x


def _generate_batch(
    regime: str,
    n: int,
    rng: torch.Generator,
    axes: torch.Tensor,
    sign: int,
    *,
    block_idx: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return public ``(x, c)`` and private ``(latent_score_with_sign)``."""
    if regime == "overlap_0.7_quadratic":
        c, z, _, x = _scene(rng, n, axes)
        u = z - z.mean(1, keepdim=True)
        score = (u[:, :, 0] * u[:, :, 1]).sum(1) / (z.size(1) - 1)
        return x, c, sign * score
    if regime == "null":
        c, z, _, x = _scene(rng, n, axes)
        u = z - z.mean(1, keepdim=True)
        score = (u[:, :, 0] * u[:, :, 1]).sum(1) / (z.size(1) - 1)
        rand_s = (2 * torch.randint(2, score.shape, generator=rng) - 1).float()
        return x, c, rand_s * score
    if regime == "sign_reversal_reentry":
        c, z, _, x = _scene(rng, n, axes)
        u = z - z.mean(1, keepdim=True)
        score = (u[:, :, 0] * u[:, :, 1]).sum(1) / (z.size(1) - 1)
        block_sign = sign if (block_idx % 2 == 0) else -sign
        return x, c, block_sign * score
    if regime == "same_S_fourth_moment":
        c, latent, x = _witness_pairs(n, rng, noise_std=0.02)
        return x, c, sign * latent
    if regime == "role_swap_complementary":
        c, latent, x = _role_swap_scenes(n, rng, noise_std=0.03)
        return x, c, sign * latent
    raise ValueError(f"unknown regime: {regime!r}")


def _oracle_bit(rng: torch.Generator, signed_score: torch.Tensor, act: torch.Tensor, scale: float = 4.0) -> torch.Tensor:
    """Draw ONLY the selected action's noisy delayed binary outcome."""
    p = torch.sigmoid(scale * signed_score * act.float())
    return (torch.rand(p.shape, generator=rng) < p).float()


def make_regime_stream(
    regime: str,
    seed: int,
    n_rounds: int,
    batch_size: int,
    delay: int = 2,
) -> tuple[list[tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]], dict[str, Any]]:
    """Pre-generate mature delayed-feedback batches for a fixed (regime, seed).

    All arms evaluated on the same seed receive the exact same public scenes
    and uniform exploratory actions; only the selected action's bit is present.
    """
    overlap = 0.7
    axes, sign = _axes(_derive_uint31("axes", regime, seed), overlap)
    rng = torch.Generator().manual_seed(_derive_uint31("stream", regime, seed))
    q: deque[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = deque()
    out: list[tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for t in range(n_rounds + delay):
        if q and q[0][0] + delay == t:
            issue, x, c, act, bit = q.popleft()
            out.append((t, issue, x, c, act, bit))
        if t < n_rounds:
            blk = min(2, (3 * t) // max(1, n_rounds))
            x, c, s_score = _generate_batch(regime, batch_size, rng, axes, sign, block_idx=blk)
            act = torch.randint(2, (batch_size,), generator=rng)
            bit = _oracle_bit(rng, s_score, act)
            q.append((t, x, c, act, bit))
    return out, {"axes": axes, "sign": sign, "overlap": overlap}


def make_regime_eval(
    regime: str,
    seed: int,
    n_eval: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Held-out evaluation batch sharing latent draw across all arms on (regime, seed)."""
    axes, sign = _axes(_derive_uint31("axes", regime, seed), 0.7)
    rng = torch.Generator().manual_seed(_derive_uint31("eval", regime, seed))
    if regime == "sign_reversal_reentry":
        # Evaluate evenly across all 3 blocks: (+s, -s, +s) with block 1 reversed.
        parts_x, parts_c, parts_s = [], [], []
        sizes = [n_eval // 3, n_eval // 3, n_eval - 2 * (n_eval // 3)]
        for blk, sz in enumerate(sizes):
            x, c, sc = _generate_batch(regime, sz, rng, axes, sign, block_idx=blk)
            parts_x.append(x)
            parts_c.append(c)
            parts_s.append(sc)
        x_all = torch.cat(parts_x, dim=0)
        c_all = torch.cat(parts_c, dim=0)
        s_all = torch.cat(parts_s, dim=0)
    else:
        x_all, c_all, s_all = _generate_batch(regime, n_eval, rng, axes, sign, block_idx=0)
    u_draw = torch.rand(n_eval, generator=rng)
    return x_all, c_all, s_all, u_draw


# ---------------------------------------------------------------------------
# Section 6 baseline models + lineage architecture and ablations.
# ---------------------------------------------------------------------------

def _cov_features(x: torch.Tensor) -> torch.Tensor:
    y = x - x.mean(dim=1, keepdim=True)
    h = y.transpose(1, 2) @ y / (x.size(1) - 1)
    return torch.stack([h[:, 0, 0], h[:, 0, 1], h[:, 1, 1]], dim=1)


def _fourth_moment_features(x: torch.Tensor) -> torch.Tensor:
    y = x - x.mean(dim=1, keepdim=True)
    h = y.transpose(1, 2) @ y / (x.size(1) - 1)
    m4_0 = y[:, :, 0].pow(4).sum(dim=1)
    m4_1 = y[:, :, 1].pow(4).sum(dim=1)
    m22 = (y[:, :, 0].square() * y[:, :, 1].square()).sum(dim=1)
    return torch.stack([h[:, 0, 0], h[:, 0, 1], h[:, 1, 1], m4_0, m4_1, m22], dim=1)


class ThresholdFixedStat(nn.Module):
    """Fixed scalar summary with learnable context-indexed threshold and slope."""

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(2))
        self.thresh = nn.Parameter(torch.zeros(2))

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        y = x - x.mean(dim=1, keepdim=True)
        h01 = (y[:, :, 0] * y[:, :, 1]).sum(dim=1) / (x.size(1) - 1)
        m4_avg = 0.5 * (y[:, :, 0].pow(4).sum(dim=1) + y[:, :, 1].pow(4).sum(dim=1))
        stat = h01 + 0.5 * (m4_avg - 6.0)
        z = self.scale[c] * (stat - self.thresh[c])
        return torch.stack([-z, z], dim=1)


class DirectFourthMoment(nn.Module):
    """Gauge-free symmetric covariance S plus centered 4th-moment linear readout."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(2, 6, 2))
        self.bias = nn.Parameter(torch.zeros(2))

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        f = _fourth_moment_features(x)
        return (f[:, :, None] * self.weight[c]).sum(dim=1) + self.bias


class FixedRoleProj(nn.Module):
    """Non-learned fixed 4-channel role projections (0, 45, 90, 135 deg) -> cov readout."""

    def __init__(self) -> None:
        super().__init__()
        angles = torch.tensor([0.0, math.pi / 4.0, math.pi / 2.0, 3.0 * math.pi / 4.0])
        basis = torch.stack([angles.cos(), angles.sin()], dim=1)
        self.register_buffer("axes", basis)
        self.register_buffer("ij", torch.triu_indices(4, 4))
        self.weight = nn.Parameter(torch.zeros(2, 10, 2))
        self.bias = nn.Parameter(torch.zeros(2))

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        y = x - x.mean(dim=1, keepdim=True)
        z = y @ self.axes.T
        cov = z.transpose(1, 2) @ z / (x.size(1) - 1)
        f = cov[:, self.ij[0], self.ij[1]]
        return (f[:, :, None] * self.weight[c]).sum(dim=1) + self.bias


def _walsh_sign_bits(x: torch.Tensor) -> np.ndarray:
    """Generic sign discretization of centered 4x2 scenes -> (N, 8) in {-1, +1}."""
    y = (x - x.mean(dim=1, keepdim=True)).reshape(x.size(0), 8).detach().cpu().numpy()
    return np.where(y >= 0.0, 1.0, -1.0).astype(np.float32)


class RandomBundleSearchModel(nn.Module):
    """Order-2 random Walsh bundle search (g=4, m=1) with delayed confirmation."""

    def __init__(self, seed: int, g_bundles: int = 4) -> None:
        super().__init__()
        self.g_bundles = g_bundles
        rng = np.random.default_rng(seed)
        chosen = rng.choice(len(_PAIR_INDICES_8), size=(2, g_bundles), replace=False)
        pairs_i = np.array([[_PAIR_INDICES_8[k][0] for k in row] for row in chosen], dtype=np.int64)
        pairs_j = np.array([[_PAIR_INDICES_8[k][1] for k in row] for row in chosen], dtype=np.int64)
        self.register_buffer("pairs_i", torch.from_numpy(pairs_i))
        self.register_buffer("pairs_j", torch.from_numpy(pairs_j))
        self.weight = nn.Parameter(torch.zeros(2, g_bundles, 2))
        self.bias = nn.Parameter(torch.zeros(2))
        self.prefix_scores: torch.Tensor = torch.zeros(2, g_bundles)
        self.reentry_count = 0

    def _features(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        y = x - x.mean(dim=1, keepdim=True)
        flat = y.reshape(x.size(0), 8)
        pi = self.pairs_i[c]
        pj = self.pairs_j[c]
        si = torch.tanh(2.5 * torch.gather(flat, 1, pi))
        sj = torch.tanh(2.5 * torch.gather(flat, 1, pj))
        return si * sj

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        f = self._features(x, c)
        w = self.weight[c]
        return (f[:, :, None] * w).sum(dim=1) + self.bias


class ExactFullEnumSmallModel(nn.Module):
    """Exhaustive enumeration over all C(8,2)=28 slot-channel pairs per context."""

    def __init__(self) -> None:
        super().__init__()
        pi = torch.tensor([p[0] for p in _PAIR_INDICES_8], dtype=torch.long)
        pj = torch.tensor([p[1] for p in _PAIR_INDICES_8], dtype=torch.long)
        self.register_buffer("pairs_i", pi)
        self.register_buffer("pairs_j", pj)
        self.weight = nn.Parameter(torch.zeros(2, len(_PAIR_INDICES_8), 2))
        self.bias = nn.Parameter(torch.zeros(2))
        self.masks_checked = len(_PAIR_INDICES_8) * 2

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        y = x - x.mean(dim=1, keepdim=True)
        flat = y.reshape(x.size(0), 8)
        si = torch.tanh(2.5 * flat[:, self.pairs_i])
        sj = torch.tanh(2.5 * flat[:, self.pairs_j])
        return si * sj

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        f = self._features(x)
        w = self.weight[c]
        return (f[:, :, None] * w).sum(dim=1) + self.bias


@dataclass(frozen=True)
class LineageConfig:
    """Configuration toggling each CLIPR lineage component cleanly."""

    width: int = 6
    n_caps: int = 2
    comp_wiring: str = "randwire_ws"
    comp_nodes: int = 6
    comp_seed: int = 42
    capsnet_routing: bool = True
    routing_iters: int = 2
    cf_binding: bool = True
    latent_mode: str = "dynamic_topk"  # dynamic_topk | fixed_ring | fixed_random | none
    top_k: int = 1
    gnn_msg_enabled: bool = True
    attn_skip_mode: str = "actual_skip"  # actual_skip | dense_mask_only | uniform_all
    residual_feedback: bool = True
    reentry_enabled: bool = True
    latent_seed: int = 73


LINEAGE_CONFIGS: dict[str, LineageConfig] = {
    "relational_no_iter": LineageConfig(
        routing_iters=1, capsnet_routing=True, cf_binding=True,
        latent_mode="dynamic_topk", gnn_msg_enabled=True,
        attn_skip_mode="actual_skip", residual_feedback=False, reentry_enabled=False,
    ),
    "clipr_selective_reentry": LineageConfig(
        routing_iters=2, capsnet_routing=True, cf_binding=True,
        latent_mode="dynamic_topk", gnn_msg_enabled=True,
        attn_skip_mode="actual_skip", residual_feedback=True, reentry_enabled=True,
    ),
    "ablate_capsnet_routing": LineageConfig(
        routing_iters=1, capsnet_routing=False, cf_binding=True,
        latent_mode="dynamic_topk", gnn_msg_enabled=True,
        attn_skip_mode="actual_skip", residual_feedback=True, reentry_enabled=True,
    ),
    "ablate_cf_binding": LineageConfig(
        routing_iters=2, capsnet_routing=True, cf_binding=False,
        latent_mode="dynamic_topk", gnn_msg_enabled=True,
        attn_skip_mode="actual_skip", residual_feedback=True, reentry_enabled=True,
    ),
    "ablate_alin_graph": LineageConfig(
        routing_iters=2, capsnet_routing=True, cf_binding=True,
        latent_mode="none", gnn_msg_enabled=True,
        attn_skip_mode="actual_skip", residual_feedback=True, reentry_enabled=True,
    ),
    "ablate_gnn_msg": LineageConfig(
        routing_iters=2, capsnet_routing=True, cf_binding=True,
        latent_mode="dynamic_topk", gnn_msg_enabled=False,
        attn_skip_mode="actual_skip", residual_feedback=True, reentry_enabled=True,
    ),
    "ablate_randwire_gcomp": LineageConfig(
        comp_wiring="fixed_chain", routing_iters=2, capsnet_routing=True, cf_binding=True,
        latent_mode="dynamic_topk", gnn_msg_enabled=True,
        attn_skip_mode="actual_skip", residual_feedback=True, reentry_enabled=True,
    ),
    "ablate_attention_skip": LineageConfig(
        routing_iters=2, capsnet_routing=True, cf_binding=True,
        latent_mode="dynamic_topk", gnn_msg_enabled=True,
        attn_skip_mode="uniform_all", residual_feedback=True, reentry_enabled=True,
    ),
    "ablate_iterative_reconstruct": LineageConfig(
        routing_iters=2, capsnet_routing=True, cf_binding=True,
        latent_mode="dynamic_topk", gnn_msg_enabled=True,
        attn_skip_mode="actual_skip", residual_feedback=False, reentry_enabled=True,
    ),
    "alin_fixed_ring": LineageConfig(
        routing_iters=2, capsnet_routing=True, cf_binding=True,
        latent_mode="fixed_ring", gnn_msg_enabled=True,
        attn_skip_mode="actual_skip", residual_feedback=True, reentry_enabled=True,
    ),
    "alin_random_graph": LineageConfig(
        routing_iters=2, capsnet_routing=True, cf_binding=True,
        latent_mode="fixed_random", gnn_msg_enabled=True,
        attn_skip_mode="actual_skip", residual_feedback=True, reentry_enabled=True,
    ),
    "attn_dense_mask_only": LineageConfig(
        routing_iters=2, capsnet_routing=True, cf_binding=True,
        latent_mode="dynamic_topk", gnn_msg_enabled=True,
        attn_skip_mode="dense_mask_only", residual_feedback=True, reentry_enabled=True,
    ),
}


class CLIPRLineageNet(nn.Module):
    """Unified research-only architecture combining real repository primitives.

    Integrates:
      1. Direct permutation-invariant local encoder base head (fallback path).
      2. Input-independent ``G_comp`` wiring DAG from ``clipr_net.alin.build_comp_graph``.
      3. Dynamic capsule routing with ``clipr_net.model.squash``.
      4. Conceptual Field content x role outer-product binding.
      5. ``G_latent(x)`` sparse gathered top-k edge execution (zero dense mask bypass
         in ``actual_skip`` mode; deliberate bypass in ``dense_mask_only`` control).
      6. Held-out residual reconstruction feedback into subsequent routing steps.
      7. Online delayed-evidence selective withdrawal / re-entry gate.
    """

    def __init__(self, cfg: LineageConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.width
        self.d = d
        self.n_slots = 4
        self.n_caps = cfg.n_caps
        self.base_head = nn.Sequential(nn.Linear(3, d), nn.SiLU(), nn.Linear(d, 2))
        self.enc = nn.Linear(3, d)

        # Build G_comp DAG via clipr_net.alin (ensuring randwire_ws differs from fixed_chain).
        comp_seed = cfg.comp_seed
        spec = build_comp_graph(cfg.comp_wiring, cfg.comp_nodes, ws_k=2, ws_p=0.5, seed=comp_seed)
        if cfg.comp_wiring == "randwire_ws":
            chain_edges = build_comp_graph("fixed_chain", cfg.comp_nodes, seed=comp_seed).edges
            if spec.edges == chain_edges:
                spec = build_comp_graph("randwire_ws", cfg.comp_nodes, ws_k=2, ws_p=0.5, seed=42)
        self.comp_spec = spec
        self.comp_ops = nn.ModuleList(nn.Linear(d, d) for _ in range(1, cfg.comp_nodes))
        self.comp_preds = [spec.predecessors(v) for v in range(1, cfg.comp_nodes)]

        # CapsNet + Conceptual Field parameters.
        self.cap_proj = nn.Linear(d, d * cfg.n_caps)
        self.role_proj = nn.Linear(d, 2)
        self.amp_proj = nn.Linear(d, 1)
        self.cap_logits_init = nn.Parameter(torch.zeros(cfg.n_caps))
        self.dec_proj = nn.Linear(d, 2)
        self.res_proj = nn.Linear(2, d)
        self.res_gate = nn.Parameter(torch.tensor(0.25))

        # G_latent(x) attention + message kernel.
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.msg_mlp = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU())
        self.rel_head = nn.Linear(d * 2 + 3, 2)  # reads bound field + local cov summary.

        # Non-self directed edge list for n_slots=4 (4 * 3 = 12 edges).
        non_self = [[j for j in range(4) if j != i] for i in range(4)]
        self.register_buffer("non_self_idx", torch.tensor(non_self, dtype=torch.long))
        if cfg.latent_mode in ("fixed_ring", "fixed_random"):
            f_edges = build_fixed_latent_edges(cfg.latent_mode, 4, cfg.top_k, seed=cfg.latent_seed)
            self.register_buffer("fixed_edges", torch.tensor(f_edges, dtype=torch.long))
        else:
            self.register_buffer("fixed_edges", torch.empty(0, dtype=torch.long))

        # Runtime accounting counters (reset cleanly per trial).
        self.use_relational = True
        self.reset_counters()

    def reset_counters(self) -> None:
        self.routing_activations = 0
        self.binding_activations = 0
        self.edges_executed = 0
        self.edges_possible = 0
        self.comp_edges_executed = 0
        self.gnn_msg_activations = 0
        self.reconstruct_activations = 0
        self.dense_mask_bypass_seen = False
        self.reentry_withdrawals = 0
        self.reentry_reactivation_count = 0
        self.use_relational = True

    def counters_dict(self) -> dict[str, Any]:
        return {
            "routing_activations": int(self.routing_activations),
            "binding_activations": int(self.binding_activations),
            "edges_executed": int(self.edges_executed),
            "edges_possible": int(self.edges_possible),
            "edge_exec_ratio": round(self.edges_executed / float(self.edges_possible), 6)
            if self.edges_possible > 0
            else 0.0,
            "comp_edges_executed": int(self.comp_edges_executed),
            "comp_n_edges_static": len(self.comp_spec.edges),
            "gnn_msg_activations": int(self.gnn_msg_activations),
            "reconstruct_activations": int(self.reconstruct_activations),
            "dense_mask_bypass": bool(self.dense_mask_bypass_seen),
            "reentry_withdrawals": int(self.reentry_withdrawals),
            "reentry_reactivation_count": int(self.reentry_reactivation_count),
            "reentry_active_final": bool(self.use_relational),
        }

    def forward_with_base(self, x: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        bsz = x.size(0)
        y = x - x.mean(dim=1, keepdim=True)
        ctx = c[:, None, None].to(y.dtype).expand(-1, self.n_slots, 1)
        xc = torch.cat([y, ctx], dim=-1)

        # Fallback direct permutation-invariant branch.
        base_logits = self.base_head(xc).mean(dim=1)

        # 1. G_comp wiring DAG (input-independent computation graph).
        states = [F.silu(self.enc(xc))]
        for preds, op in zip(self.comp_preds, self.comp_ops):
            if len(preds) == 1:
                agg = states[preds[0]]
            else:
                agg = states[preds[0]]
                for p in preds[1:]:
                    agg = agg + states[p]
                agg = agg / float(len(preds))
            states.append(F.silu(op(agg)))
            self.comp_edges_executed += len(preds) * bsz
        h = states[-1]

        # 2. G_latent(x) message passing with genuine sparse skip vs dense mask control.
        possible = bsz * self.n_slots * (self.n_slots - 1)
        self.edges_possible += possible
        if cfg.latent_mode != "none":
            q = self.q_proj(h)
            k = self.k_proj(h)
            if cfg.attn_skip_mode == "uniform_all":
                # Ablation: uniform weights across all 12 non-self edges (zero skipping).
                nbr = self.non_self_idx.view(1, 4, 3).expand(bsz, -1, -1)
                flat_idx = nbr.reshape(bsz, 12)
                gathered = torch.gather(h, 1, flat_idx.unsqueeze(-1).expand(-1, -1, self.d)).view(bsz, 4, 3, self.d)
                weights = torch.full((bsz, 4, 3, 1), 1.0 / 3.0, dtype=h.dtype, device=h.device)
                n_exec = possible
            elif cfg.attn_skip_mode == "dense_mask_only":
                # Control: deliberately computes msg_mlp on ALL 12 edges then masks to top-k.
                scores = (q @ k.transpose(1, 2)) / math.sqrt(self.d)
                eye = torch.eye(4, dtype=torch.bool, device=h.device).unsqueeze(0)
                scores_masked = scores.masked_fill(eye, -1e4)
                top_idx = scores_masked.topk(cfg.top_k, dim=-1).indices  # (B, 4, k)
                mask = torch.zeros(bsz, 4, 4, dtype=h.dtype, device=h.device)
                mask.scatter_(2, top_idx, 1.0)
                nbr = self.non_self_idx.view(1, 4, 3).expand(bsz, -1, -1)
                flat_idx = nbr.reshape(bsz, 12)
                gathered = torch.gather(h, 1, flat_idx.unsqueeze(-1).expand(-1, -1, self.d)).view(bsz, 4, 3, self.d)
                pair_scores = torch.gather(scores_masked, 2, nbr)
                pair_mask = torch.gather(mask, 2, nbr)
                w_raw = (pair_scores.exp() * pair_mask)
                w_den = w_raw.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                weights = (w_raw / w_den).unsqueeze(-1)
                n_exec = possible
                self.dense_mask_bypass_seen = True
            else:
                # Genuine sparse top-k execution (unselected edges never enter msg_mlp).
                if cfg.latent_mode in ("fixed_ring", "fixed_random"):
                    sel_idx = self.fixed_edges.unsqueeze(0).expand(bsz, -1, -1)
                else:
                    scores = (q @ k.transpose(1, 2)) / math.sqrt(self.d)
                    eye = torch.eye(4, dtype=torch.bool, device=h.device).unsqueeze(0)
                    scores = scores.masked_fill(eye, -1e4)
                    sel_idx = scores.topk(cfg.top_k, dim=-1).indices
                k_eff = sel_idx.size(-1)
                flat_idx = sel_idx.reshape(bsz, 4 * k_eff)
                gathered = torch.gather(h, 1, flat_idx.unsqueeze(-1).expand(-1, -1, self.d)).view(bsz, 4, k_eff, self.d)
                if cfg.latent_mode == "dynamic_topk":
                    pair_scores = torch.gather(scores, 2, sel_idx)
                    weights = F.softmax(pair_scores, dim=-1).unsqueeze(-1)
                else:
                    weights = torch.full((bsz, 4, k_eff, 1), 1.0 / float(k_eff), dtype=h.dtype, device=h.device)
                n_exec = bsz * 4 * k_eff

            self.edges_executed += n_exec
            if cfg.gnn_msg_enabled:
                recv = h.unsqueeze(2).expand_as(gathered)
                msgs = self.msg_mlp(torch.cat([recv, gathered], dim=-1))
                self.gnn_msg_activations += n_exec
            else:
                msgs = gathered
            h = h + (weights * msgs).sum(dim=2)

        # 3. CapsNet dynamic routing + Conceptual Field content x role binding.
        votes = self.cap_proj(h).view(bsz, 4, self.n_caps, self.d)
        r_vec = torch.tanh(self.role_proj(h))
        amp = self.amp_proj(h).sigmoid()
        b_logits = self.cap_logits_init.view(1, 1, self.n_caps).expand(bsz, 4, self.n_caps)
        field_out = None
        for it in range(cfg.routing_iters):
            if cfg.capsnet_routing:
                gamma = F.softmax(b_logits, dim=-1)
                self.routing_activations += bsz
            else:
                gamma = torch.full_like(b_logits, 1.0 / float(self.n_caps))
            u_routed = (gamma.unsqueeze(-1) * votes).sum(dim=2)  # (B, 4, d)
            if cfg.cf_binding:
                # Conceptual Field outer-product content x role binding.
                field = torch.einsum("bnd,bnr->bdr", amp * u_routed, r_vec) / 4.0
                self.binding_activations += bsz
                field_out = field
                recon_slot = torch.einsum("bdr,bnr->bnd", field, r_vec)
            else:
                # Ablated: uniform mean field ignoring slot roles.
                mean_f = (amp * u_routed).mean(dim=1, keepdim=True)
                field_out = torch.cat([mean_f.transpose(1, 2), torch.zeros_like(mean_f.transpose(1, 2))], dim=2)
                recon_slot = mean_f.expand(-1, 4, -1)

            if it + 1 < cfg.routing_iters:
                s_cap = torch.einsum("bnk,bnkd->bkd", amp * gamma, votes)
                z_cap = squash(s_cap)
                delta = torch.einsum("bnkd,bkd->bnk", votes, z_cap) / math.sqrt(self.d)
                if cfg.residual_feedback:
                    # Held-out mean prediction residual (uses only other slots, never target slot).
                    x_hat_other = self.dec_proj((recon_slot.sum(dim=1, keepdim=True) - recon_slot) / 3.0)
                    res_obs = y - x_hat_other
                    res_lat = self.res_proj(res_obs)
                    agree_res = torch.einsum("bnd,kd->bnk", res_lat, z_cap.mean(dim=0)) / math.sqrt(self.d)
                    delta = delta + self.res_gate * agree_res
                    self.reconstruct_activations += bsz
                b_logits = b_logits + delta

        # Combine bound Conceptual Field readout with centered pairwise interaction summary.
        assert field_out is not None
        cov = _cov_features(x)
        read_vec = torch.cat([field_out.mean(dim=2), field_out[:, :, 0] - field_out[:, :, 1], cov], dim=-1)
        rel_logits = base_logits + self.rel_head(read_vec)
        return rel_logits, base_logits

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        rel_logits, base_logits = self.forward_with_base(x, c)
        if self.cfg.reentry_enabled and not self.use_relational:
            return base_logits
        return rel_logits


def _build_arm_model(arm: str, seed: int) -> nn.Module:
    torch.manual_seed(_derive_uint31("model_init", arm, seed))
    if arm == "threshold_fixed_stat":
        return ThresholdFixedStat()
    if arm == "direct_mlp":
        return Direct()
    if arm == "direct_quadratic":
        return Quadratic()
    if arm == "direct_fourth_moment":
        return DirectFourthMoment()
    if arm == "fixed_role_proj":
        return FixedRoleProj()
    if arm == "learned_role_proj":
        return Roles()
    if arm == "random_bundle_search":
        return RandomBundleSearchModel(seed=_derive_uint31("bundle", seed))
    if arm == "exact_full_enum_small":
        return ExactFullEnumSmallModel()
    if arm in LINEAGE_CONFIGS:
        base_cfg = LINEAGE_CONFIGS[arm]
        # Deterministic per-seed non-chain RandWire seed and random latent edge seed.
        cfg = LineageConfig(
            width=base_cfg.width,
            n_caps=base_cfg.n_caps,
            comp_wiring=base_cfg.comp_wiring,
            comp_nodes=base_cfg.comp_nodes,
            comp_seed=_derive_uint31("comp", seed),
            capsnet_routing=base_cfg.capsnet_routing,
            routing_iters=base_cfg.routing_iters,
            cf_binding=base_cfg.cf_binding,
            latent_mode=base_cfg.latent_mode,
            top_k=base_cfg.top_k,
            gnn_msg_enabled=base_cfg.gnn_msg_enabled,
            attn_skip_mode=base_cfg.attn_skip_mode,
            residual_feedback=base_cfg.residual_feedback,
            reentry_enabled=base_cfg.reentry_enabled,
            latent_seed=_derive_uint31("latent_fix", seed),
        )
        return CLIPRLineageNet(cfg)
    raise ValueError(f"unknown arm: {arm!r}")


def _step_model(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    x: torch.Tensor,
    c: torch.Tensor,
    act: torch.Tensor,
    bit: torch.Tensor,
) -> tuple[float, float | None, float | None]:
    """One delayed-bandit update reading ONLY the selected action's bit."""
    opt.zero_grad(set_to_none=True)
    if isinstance(model, CLIPRLineageNet):
        rel_logits, base_logits = model.forward_with_base(x, c)
        logits = rel_logits if (not model.cfg.reentry_enabled or model.use_relational) else base_logits
        sel = logits.gather(1, act[:, None]).squeeze(1)
        loss = F.binary_cross_entropy_with_logits(sel, bit)
        if model.cfg.reentry_enabled:
            sel_base = base_logits.gather(1, act[:, None]).squeeze(1)
            loss = loss + 0.25 * F.binary_cross_entropy_with_logits(sel_base, bit)
            with torch.no_grad():
                acc_rel = float(((rel_logits.argmax(1) == act).float() * bit + (rel_logits.argmax(1) != act).float() * (1.0 - bit)).mean().item())
                acc_base = float(((base_logits.argmax(1) == act).float() * bit + (base_logits.argmax(1) != act).float() * (1.0 - bit)).mean().item())
        else:
            acc_rel = None
            acc_base = None
    else:
        logits = model(x, c)
        sel = logits.gather(1, act[:, None]).squeeze(1)
        loss = F.binary_cross_entropy_with_logits(sel, bit)
        acc_rel = None
        acc_base = None
    loss.backward()
    opt.step()
    return float(loss.item()), acc_rel, acc_base


def _update_reentry_gate(model: CLIPRLineageNet, ema_adv: float, seen: int) -> tuple[float, bool]:
    """Online delayed-evidence selective withdrawal / re-entry rule."""
    if not model.cfg.reentry_enabled or seen < 4:
        return ema_adv, False
    toggled = False
    if model.use_relational and ema_adv < -0.025:
        model.use_relational = False
        model.reentry_withdrawals += 1
        toggled = True
    elif (not model.use_relational) and ema_adv > 0.020:
        model.use_relational = True
        model.reentry_reactivation_count += 1
        toggled = True
    return ema_adv, toggled


def check_gauge_equivalence(seed: int = 12345) -> dict[str, Any]:
    """Verify exact gauge equivalence between learned_role_proj and direct_quadratic."""
    torch.manual_seed(seed)
    roles = Roles().double()
    quad = Quadratic().double()
    with torch.no_grad():
        # For each context c, compute Q_ca = A_c^T W_a A_c and map to [S00, 2*S01, S11].
        axes = roles.axes  # (2, 4, 2)
        w_r = roles.out.weight  # (2, 10)
        b_r = roles.out.bias  # (2,)
        q_w = torch.zeros(2, 3, 2, dtype=torch.float64)
        for c_idx in range(2):
            for a_idx in range(2):
                mat = torch.zeros(4, 4, dtype=torch.float64)
                mat[roles.ij[0], roles.ij[1]] = w_r[a_idx]
                sym = 0.5 * (mat + mat.T)
                q_ca = axes[c_idx].T @ sym @ axes[c_idx]
                q_w[c_idx, 0, a_idx] = q_ca[0, 0]
                q_w[c_idx, 1, a_idx] = q_ca[0, 1] + q_ca[1, 0]
                q_w[c_idx, 2, a_idx] = q_ca[1, 1]
        quad.weight.copy_(q_w)
        quad.bias.copy_(b_r)
        x = torch.randn(32, 4, 2, dtype=torch.float64)
        c = torch.randint(2, (32,))
        max_abs = float((roles(x, c) - quad(x, c)).abs().max().item())
    return {"max_abs_logit_diff": max_abs, "tol": 1e-12, "passed": bool(max_abs <= 1e-12)}


def _run_one_arm_budget(
    arm: str,
    seed: int,
    budget_label: str,
    budget_ms: float,
    streams: dict[str, list[tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]],
    evals: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run one (budget, seed, arm) across all 5 regimes under a single hard budget."""
    stage_deadline_ms = STAGE_FRACTION * budget_ms
    ledger = TotalComputeLedger(
        device="cpu",
        budget_ms=budget_ms,
        stage_deadline_ms=stage_deadline_ms,
        gap_tolerance_ms=2.0,
        deploy_count=len(REGIMES),
    )
    ledger.start()
    start_ns = ledger.window_start_ns
    assert start_ns is not None
    stage_deadline_ns = start_ns + round(stage_deadline_ms * 1e6)

    per_regime: dict[str, dict[str, Any]] = {}
    eval_actions: dict[str, np.ndarray] = {}
    models_by_regime: dict[str, nn.Module] = {}
    opts_by_regime: dict[str, torch.optim.Optimizer] = {}
    hist_by_regime: dict[str, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
    total_params = 0
    calibration_ms = 0.0
    total_updates = 0
    total_replay = 0
    total_routing_act = 0
    total_binding_act = 0
    total_edges_exec = 0
    total_edges_poss = 0
    total_comp_edges = 0
    total_gnn_msg = 0
    total_recon_act = 0
    total_withdrawals = 0
    total_reactivate = 0
    any_dense_bypass = False

    # Phase 1: initialization (calibration overhead).
    with ledger.phase("init_train", rows=len(REGIMES), work_units=len(REGIMES)) as sp_init:
        t_cal0 = time.perf_counter_ns()
        for r_idx, reg in enumerate(REGIMES):
            m = _build_arm_model(arm, seed + 1000 * r_idx)
            lr = 0.03 if arm in ("direct_quadratic", "direct_fourth_moment", "threshold_fixed_stat", "fixed_role_proj", "random_bundle_search", "exact_full_enum_small") else 0.025
            opt = torch.optim.Adam(m.parameters(), lr=lr)
            models_by_regime[reg] = m
            opts_by_regime[reg] = opt
            hist_by_regime[reg] = []
            if r_idx == 0:
                total_params = sum(p.numel() for p in m.parameters() if p.requires_grad)
        calibration_ms = (time.perf_counter_ns() - t_cal0) / 1e6
        sp_init.set_work_units(len(REGIMES), state_changed=True)
    ledger.calibration_ms = calibration_ms

    # Split training stage evenly across the 5 regimes.
    n_reg = len(REGIMES)
    for r_idx, reg in enumerate(REGIMES):
        m = models_by_regime[reg]
        opt = opts_by_regime[reg]
        stream = streams[reg]
        hist = hist_by_regime[reg]
        reg_start_ns = ledger._clock_fn()
        reg_deadline_ns = start_ns + round((stage_deadline_ms * (r_idx + 1) / n_reg) * 1e6)
        reg_online_deadline_ns = reg_start_ns + round(0.55 * max(0, reg_deadline_ns - reg_start_ns))
        m.train()

        # Phase 2: data encoding / preparation.
        with ledger.phase("data_encode", rows=len(stream), work_units=1) as sp:
            first_x, first_c = stream[0][2], stream[0][3]
            _ = first_x - first_x.mean(dim=1, keepdim=True)
            sp.set_work_units(len(stream), state_changed=True)

        # Phase 3: candidate proposal / alignment (Walsh enumeration or role proj).
        with ledger.phase("propose_align", rows=first_x.size(0), work_units=1) as sp:
            if isinstance(m, ExactFullEnumSmallModel):
                _ = m._features(first_x)
                sp.set_work_units(m.masks_checked, state_changed=True)
            elif isinstance(m, RandomBundleSearchModel):
                _ = m._features(first_x, first_c)
                sp.set_work_units(m.g_bundles * 2, state_changed=True)
            else:
                _ = _cov_features(first_x)
                sp.set_work_units(1, state_changed=True)

        # Phase 4: graph & attention preparation.
        with ledger.phase("graph_attention", rows=first_x.size(0), work_units=1) as sp:
            if isinstance(m, CLIPRLineageNet):
                sp.set_work_units(max(1, len(m.comp_spec.edges)), state_changed=True)
            else:
                sp.set_work_units(1, state_changed=True)

        # Phase 5: interaction / reconstruction setup.
        with ledger.phase("interact_reconstruct", rows=1, work_units=1) as sp:
            sp.set_work_units(1, state_changed=True)

        # Phase 6: exploration / random action log registration.
        with ledger.phase("explore_random", rows=len(stream), work_units=len(stream)) as sp:
            sp.set_work_units(len(stream), state_changed=True)

        # Phase 7: memory cache warm entry.
        with ledger.phase("memory_cache", rows=len(stream), work_units=1) as sp:
            hist.extend((x, c, act, bit) for _, _, x, c, act, bit in stream)
            sp.set_work_units(len(hist), state_changed=True)

        # Phase 8: device transfer / synchronization bookkeeping (CPU contiguous check).
        with ledger.phase("device_transfer_sync", rows=1, work_units=1) as sp:
            _ = hist[0][0].is_contiguous()
            sp.set_work_units(1, state_changed=True)

        # Initial online delayed pass (reserving ~45% of regime window for residual replay).
        ema_adv = 0.0
        seen_reentry = 0
        online_steps = 0
        with ledger.phase("backward_opt", rows=0, work_units=0) as sp_bw:
            rows_bw = 0
            for t_idx, (x, c, act, bit) in enumerate(hist):
                if t_idx >= 1 and ledger._clock_fn() + REGIME_SAFETY_MARGIN_NS >= reg_online_deadline_ns:
                    break
                _, acc_rel, acc_base = _step_model(m, opt, x, c, act, bit)
                rows_bw += x.size(0)
                online_steps += 1
                if acc_rel is not None and acc_base is not None:
                    adv = acc_rel - acc_base
                    ema_adv = adv if seen_reentry == 0 else (0.75 * ema_adv + 0.25 * adv)
                    seen_reentry += 1
            sp_bw.rows = rows_bw
            sp_bw.set_work_units(max(1, online_steps), state_changed=(online_steps > 0))
        total_updates += online_steps

        # Phase 9: external controller / reentry check + Phase 10: withdraw/switch/reentry.
        with ledger.phase("external_controller", rows=1, work_units=1) as sp:
            if isinstance(m, CLIPRLineageNet):
                _update_reentry_gate(m, ema_adv, seen_reentry)
            sp.set_work_units(1, state_changed=True)

        with ledger.phase("withdraw_switch_reentry", rows=1, work_units=1) as sp:
            active_now = m.use_relational if isinstance(m, CLIPRLineageNet) else False
            sp.set_work_units(1 + (1 if active_now else 0), state_changed=True)

        # Phase 11: cross-fit / diagnostic statistic check.
        with ledger.phase("crossfit_stat", rows=hist[0][0].size(0), work_units=1) as sp:
            _ = float(bit_mean) if (bit_mean := hist[0][3].mean().item()) is not None else 0.0
            sp.set_work_units(1, state_changed=True)

        # Phase 12: iterative refinement / productive residual replay up to reg_deadline_ns.
        if ledger._clock_fn() + REGIME_SAFETY_MARGIN_NS < reg_deadline_ns:
            runner = ResidualBudgetRunner(
                ledger,
                work_kind="sgd_replay_update",
                phase_name="iterative_refine",
                max_steps=50_000,
            )

            def _replay_step(step_idx: int, _m: nn.Module = m, _opt: torch.optim.Optimizer = opt, _hist: list = hist) -> ResidualStepResult:
                nonlocal ema_adv, seen_reentry
                x_b, c_b, a_b, y_b = _hist[step_idx % len(_hist)]
                _, ar, ab = _step_model(_m, _opt, x_b, c_b, a_b, y_b)
                if isinstance(_m, CLIPRLineageNet) and ar is not None and ab is not None:
                    adv_b = ar - ab
                    ema_adv = 0.8 * ema_adv + 0.2 * adv_b
                    seen_reentry += 1
                    if step_idx % 4 == 3:
                        _update_reentry_gate(_m, ema_adv, seen_reentry)
                return ResidualStepResult(
                    work_units=1,
                    work_kind="sgd_replay_update",
                    rows=int(x_b.size(0)),
                    state_changed=True,
                )

            rep = runner.run(
                _replay_step,
                stage_deadline_ns=reg_deadline_ns,
                min_steps=1,
                safety_margin_ns=REGIME_SAFETY_MARGIN_NS,
            )
            total_replay += rep.steps
            total_updates += rep.steps
        else:
            with ledger.phase("iterative_refine", rows=1, work_units=1, is_residual=False) as sp_ref:
                if isinstance(m, CLIPRLineageNet):
                    _update_reentry_gate(m, ema_adv, seen_reentry)
                sp_ref.set_work_units(1, state_changed=True)

    ledger.mark_stage_end()

    # Phase 14: held-out evaluation across all 5 regimes (no labels leaked!).
    with ledger.phase("feedback_eval", rows=sum(evals[r][0].size(0) for r in REGIMES), work_units=len(REGIMES)) as sp_ev:
        with torch.no_grad():
            for reg in REGIMES:
                m = models_by_regime[reg]
                m.eval()
                x_e, c_e, s_e, u_draw = evals[reg]
                logits = m(x_e, c_e)
                act_e = logits.argmax(dim=1)
                probs = torch.sigmoid(4.0 * s_e * act_e.float())
                hits = int((u_draw < probs).sum().item())
                n_e = int(x_e.size(0))
                eval_actions[reg] = act_e.detach().cpu().numpy().astype(np.int8)
                reg_entry: dict[str, Any] = {
                    "n_eval": n_e,
                    "hits": hits,
                    "accuracy": round(hits / float(n_e), 6),
                    "arm1_rate": round(float(act_e.float().mean().item()), 6),
                }
                if isinstance(m, CLIPRLineageNet):
                    cd = m.counters_dict()
                    reg_entry["lineage"] = cd
                    reg_entry["activated_reconstruct_effect"] = (
                        UNESTIMATED_ZERO_EXPOSURE if cd["reconstruct_activations"] == 0 else "estimated_via_paired_ablation"
                    )
                    total_routing_act += cd["routing_activations"]
                    total_binding_act += cd["binding_activations"]
                    total_edges_exec += cd["edges_executed"]
                    total_edges_poss += cd["edges_possible"]
                    total_comp_edges += cd["comp_edges_executed"]
                    total_gnn_msg += cd["gnn_msg_activations"]
                    total_recon_act += cd["reconstruct_activations"]
                    total_withdrawals += cd["reentry_withdrawals"]
                    total_reactivate += cd["reentry_reactivation_count"]
                    any_dense_bypass = any_dense_bypass or cd["dense_mask_bypass"]
                else:
                    reg_entry["activated_reconstruct_effect"] = UNESTIMATED_ZERO_EXPOSURE
                per_regime[reg] = reg_entry
        sp_ev.set_work_units(len(REGIMES), state_changed=True)

    ledger.stop()
    meter = ledger.summary()
    row: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "node": NODE_ID,
        "budget_label": budget_label,
        "budget_ms": float(budget_ms),
        "seed": int(seed),
        "arm": arm,
        "arm_group": (
            "baseline_10" if arm in BASELINES_10
            else "ablation_7" if arm in ABLATIONS_7
            else "extra_control_3"
        ),
        "params": int(total_params),
        "updates": int(total_updates),
        "replay_steps": int(total_replay),
        "calibration_ms": round(calibration_ms, 6),
        "per_regime": per_regime,
        "lineage_totals": {
            "routing_activations": total_routing_act,
            "binding_activations": total_binding_act,
            "edges_executed": total_edges_exec,
            "edges_possible": total_edges_poss,
            "edge_exec_ratio": round(total_edges_exec / float(total_edges_poss), 6) if total_edges_poss > 0 else 0.0,
            "comp_edges_executed": total_comp_edges,
            "gnn_msg_activations": total_gnn_msg,
            "reconstruct_activations": total_recon_act,
            "reentry_withdrawals": total_withdrawals,
            "reentry_reactivation_count": total_reactivate,
            "dense_mask_bypass": bool(any_dense_bypass),
        },
        "activated_reconstruct_effect": (
            UNESTIMATED_ZERO_EXPOSURE if total_recon_act == 0 else "estimated_via_paired_ablation"
        ),
        "meter": meter,
    }
    return row, eval_actions


def measure_attention_skip_vs_dense_mask(seeds: list[int], n_eval: int = 256, reps: int = 60) -> dict[str, Any]:
    """Direct paired micro-benchmark comparing actual skipped execution vs dense masking."""
    skip_ms_list: list[float] = []
    dense_ms_list: list[float] = []
    skip_edges: list[int] = []
    dense_edges: list[int] = []
    possible_edges: list[int] = []
    max_logit_diffs: list[float] = []

    for s in seeds:
        cfg_skip = LineageConfig(
            comp_seed=_derive_uint31("comp", s),
            attn_skip_mode="actual_skip",
            latent_seed=_derive_uint31("latent_fix", s),
        )
        cfg_dense = LineageConfig(
            comp_seed=_derive_uint31("comp", s),
            attn_skip_mode="dense_mask_only",
            latent_seed=_derive_uint31("latent_fix", s),
        )
        torch.manual_seed(_derive_uint31("micro_m", s))
        m_skip = CLIPRLineageNet(cfg_skip)
        m_dense = CLIPRLineageNet(cfg_dense)
        m_dense.load_state_dict(m_skip.state_dict())
        m_skip.eval()
        m_dense.eval()
        x = torch.randn(n_eval, 4, 2)
        c = torch.randint(2, (n_eval,))
        with torch.no_grad():
            for _ in range(5):
                _ = m_skip(x, c)
                _ = m_dense(x, c)
            m_skip.reset_counters()
            m_dense.reset_counters()
            t0 = time.perf_counter_ns()
            for _ in range(reps):
                out_s = m_skip(x, c)
            t1 = time.perf_counter_ns()
            for _ in range(reps):
                out_d = m_dense(x, c)
            t2 = time.perf_counter_ns()
            diff = float((out_s - out_d).abs().max().item())
        skip_ms_list.append((t1 - t0) / 1e6 / reps)
        dense_ms_list.append((t2 - t1) / 1e6 / reps)
        skip_edges.append(m_skip.edges_executed // reps)
        dense_edges.append(m_dense.edges_executed // reps)
        possible_edges.append(m_skip.edges_possible // reps)
        max_logit_diffs.append(diff)

    med_skip = float(np.median(skip_ms_list))
    med_dense = float(np.median(dense_ms_list))
    return {
        "n_seeds": len(seeds),
        "n_eval": n_eval,
        "reps_per_seed": reps,
        "actual_skip_median_ms": round(med_skip, 6),
        "dense_mask_median_ms": round(med_dense, 6),
        "dense_over_skip_latency_ratio": round(med_dense / med_skip, 4) if med_skip > 0 else None,
        "actual_skip_edges_executed": int(np.median(skip_edges)),
        "dense_mask_edges_executed": int(np.median(dense_edges)),
        "edges_possible": int(np.median(possible_edges)),
        "actual_skip_edge_ratio": round(float(np.median(skip_edges)) / float(np.median(possible_edges)), 4),
        "dense_mask_edge_ratio": round(float(np.median(dense_edges)) / float(np.median(possible_edges)), 4),
        "actual_skip_dense_mask_bypass": False,
        "dense_mask_only_dense_mask_bypass": True,
        "max_abs_logit_diff": round(max(max_logit_diffs), 8),
    }


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjusted p-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * float(p_values[idx])
        running_max = max(running_max, val)
        adj[idx] = round(min(1.0, running_max), 6)
    return adj


def compute_cluster_bootstrap_holm(
    rows: list[dict[str, Any]],
    *,
    budget_label: str,
    bootstrap_seed: int,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
    alpha: float = ALPHA,
    delta_min: float = DELTA_MIN_ACC,
) -> dict[str, Any]:
    """Simultaneous 95% cluster-bootstrap CIs (B=4000) + Holm-Bonferroni for one budget."""
    sub = [r for r in rows if r["budget_label"] == budget_label]
    seeds = sorted({int(r["seed"]) for r in sub})
    n_c = len(seeds)
    acc: dict[tuple[int, str, str], float] = {}
    for r in sub:
        s = int(r["seed"])
        a = r["arm"]
        for reg in REGIMES:
            acc[(s, a, reg)] = float(r["per_regime"][reg]["hits"]) / float(r["per_regime"][reg]["n_eval"])

    rng = np.random.default_rng(int(bootstrap_seed))
    idx_draw = rng.integers(0, n_c, size=(bootstrap_resamples, n_c))

    # Primary family: clipr_selective_reentry vs every simple baseline across all 5 regimes.
    primary_entries: list[dict[str, Any]] = []
    centered_list: list[np.ndarray] = []
    obs_list: list[float] = []
    for reg in REGIMES:
        for comp in SIMPLE_BASELINES:
            diffs = np.asarray(
                [acc[(s, "clipr_selective_reentry", reg)] - acc[(s, comp, reg)] for s in seeds],
                dtype=np.float64,
            )
            obs = float(diffs.mean())
            sd = float(diffs.std(ddof=1)) if n_c > 1 else 0.0
            bm = diffs[idx_draw].mean(axis=1)
            cent = bm - obs
            lo_pt, hi_pt = np.quantile(bm, [alpha / 2.0, 1.0 - alpha / 2.0])
            p_two = float((1 + np.sum(np.abs(cent) >= abs(obs) - 1e-15)) / (bootstrap_resamples + 1))
            centered_list.append(cent)
            obs_list.append(obs)
            primary_entries.append(
                {
                    "budget_label": budget_label,
                    "regime": reg,
                    "ref_arm": "clipr_selective_reentry",
                    "comparator": comp,
                    "n_clusters": n_c,
                    "diff_mean": round(obs, 6),
                    "diff_sd": round(sd, 6),
                    "ci95_pointwise": [round(float(lo_pt), 6), round(float(hi_pt), 6)],
                    "p_boot_two_sided": round(p_two, 6),
                }
            )

    mat_cent = np.vstack(centered_list)
    q_sim = float(np.quantile(np.max(np.abs(mat_cent), axis=0), 1.0 - alpha))
    p_holm_all = holm_bonferroni([e["p_boot_two_sided"] for e in primary_entries])
    for i, e in enumerate(primary_entries):
        d = obs_list[i]
        e["ci95_sim_global"] = [round(d - q_sim, 6), round(d + q_sim, 6)]
        e["p_holm_global"] = p_holm_all[i]
        e["clears_delta_min_1pp"] = bool((d - q_sim) > delta_min)

    # Also compute per-regime simultaneous band (m=len(SIMPLE_BASELINES)) + reduction decision.
    reduction_verdicts: dict[str, dict[str, Any]] = {}
    for reg in REGIMES:
        idxs = [i for i, e in enumerate(primary_entries) if e["regime"] == reg]
        reg_cent = np.vstack([centered_list[i] for i in idxs])
        q_reg = float(np.quantile(np.max(np.abs(reg_cent), axis=0), 1.0 - alpha))
        p_reg_holm = holm_bonferroni([primary_entries[i]["p_boot_two_sided"] for i in idxs])
        for pos, i in enumerate(idxs):
            d = obs_list[i]
            primary_entries[i]["ci95_sim_regime"] = [round(d - q_reg, 6), round(d + q_reg, 6)]
            primary_entries[i]["p_holm_regime"] = p_reg_holm[pos]
            primary_entries[i]["clears_delta_min_1pp_regime"] = bool((d - q_reg) > delta_min)

        beats_all_global = all(primary_entries[i]["clears_delta_min_1pp"] for i in idxs)
        beats_all_regime = all(primary_entries[i]["clears_delta_min_1pp_regime"] for i in idxs)
        simple_means = {
            b: float(np.mean([acc[(s, b, reg)] for s in seeds])) for b in SIMPLE_BASELINES
        }
        best_simple = max(simple_means, key=simple_means.get)
        quad_mean = simple_means["direct_quadratic"]
        m4_mean = simple_means["direct_fourth_moment"]
        full_mean = float(np.mean([acc[(s, "clipr_selective_reentry", reg)] for s in seeds]))
        reduced = not beats_all_global
        reduced_target = (
            "direct_fourth_moment"
            if (reg == "same_S_fourth_moment" or m4_mean >= quad_mean + 0.005)
            else "direct_quadratic"
        )
        reduction_verdicts[reg] = {
            "full_mean_acc": round(full_mean, 6),
            "direct_quadratic_mean_acc": round(quad_mean, 6),
            "direct_fourth_moment_mean_acc": round(m4_mean, 6),
            "best_simple_baseline": best_simple,
            "best_simple_mean_acc": round(simple_means[best_simple], 6),
            "beats_all_simple_1pp_global": bool(beats_all_global),
            "beats_all_simple_1pp_regime": bool(beats_all_regime),
            "reduction_declared": bool(reduced),
            "reduced_to": reduced_target if reduced else None,
            "verdict_label": (
                f"reduce_to_{reduced_target}" if reduced else "full_net_clears_1pp_research_only"
            ),
        }

    # Ablation + equal-edge graph + dense-mask contrasts (clipr_selective_reentry - arm).
    ablation_comparators = list(ABLATIONS_7) + list(EXTRA_CONTROLS_3) + [
        "random_bundle_search",
        "exact_full_enum_small",
    ]
    abl_entries: list[dict[str, Any]] = []
    abl_p: list[float] = []
    for reg in REGIMES:
        for comp in ablation_comparators:
            diffs = np.asarray(
                [acc[(s, "clipr_selective_reentry", reg)] - acc[(s, comp, reg)] for s in seeds],
                dtype=np.float64,
            )
            obs = float(diffs.mean())
            sd = float(diffs.std(ddof=1)) if n_c > 1 else 0.0
            bm = diffs[idx_draw].mean(axis=1)
            cent = bm - obs
            lo_pt, hi_pt = np.quantile(bm, [alpha / 2.0, 1.0 - alpha / 2.0])
            p_two = float((1 + np.sum(np.abs(cent) >= abs(obs) - 1e-15)) / (bootstrap_resamples + 1))
            abl_p.append(p_two)
            abl_entries.append(
                {
                    "budget_label": budget_label,
                    "regime": reg,
                    "ref_arm": "clipr_selective_reentry",
                    "comparator": comp,
                    "n_clusters": n_c,
                    "diff_mean": round(obs, 6),
                    "diff_sd": round(sd, 6),
                    "ci95_pointwise": [round(float(lo_pt), 6), round(float(hi_pt), 6)],
                    "p_boot_two_sided": round(p_two, 6),
                }
            )
    abl_holm = holm_bonferroni(abl_p)
    for i, e in enumerate(abl_entries):
        e["p_holm_ablation"] = abl_holm[i]

    return {
        "budget_label": budget_label,
        "bootstrap_resamples": int(bootstrap_resamples),
        "bootstrap_seed": int(bootstrap_seed),
        "alpha": float(alpha),
        "delta_min": float(delta_min),
        "n_clusters": n_c,
        "global_sim_q": round(q_sim, 6),
        "primary_vs_simple_baselines": primary_entries,
        "ablation_and_control_contrasts": abl_entries,
        "reduction_verdicts": reduction_verdicts,
    }


def _aggregate_table(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for blabel in ("short", "long"):
        b_rows = [r for r in rows if r["budget_label"] == blabel]
        if not b_rows:
            continue
        quad_cal = float(np.median([r["calibration_ms"] for r in b_rows if r["arm"] == "direct_quadratic"]))
        quad_dep = float(np.median([r["meter"]["per_deploy_ms"] for r in b_rows if r["arm"] == "direct_quadratic"]))
        m4_cal = float(np.median([r["calibration_ms"] for r in b_rows if r["arm"] == "direct_fourth_moment"]))
        m4_dep = float(np.median([r["meter"]["per_deploy_ms"] for r in b_rows if r["arm"] == "direct_fourth_moment"]))
        b_out: dict[str, Any] = {}
        for arm in ALL_ARMS:
            sub = [r for r in b_rows if r["arm"] == arm]
            if not sub:
                continue
            wall = np.asarray([r["meter"]["wall_union_ms"] for r in sub], dtype=np.float64)
            dep = float(np.median([r["meter"]["per_deploy_ms"] for r in sub]))
            cal = float(np.median([r["calibration_ms"] for r in sub]))
            # Break-even count against direct_quadratic / direct_fourth_moment.
            be_quad = (
                round((cal - quad_cal) / (quad_dep - dep), 2)
                if (quad_dep - dep) > 1e-9 and (cal - quad_cal) >= 0
                else ("never_slower_per_deploy" if dep >= quad_dep else "immediate_dominates")
            )
            be_m4 = (
                round((cal - m4_cal) / (m4_dep - dep), 2)
                if (m4_dep - dep) > 1e-9 and (cal - m4_cal) >= 0
                else ("never_slower_per_deploy" if dep >= m4_dep else "immediate_dominates")
            )
            reg_stats: dict[str, Any] = {}
            for reg in REGIMES:
                accs = np.asarray([r["per_regime"][reg]["accuracy"] for r in sub], dtype=np.float64)
                flips = [
                    r["per_regime"][reg].get("decision_flip_rate_vs_full")
                    for r in sub
                    if r["per_regime"][reg].get("decision_flip_rate_vs_full") is not None
                ]
                reg_stats[reg] = {
                    "acc_mean": round(float(accs.mean()), 6),
                    "acc_sd": round(float(accs.std(ddof=1)) if accs.size > 1 else 0.0, 6),
                    "flip_rate_vs_full_mean": round(float(np.mean(flips)), 6) if flips else None,
                }
            b_out[arm] = {
                "n_seeds": len(sub),
                "params": int(sub[0]["params"]),
                "updates_mean": round(float(np.mean([r["updates"] for r in sub])), 2),
                "replay_steps_mean": round(float(np.mean([r["replay_steps"] for r in sub])), 2),
                "wall_median_ms": round(float(np.median(wall)), 4),
                "wall_p90_ms": round(float(np.quantile(wall, 0.90)), 4),
                "peak_rss_mib_max": round(float(max(r["meter"]["peak_rss_mib"] for r in sub)), 3),
                "calibration_median_ms": round(cal, 4),
                "per_deploy_median_ms": round(dep, 4),
                "breakeven_vs_direct_quadratic": be_quad,
                "breakeven_vs_direct_fourth_moment": be_m4,
                "hard_misses": sum(int(r["meter"]["detection_flags"]["hard_deadline_overrun"]) for r in sub),
                "stage_misses": sum(int(r["meter"]["detection_flags"]["stage_deadline_overrun"]) for r in sub),
                "fake_waits": sum(int(r["meter"]["detection_flags"]["fake_wait"]) for r in sub),
                "missing_phases": sum(int(r["meter"]["detection_flags"]["missing_phase"]) for r in sub),
                "edges_executed_mean": round(float(np.mean([r["lineage_totals"]["edges_executed"] for r in sub])), 1),
                "edges_possible_mean": round(float(np.mean([r["lineage_totals"]["edges_possible"] for r in sub])), 1),
                "dense_mask_bypass_any": any(r["lineage_totals"]["dense_mask_bypass"] for r in sub),
                "reconstruct_activations_total": sum(int(r["lineage_totals"]["reconstruct_activations"]) for r in sub),
                "reentry_withdrawals_total": sum(int(r["lineage_totals"]["reentry_withdrawals"]) for r in sub),
                "reentry_reactivation_total": sum(int(r["lineage_totals"]["reentry_reactivation_count"]) for r in sub),
                "activated_reconstruct_effect": (
                    UNESTIMATED_ZERO_EXPOSURE
                    if sum(int(r["lineage_totals"]["reconstruct_activations"]) for r in sub) == 0
                    else "estimated_via_paired_ablation"
                ),
                "regimes": reg_stats,
            }
        out[blabel] = b_out
    return out


def run_suite(
    *,
    seeds: list[int] | None = None,
    budgets: tuple[tuple[str, float], ...] | None = None,
    batch_size: int = 256,
    n_rounds: int = 12,
    n_eval: int = 256,
    out_jsonl: Path = DEFAULT_JSONL_PATH,
    out_summary: Path = DEFAULT_SUMMARY_PATH,
    gpu_wait_s: float = 5.0,
) -> dict[str, Any]:
    """Execute the full R5 suite and write compact JSONL + summary JSON."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    lock = load_r5_lock()
    use_seeds = seeds if seeds is not None else lock["seeds"]
    use_budgets = (
        budgets
        if budgets is not None
        else (("short", lock["short_budget_ms"]), ("long", lock["long_budget_ms"]))
    )

    t_suite_0 = time.perf_counter_ns()
    gpu_gate = probe_gpu_idle_gate(wait_s=gpu_wait_s)
    versions = collect_versions_and_defaults()
    gauge_check = check_gauge_equivalence()

    # Warm up PyTorch lazy Adam/conv dispatch outside audited measurements.
    warm_streams = {reg: make_regime_stream(reg, 900001, 2, 32, delay=2)[0] for reg in REGIMES}
    warm_evals = {reg: make_regime_eval(reg, 900001, 32) for reg in REGIMES}
    for w_arm in ("threshold_fixed_stat", "direct_mlp", "direct_quadratic", "clipr_selective_reentry", "exact_full_enum_small"):
        _run_one_arm_budget(w_arm, 900001, "short", 350.0, warm_streams, warm_evals)

    all_rows: list[dict[str, Any]] = []
    timing_gates: dict[str, Any] = {}
    bootstrap_results: dict[str, Any] = {}

    for blabel, bms in use_budgets:
        order_seed = lock["short_budget_order_seed"] if blabel == "short" else lock["long_budget_order_seed"]
        orders = balanced_latin_order(ALL_ARMS, len(use_seeds), order_seed)
        arm_totals: dict[str, list[float]] = {a: [] for a in ALL_ARMS}
        hard_misses = 0
        stage_misses = 0
        budget_rows: list[dict[str, Any]] = []

        for s_idx, seed in enumerate(use_seeds):
            streams = {reg: make_regime_stream(reg, seed, n_rounds, batch_size, delay=2)[0] for reg in REGIMES}
            evals = {reg: make_regime_eval(reg, seed, n_eval) for reg in REGIMES}
            seed_rows: dict[str, dict[str, Any]] = {}
            seed_actions: dict[str, dict[str, np.ndarray]] = {}

            for arm in orders[s_idx]:
                row, act_map = _run_one_arm_budget(arm, seed, blabel, bms, streams, evals)
                row["arm_order_pos"] = orders[s_idx].index(arm)
                seed_rows[arm] = row
                seed_actions[arm] = act_map
                arm_totals[arm].append(float(row["meter"]["wall_union_ms"]))
                if row["meter"]["detection_flags"]["hard_deadline_overrun"]:
                    hard_misses += 1
                if row["meter"]["detection_flags"]["stage_deadline_overrun"]:
                    stage_misses += 1

            # Compute genuine paired decision flips vs clipr_selective_reentry on identical scenes.
            full_acts = seed_actions["clipr_selective_reentry"]
            for arm, row in seed_rows.items():
                for reg in REGIMES:
                    a_arm = seed_actions[arm][reg]
                    a_full = full_acts[reg]
                    flips = int(np.sum(a_arm != a_full))
                    row["per_regime"][reg]["decision_flips_vs_full"] = flips
                    row["per_regime"][reg]["decision_flip_rate_vs_full"] = round(flips / float(len(a_full)), 6)
                budget_rows.append(row)

        # Evaluate timing-ratio gates across ALL 20 arms and across BASELINES_10.
        gate_all = evaluate_timing_ratio_gate(
            arm_totals,
            median_max=lock["median_max"],
            p90_max=lock["p90_max"],
            hard_misses=hard_misses,
            stage_misses=stage_misses,
        )
        b10_totals = {a: arm_totals[a] for a in BASELINES_10}
        b10_hard = sum(
            int(r["meter"]["detection_flags"]["hard_deadline_overrun"])
            for r in budget_rows if r["arm"] in BASELINES_10
        )
        b10_stage = sum(
            int(r["meter"]["detection_flags"]["stage_deadline_overrun"])
            for r in budget_rows if r["arm"] in BASELINES_10
        )
        gate_b10 = evaluate_timing_ratio_gate(
            b10_totals,
            median_max=lock["median_max"],
            p90_max=lock["p90_max"],
            hard_misses=b10_hard,
            stage_misses=b10_stage,
        )
        # Preserve violating runs verbatim, flagging invalid_for_superiority if budget gate fails.
        for r in budget_rows:
            r["budget_timing_gate_passed"] = bool(gate_all["passed"])
            if not gate_all["passed"]:
                r["meter"]["detection_flags"]["timing_ratio_violation"] = bool(gate_all["timing_ratio_violation"])
                r["meter"]["status"] = INVALID_SUPERIORITY_STATUS
                r["meter"]["eligible_for_superiority"] = False
        all_rows.extend(budget_rows)
        timing_gates[blabel] = {
            "all_20_arms": gate_all,
            "baselines_10": gate_b10,
        }
        bootstrap_results[blabel] = compute_cluster_bootstrap_holm(
            budget_rows,
            budget_label=blabel,
            bootstrap_seed=lock["bootstrap_seed"] + (0 if blabel == "short" else 1),
            bootstrap_resamples=lock["bootstrap_resamples"],
            alpha=lock["holm_alpha"],
            delta_min=lock["delta_min"],
        )

    skip_vs_dense = measure_attention_skip_vs_dense_mask(use_seeds, n_eval=n_eval, reps=60)
    agg_table = _aggregate_table(all_rows)

    # Explicit ALIN equal-edge summary across dynamic_topk, fixed_ring, fixed_random, none.
    alin_eq: dict[str, Any] = {}
    for blabel, _ in use_budgets:
        alin_eq[blabel] = {
            arm: {
                "edges_executed_mean": agg_table[blabel][arm]["edges_executed_mean"],
                "edges_possible_mean": agg_table[blabel][arm]["edges_possible_mean"],
                "regimes_acc_mean": {
                    reg: agg_table[blabel][arm]["regimes"][reg]["acc_mean"] for reg in REGIMES
                },
            }
            for arm in ("clipr_selective_reentry", "alin_fixed_ring", "alin_random_graph", "ablate_alin_graph")
        }

    zero_exposure_strata = [
        {"budget_label": blabel, "arm": arm}
        for blabel, _ in use_budgets
        for arm in ALL_ARMS
        if agg_table[blabel][arm]["activated_reconstruct_effect"] == UNESTIMATED_ZERO_EXPOSURE
    ]

    # Collect hashes (public-safe relative keys only).
    code_hashes = {
        rel: sha256_file(REPO_ROOT / rel)
        for rel in _CODE_FILES
        if (REPO_ROOT / rel).is_file()
    }
    config_payload = {
        "node": NODE_ID,
        "schema": SCHEMA_VERSION,
        "regimes": list(REGIMES),
        "baselines_10": list(BASELINES_10),
        "simple_baselines": list(SIMPLE_BASELINES),
        "ablations_7": list(ABLATIONS_7),
        "extra_controls_3": list(EXTRA_CONTROLS_3),
        "n_seeds": len(use_seeds),
        "budgets_ms": {lbl: ms for lbl, ms in use_budgets},
        "batch_size": batch_size,
        "n_rounds": n_rounds,
        "n_eval": n_eval,
        "stage_fraction": STAGE_FRACTION,
        "regime_safety_margin_ns": REGIME_SAFETY_MARGIN_NS,
        "bootstrap_resamples": lock["bootstrap_resamples"],
        "holm_alpha": lock["holm_alpha"],
        "delta_min": lock["delta_min"],
    }
    config_sha = sha256_json(config_payload)
    input_sha = sha256_json(
        {
            "lock_sha256": lock["lock_sha256"],
            "seeds": use_seeds,
            "short_budget_order_seed": lock["short_budget_order_seed"],
            "long_budget_order_seed": lock["long_budget_order_seed"],
            "bootstrap_seed": lock["bootstrap_seed"],
        }
    )

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        header = {
            "record_type": "meta",
            "schema": SCHEMA_VERSION,
            "node": NODE_ID,
            "input_sha256": input_sha,
            "config_sha256": config_sha,
            "code_sha256": code_hashes,
            "versions": versions,
            "gpu_idle_gate": gpu_gate,
            "default_promotion_allowed": False,
        }
        fh.write(json.dumps(header, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
        for row in all_rows:
            # Keep every timing/phase/flag/memory field while omitting redundant verbose keys (<3 MiB).
            m_src = row["meter"]
            compact_meter = {
                "wall_union_ms": m_src["wall_union_ms"],
                "raw_interval_sum_ms": m_src["raw_interval_sum_ms"],
                "overlap_saved_ms": m_src["overlap_saved_ms"],
                "total_span_ms": m_src["total_span_ms"],
                "stage_elapsed_ms": m_src["stage_elapsed_ms"],
                "unaccounted_gap_ms": m_src["unaccounted_gap_ms"],
                "cpu_ms": m_src["cpu_ms"],
                "gpu_event_ms": m_src["gpu_event_ms"],
                "gpu_union_ms": m_src["gpu_union_ms"],
                "cpu_to_wall_ratio": m_src["cpu_to_wall_ratio"],
                "peak_rss_mib": m_src["peak_rss_mib"],
                "peak_cuda_mib": m_src["peak_cuda_mib"],
                "calls": m_src["calls"],
                "failures": m_src["failures"],
                "productive_work_units": m_src["productive_work_units"],
                "per_deploy_ms": m_src["per_deploy_ms"],
                "phase_count_seen": m_src["phase_count_seen"],
                "missing_phases": m_src["missing_phases"],
                "detection_flags": m_src["detection_flags"],
                "reasons": m_src["reasons"],
                "status": m_src["status"],
                "eligible_for_superiority": m_src["eligible_for_superiority"],
                "monotonic_start_ns": m_src["monotonic_start_ns"],
                "monotonic_end_ns": m_src["monotonic_end_ns"],
                "phases": {
                    p: {
                        "c": v["calls"],
                        "w": v["wall_ms"],
                        "cpu": v["cpu_ms"],
                        "u": v["work_units"],
                    }
                    for p, v in m_src["phases"].items()
                },
            }
            compact_row = dict(row)
            compact_row["meter"] = compact_meter
            fh.write(json.dumps(compact_row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")

    suite_wall_ms = round((time.perf_counter_ns() - t_suite_0) / 1e6, 3)
    jsonl_bytes = out_jsonl.stat().st_size

    summary: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "node": NODE_ID,
        "publication": "held_before_tag",
        "default_promotion_allowed": False,
        "config": config_payload,
        "config_sha256": config_sha,
        "input_sha256": input_sha,
        "code_sha256": code_hashes,
        "versions": versions,
        "gpu_idle_gate": gpu_gate,
        "suite_wall_ms": suite_wall_ms,
        "total_runs": len(all_rows),
        "contrasts_jsonl_bytes": jsonl_bytes,
        "gauge_equivalence_check": gauge_check,
        "timing_ratio_gates": timing_gates,
        "all_timing_gates_passed": all(
            timing_gates[lbl]["all_20_arms"]["passed"] for lbl, _ in use_budgets
        ),
        "per_budget_arm": agg_table,
        "cluster_bootstrap_holm": bootstrap_results,
        "alin_equal_edge_comparison": alin_eq,
        "attention_skip_vs_dense_mask": skip_vs_dense,
        "zero_exposure_strata": zero_exposure_strata,
        "honest_verdict": {
            "default_promotion_allowed": False,
            "runtime_defaults_unchanged": {
                "policies_default": policies.DEFAULT,
                "default_style": policies.DEFAULT_STYLE,
                "quartz_cpu_mode": versions["runtime_defaults"]["quartz_cpu_mode"],
                "quartz_active": versions["runtime_defaults"]["quartz_active"],
                "quartz_cpu_plus_gpu": versions["runtime_defaults"]["quartz_cpu_plus_gpu"],
            },
            "reduction_verdicts_by_budget": {
                lbl: bootstrap_results[lbl]["reduction_verdicts"] for lbl, _ in use_budgets
            },
            "zero_exposure_rule": UNESTIMATED_ZERO_EXPOSURE,
            "note": (
                "Where clipr_selective_reentry fails to beat every simple baseline by "
                "simultaneous 95% CI lower bound > +1.0 pp, reduction to direct_quadratic "
                "or direct_fourth_moment is formally declared. Any violating timing runs "
                "are retained verbatim flagged time_unmatched_invalid_for_superiority."
            ),
        },
    }
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RC2 R5 full contrasts suite.")
    parser.add_argument("--n-seeds", type=int, default=24)
    parser.add_argument("--short-ms", type=float, default=None)
    parser.add_argument("--long-ms", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-rounds", type=int, default=12)
    parser.add_argument("--n-eval", type=int, default=256)
    parser.add_argument("--gpu-wait-s", type=float, default=5.0)
    parser.add_argument("--out-jsonl", type=Path, default=DEFAULT_JSONL_PATH)
    parser.add_argument("--out-summary", type=Path, default=DEFAULT_SUMMARY_PATH)
    args = parser.parse_args()

    lock = load_r5_lock()
    seeds = lock["seeds"][: args.n_seeds]
    budgets = (
        ("short", lock["short_budget_ms"] if args.short_ms is None else args.short_ms),
        ("long", lock["long_budget_ms"] if args.long_ms is None else args.long_ms),
    )
    summary = run_suite(
        seeds=seeds,
        budgets=budgets,
        batch_size=args.batch_size,
        n_rounds=args.n_rounds,
        n_eval=args.n_eval,
        out_jsonl=args.out_jsonl,
        out_summary=args.out_summary,
        gpu_wait_s=args.gpu_wait_s,
    )
    print(
        json.dumps(
            {
                "node": NODE_ID,
                "total_runs": summary["total_runs"],
                "suite_wall_ms": summary["suite_wall_ms"],
                "contrasts_jsonl_bytes": summary["contrasts_jsonl_bytes"],
                "all_timing_gates_passed": summary["all_timing_gates_passed"],
                "short_gate": summary["timing_ratio_gates"]["short"]["all_20_arms"],
                "long_gate": summary["timing_ratio_gates"]["long"]["all_20_arms"],
                "gauge_ok": summary["gauge_equivalence_check"]["passed"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
