"""A05 research study: architecture utility, cost curve, and lifetime frontier.

Compares seven architectures across independent disjoint seeds on both CPU and
deterministic CUDA using ``clipr_net.cost.EventMeter`` (non-nested exclusive
phases, zero overlap double counting):
  1. ``direct``         - observed-mean direct selection MLP (statistical baseline)
  2. ``rf_full``        - full relational Role-Field + Capsule + ALIN + SFL/CRS/LC/HR
  3. ``rf_reduced``     - reduced relational net (binding + HR core only)
  4. ``rf_no_binding``  - relational ablation with content-role binding removed
  5. ``self_attn``      - standard multi-head Self-Attention + query cross-attention
  6. ``mlp_matched``    - compute-matched positional MLP over flattened slots + queries
  7. ``cnn_matched``    - compute-matched 1D CNN/ResNet over slot sequence + queries

Tasks (uniform zero-leakage barrier ``x_obs = where(mask, 0, raw)`` applied to
every model before encoding):
  (a) ``role_transport``   - train on static canonical roles; evaluate on
                             ``id_static``, ``role_swap``, and ``role_rotated``
  (b) ``order_dependent``  - antisymmetric directed lag-1 cross-product with
                             neutral roles; evaluate on ``order_id`` and
                             ``order_reversed`` (labels flip on reversal)
  (c) ``stat_sufficient``  - linear sign of observed slot mean with distractor
                             roles; evaluate on ``stat_id``

Fixed retraining cost, steady-state per-sample inference latency, H2D/D2H
transfer, and amortized cost across shift-free lifetimes ``H`` are measured
separately from accuracy and from masked raw reconstruction ``R^2`` (Principle 8).

Tracked lock evidence contains deterministic specifications only (zero wall-clock
values). Tracked CSV evidence reports all models and negative regimes honestly.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from clipr_net import policies
from clipr_net.cost import EventMeter
from studies.arch.operators import (
    OperatorConfig,
    RoleFieldOperatorNet,
    estimate_direct_only_macs,
    estimate_operator_net_macs,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCK_OUT = ROOT / "production" / "evidence" / "A05" / "architecture_lock.json"
DEFAULT_CSV_OUT = ROOT / "production" / "evidence" / "A05" / "frontier.csv"

# Disjoint 2205xxxx seed registry (excluded from v1.0.0, J01-J08, and A01-A04).
A05_AUDIT_SEED = 22050011
A05_SEEDS = (22050101, 22050102, 22050103, 22050104, 22050105)
A05_MODEL_SEED = 22051001
A05_COMP_SEED = 22051009

CONTENT_DIM = 6
ROLE_DIM = 6
RANK = 6
N_SLOTS = 6
N_QUERIES = 2
OUTPUTS = 2

MODEL_ORDER = (
    "direct",
    "rf_full",
    "rf_reduced",
    "rf_no_binding",
    "self_attn",
    "mlp_matched",
    "cnn_matched",
)
TASKS = ("role_transport", "order_dependent", "stat_sufficient")
TASK_SPLITS = {
    "role_transport": ("id_static", "role_swap", "role_rotated"),
    "order_dependent": ("order_id", "order_reversed"),
    "stat_sufficient": ("stat_id",),
}

# Locked compute-matched hyperparameters (verified within +/-5% of rf_full MACs).
MLP_H1 = 78
MLP_H2 = 52
CNN_CH = 16
CNN_HEAD = 28
ATTN_DIM = 12
ATTN_HEADS = 2
ATTN_FF = 20

# Locked training, metering, and lifetime-amortization protocol.
TRAIN_CONFIG = {
    "n_train": 256,
    "n_eval": 256,
    "batch_size": 64,
    "epochs": 90,
    "lr": 0.01,
    "optimizer": "Adam",
    "rf_full_sfl_weight": 0.25,
    "rf_hr_weight_role_transport": 0.35,
    "infer_warmup_iters": 5,
    "infer_timed_iters": 20,
    "role_noise_std": 0.06,
    "stat_noise_std": 0.5,
    "stat_weights": [1.0, -0.8, 0.6, -0.4, 0.3, -0.2],
}
HORIZON_GRID = (64, 256, 1024, 4096, 16384)
REF_HORIZON = 1024
REF_COST_LAMBDA = 1e-4  # accuracy points per amortized microsecond (reported with raw curves)
OVERLAP_TOL_MS = 1e-5

CSV_FIELDS = [
    "device",
    "task",
    "eval_split",
    "model",
    "seed",
    "params",
    "macs_per_sample",
    "dense_mask_bypass",
    "task_acc",
    "masked_r2",
    "retrain_wall_ms",
    "retrain_gpu_ms",
    "retrain_cpu_submit_ms",
    "retrain_cpu_sync_ms",
    "infer_wall_us_per_sample",
    "infer_gpu_us_per_sample",
    "h2d_gpu_ms",
    "d2h_gpu_ms",
    "total_excl_wall_ms",
    "overlap_diff_ms",
    "amort_wall_us_h64",
    "amort_wall_us_h256",
    "amort_wall_us_h1024",
    "amort_wall_us_h4096",
    "amort_wall_us_h16384",
    "amort_gpu_us_h64",
    "amort_gpu_us_h256",
    "amort_gpu_us_h1024",
    "amort_gpu_us_h4096",
    "amort_gpu_us_h16384",
    "delta_acc_vs_direct",
    "intervention_gain_vs_id",
    "net_util_wall_h1024",
    "net_util_gpu_h1024",
]


def _r(val: float, digits: int = 6) -> float:
    if not math.isfinite(val):
        return 0.0
    return round(float(val), digits)


def _r2_score(pred: torch.Tensor, target: torch.Tensor) -> float:
    p = pred.to(torch.float64).reshape(-1)
    t = target.to(torch.float64).reshape(-1)
    ss_res = float((p - t).square().sum().item())
    ss_tot = float((t - t.mean()).square().sum().item())
    if ss_tot <= 1e-12:
        return 0.0
    return 1.0 - ss_res / ss_tot


def _canonical_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _random_orthogonal(rng: np.random.Generator, dim: int, det: int | None = None) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    q = q * signs
    if det is not None and np.linalg.det(q) * det < 0:
        q[:, 0] = -q[:, 0]
    return q


def _collect_nested_int_key(obj: Any, target_keys: set[str], out: set[int]) -> None:
    stack: list[Any] = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            for k, v in cur.items():
                if k in target_keys and isinstance(v, int) and not isinstance(v, bool):
                    out.add(v)
                elif isinstance(v, (dict, list)):
                    stack.append(v)
        elif isinstance(cur, list):
            for v in cur:
                if isinstance(v, (dict, list)):
                    stack.append(v)


def _collect_seed_key_ints(obj: Any, out: set[int], in_seed: bool = False) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, int) and in_seed:
        out.add(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _collect_seed_key_ints(v, out, in_seed or ("seed" in k.lower()))
    elif isinstance(obj, list):
        for v in obj:
            _collect_seed_key_ints(v, out, in_seed)


def verify_seed_disjointness() -> dict[str, Any]:
    """Audit A05 seeds against v1.0.0, J01-J08, and A01-A04 registries."""
    j_seeds: set[int] = set()
    a02_seeds: set[int] = set()
    a03_seeds: set[int] = set()
    a04_seeds: set[int] = set()
    all_prior_seed_ints: set[int] = set()
    checked: list[str] = []

    for rel in (
        "production/evidence/J01/protocol.json",
        "production/evidence/J02/scaling.json",
        "production/evidence/J03/null_coverage.json",
        "production/evidence/J04/transitions.json",
        "production/evidence/J05/calibration.json",
        "production/evidence/J06/lock.json",
        "production/evidence/J07/contrasts.json",
    ):
        p = ROOT / rel
        if p.is_file():
            checked.append(rel)
            data = json.loads(p.read_text(encoding="utf-8"))
            _collect_nested_int_key(data, {"stream_seed"}, j_seeds)
            _collect_seed_key_ints(data, all_prior_seed_ints)

    for rel, dest, key_path in (
        ("production/evidence/A01/witness.json", None, ()),
        ("production/evidence/A02/intervention.json", a02_seeds, ("seed_audit", "a02_seeds")),
        ("production/evidence/A03/graph_trace.json", a03_seeds, ("seed_disjointness", "a03_seeds")),
        ("production/evidence/A04/operator_io.json", a04_seeds, ("seed_audit", "a04_seeds")),
    ):
        p = ROOT / rel
        if p.is_file():
            checked.append(rel)
            data = json.loads(p.read_text(encoding="utf-8"))
            _collect_seed_key_ints(data, all_prior_seed_ints)
            if dest is not None:
                node: Any = data
                for part in key_path:
                    node = node.get(part, {}) if isinstance(node, dict) else {}
                if isinstance(node, list):
                    for s in node:
                        if isinstance(s, int) and not isinstance(s, bool):
                            dest.add(s)

    a05_all = {A05_AUDIT_SEED, *A05_SEEDS, A05_MODEL_SEED, A05_COMP_SEED}
    j_col = sorted(a05_all & j_seeds)
    a02_col = sorted(a05_all & a02_seeds)
    a03_col = sorted(a05_all & a03_seeds)
    a04_col = sorted(a05_all & a04_seeds)
    any_col = sorted(a05_all & all_prior_seed_ints)
    v1_col = sorted(s for s in a05_all if 9001 <= s <= 9128)
    return {
        "a05_seeds": sorted(a05_all),
        "checked_files": checked,
        "prior_stream_seed_count": len(j_seeds),
        "a02_seed_count": len(a02_seeds),
        "a03_seed_count": len(a03_seeds),
        "a04_seed_count": len(a04_seeds),
        "all_prior_seed_int_count": len(all_prior_seed_ints),
        "j_collisions": j_col,
        "a02_collisions": a02_col,
        "a03_collisions": a03_col,
        "a04_collisions": a04_col,
        "any_prior_seed_collisions": any_col,
        "v1_overlap": v1_col,
        "ok": not (j_col or a02_col or a03_col or a04_col or any_col or v1_col),
    }


def _zero_barrier(raw: torch.Tensor, roles: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Uniform zero-leakage barrier applied identically before every architecture."""
    x_obs = torch.where(mask.unsqueeze(-1), torch.zeros_like(raw), raw)
    r_hat = F.normalize(roles, dim=-1, eps=1e-8)
    return x_obs, r_hat


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Baseline architectures (all lazy/local, zero change to src/clipr_net/)
# ---------------------------------------------------------------------------

class DirectSelectionBaseline(nn.Module):
    """Observed-mean direct selection MLP (matches RoleFieldOperatorNet.direct_head)."""

    def __init__(self, content_dim: int, rank: int, outputs: int, seed: int) -> None:
        super().__init__()
        h = max(8, 2 * rank)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 77)
            self.net = nn.Sequential(
                nn.Linear(content_dim, h),
                nn.SiLU(),
                nn.Linear(h, outputs),
            )

    def forward(
        self,
        raw: torch.Tensor,
        roles: torch.Tensor,
        mask: torch.Tensor,
        query_roles: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        obs_f = (~mask).unsqueeze(-1).to(raw.dtype)
        obs_count = obs_f.sum(dim=1).clamp_min(1.0)
        x_obs = torch.where(mask.unsqueeze(-1), torch.zeros_like(raw), raw)
        x_mean = x_obs.sum(dim=1) / obs_count
        return self.net(x_mean), {"dense_mask_bypass": False}


class SelfAttentionBaseline(nn.Module):
    """Standard multi-head Self-Attention + query-role cross-attention readout.

    Written with explicit matrix multiplications for strict CPU/CUDA determinism.
    Uses no positional encoding, matching the role-set setting cleanly.
    """

    def __init__(
        self,
        content_dim: int,
        role_dim: int,
        outputs: int,
        *,
        d_model: int = ATTN_DIM,
        n_heads: int = ATTN_HEADS,
        ff_dim: int = ATTN_FF,
        seed: int = A05_MODEL_SEED,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        in_dim = content_dim + role_dim
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 211)
            self.in_proj = nn.Linear(in_dim, d_model)
            self.ln1 = nn.LayerNorm(d_model)
            self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
            self.o_proj = nn.Linear(d_model, d_model, bias=False)
            self.ln2 = nn.LayerNorm(d_model)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, ff_dim),
                nn.SiLU(),
                nn.Linear(ff_dim, d_model),
            )
            self.q_proj = nn.Linear(in_dim, d_model)
            self.cross_kv = nn.Linear(d_model, 2 * d_model, bias=False)
            self.cross_o = nn.Linear(d_model, d_model, bias=False)
            self.head = nn.Linear(N_QUERIES * d_model, outputs)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        return x.view(b, n, self.n_heads, self.d_head).transpose(1, 2)

    def forward(
        self,
        raw: torch.Tensor,
        roles: torch.Tensor,
        mask: torch.Tensor,
        query_roles: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        x_obs, r_hat = _zero_barrier(raw, roles, mask)
        q_hat = F.normalize(query_roles, dim=-1, eps=1e-8)
        slot_in = torch.cat((x_obs, r_hat), dim=-1)
        h = self.in_proj(slot_in)
        h_norm = self.ln1(h)
        q, k, v = self.qkv(h_norm).chunk(3, dim=-1)
        qh, kh, vh = self._split_heads(q), self._split_heads(k), self._split_heads(v)
        scale = 1.0 / math.sqrt(self.d_head)
        attn_logits = torch.matmul(qh, kh.transpose(-2, -1)) * scale
        key_mask = mask[:, None, None, :]
        attn_logits = attn_logits.masked_fill(key_mask, -1e9)
        attn_w = F.softmax(attn_logits, dim=-1)
        attn_out = torch.matmul(attn_w, vh).transpose(1, 2).reshape(h.shape)
        h = h + self.o_proj(attn_out)
        h = h + self.ffn(self.ln2(h))

        q_zeros = torch.zeros(
            (raw.shape[0], query_roles.shape[1], raw.shape[2]),
            dtype=raw.dtype,
            device=raw.device,
        )
        q_emb = self.q_proj(torch.cat((q_zeros, q_hat), dim=-1))
        ck, cv = self.cross_kv(h).chunk(2, dim=-1)
        cqh, ckh, cvh = self._split_heads(q_emb), self._split_heads(ck), self._split_heads(cv)
        c_logits = torch.matmul(cqh, ckh.transpose(-2, -1)) * scale
        c_logits = c_logits.masked_fill(key_mask, -1e9)
        c_w = F.softmax(c_logits, dim=-1)
        c_out = torch.matmul(c_w, cvh).transpose(1, 2).reshape(q_emb.shape)
        q_vec = q_emb + self.cross_o(c_out)
        logits = self.head(q_vec.flatten(1))
        return logits, {"dense_mask_bypass": False}


class MatchedMLPBaseline(nn.Module):
    """Compute-matched positional MLP over flattened [x_obs, r_hat] + q_hat."""

    def __init__(
        self,
        content_dim: int,
        role_dim: int,
        n_slots: int,
        n_queries: int,
        outputs: int,
        *,
        h1: int = MLP_H1,
        h2: int = MLP_H2,
        seed: int = A05_MODEL_SEED,
    ) -> None:
        super().__init__()
        in_dim = n_slots * (content_dim + role_dim) + n_queries * role_dim
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 313)
            self.net = nn.Sequential(
                nn.Linear(in_dim, h1),
                nn.SiLU(),
                nn.Linear(h1, h2),
                nn.SiLU(),
                nn.Linear(h2, outputs),
            )

    def forward(
        self,
        raw: torch.Tensor,
        roles: torch.Tensor,
        mask: torch.Tensor,
        query_roles: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        x_obs, r_hat = _zero_barrier(raw, roles, mask)
        q_hat = F.normalize(query_roles, dim=-1, eps=1e-8)
        feat = torch.cat((torch.cat((x_obs, r_hat), dim=-1).flatten(1), q_hat.flatten(1)), dim=-1)
        return self.net(feat), {"dense_mask_bypass": False}


class MatchedCNNBaseline(nn.Module):
    """Compute-matched 1D CNN/ResNet over slot sequence with query readout."""

    def __init__(
        self,
        content_dim: int,
        role_dim: int,
        n_queries: int,
        outputs: int,
        *,
        channels: int = CNN_CH,
        head_hidden: int = CNN_HEAD,
        seed: int = A05_MODEL_SEED,
    ) -> None:
        super().__init__()
        in_ch = content_dim + role_dim
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 419)
            self.conv1 = nn.Conv1d(in_ch, channels, kernel_size=3, padding=1)
            self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
            self.skip = nn.Conv1d(in_ch, channels, kernel_size=1)
            self.head = nn.Sequential(
                nn.Linear(2 * channels + n_queries * role_dim, head_hidden),
                nn.SiLU(),
                nn.Linear(head_hidden, outputs),
            )

    def forward(
        self,
        raw: torch.Tensor,
        roles: torch.Tensor,
        mask: torch.Tensor,
        query_roles: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        x_obs, r_hat = _zero_barrier(raw, roles, mask)
        q_hat = F.normalize(query_roles, dim=-1, eps=1e-8)
        seq = torch.cat((x_obs, r_hat), dim=-1).transpose(1, 2)  # (B, C+R, N)
        h = F.silu(self.conv1(seq))
        h = F.silu(self.conv2(h) + self.skip(seq))
        obs_w = (~mask).to(seq.dtype).unsqueeze(1)
        mean_pool = (h * obs_w).sum(dim=2) / obs_w.sum(dim=2).clamp_min(1.0)
        masked_h = h.masked_fill(mask.unsqueeze(1), -1e9)
        max_pool = masked_h.max(dim=2).values
        feat = torch.cat((mean_pool, max_pool, q_hat.flatten(1)), dim=-1)
        return self.head(feat), {"dense_mask_bypass": False}


def _estimate_self_attn_macs() -> int:
    in_dim = CONTENT_DIM + ROLE_DIM
    d, ff, n, q = ATTN_DIM, ATTN_FF, N_SLOTS, N_QUERIES
    return int(
        (n + q) * in_dim * d
        + n * 3 * d * d
        + 2 * n * n * d
        + n * d * d
        + n * 2 * d * ff
        + (q * d * d + n * 2 * d * d + 2 * q * n * d + q * d * d)
        + q * d * OUTPUTS
    )


def _estimate_mlp_macs() -> int:
    in_dim = N_SLOTS * (CONTENT_DIM + ROLE_DIM) + N_QUERIES * ROLE_DIM
    return int(in_dim * MLP_H1 + MLP_H1 * MLP_H2 + MLP_H2 * OUTPUTS)


def _estimate_cnn_macs() -> int:
    in_ch = CONTENT_DIM + ROLE_DIM
    return int(
        N_SLOTS * in_ch * CNN_CH * 3
        + N_SLOTS * CNN_CH * CNN_CH * 3
        + N_SLOTS * in_ch * CNN_CH
        + (2 * CNN_CH + N_QUERIES * ROLE_DIM) * CNN_HEAD
        + CNN_HEAD * OUTPUTS
    )


def _operator_cfg(model_name: str, seed: int) -> OperatorConfig:
    base = OperatorConfig(
        content_dim=CONTENT_DIM,
        role_dim=ROLE_DIM,
        rank=RANK,
        capsules=4,
        routing_iters=2,
        n_slots=N_SLOTS,
        n_queries=N_QUERIES,
        outputs=OUTPUTS,
        seed=seed,
        comp_seed=A05_COMP_SEED,
    )
    if model_name == "rf_full":
        return base
    if model_name == "rf_reduced":
        return base.with_(
            use_sfl=False,
            use_hr=True,
            use_crs=False,
            use_lc=False,
            use_alin=False,
            binding=True,
            residual_feedback=False,
        )
    if model_name == "rf_no_binding":
        return base.with_(binding=False)
    raise ValueError(f"not a relational operator model: {model_name!r}")


def build_model(model_name: str, seed: int) -> nn.Module:
    if model_name == "direct":
        return DirectSelectionBaseline(CONTENT_DIM, RANK, OUTPUTS, seed)
    if model_name in ("rf_full", "rf_reduced", "rf_no_binding"):
        return RoleFieldOperatorNet(_operator_cfg(model_name, seed))
    if model_name == "self_attn":
        return SelfAttentionBaseline(CONTENT_DIM, ROLE_DIM, OUTPUTS, seed=seed)
    if model_name == "mlp_matched":
        return MatchedMLPBaseline(CONTENT_DIM, ROLE_DIM, N_SLOTS, N_QUERIES, OUTPUTS, seed=seed)
    if model_name == "cnn_matched":
        return MatchedCNNBaseline(CONTENT_DIM, ROLE_DIM, N_QUERIES, OUTPUTS, seed=seed)
    raise ValueError(f"unknown model {model_name!r}")


def model_macs(model_name: str) -> int:
    if model_name == "direct":
        return estimate_direct_only_macs(CONTENT_DIM, RANK, OUTPUTS)
    if model_name in ("rf_full", "rf_reduced", "rf_no_binding"):
        return estimate_operator_net_macs(_operator_cfg(model_name, A05_MODEL_SEED))
    if model_name == "self_attn":
        return _estimate_self_attn_macs()
    if model_name == "mlp_matched":
        return _estimate_mlp_macs()
    if model_name == "cnn_matched":
        return _estimate_cnn_macs()
    raise ValueError(f"unknown model {model_name!r}")


# ---------------------------------------------------------------------------
# Benchmark data generators (consistent label definitions across splits)
# ---------------------------------------------------------------------------

def make_role_transport_data(
    n_samples: int,
    seed: int,
    *,
    split: str,
    noise_std: float = TRAIN_CONFIG["role_noise_std"],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Role-transport / role-reversal episodes with identical label rule across splits."""
    rng = np.random.default_rng(seed)
    raw = np.zeros((n_samples, N_SLOTS, CONTENT_DIM), dtype=np.float32)
    roles = np.zeros((n_samples, N_SLOTS, ROLE_DIM), dtype=np.float32)
    mask = np.zeros((n_samples, N_SLOTS), dtype=bool)
    q_roles = np.zeros((n_samples, N_QUERIES, ROLE_DIM), dtype=np.float32)
    labels = np.zeros(n_samples, dtype=np.int64)

    base_angles = np.linspace(0.0, 2.0 * np.pi, N_SLOTS, endpoint=False)
    for i in range(n_samples):
        if split in ("train", "id_static"):
            a_vec = np.zeros(ROLE_DIM, dtype=np.float64)
            b_vec = np.zeros(ROLE_DIM, dtype=np.float64)
            a_vec[0], b_vec[1] = 1.0, 1.0
            angles = base_angles.copy()
            m_idx = 0
        elif split == "role_swap":
            a_vec = np.zeros(ROLE_DIM, dtype=np.float64)
            b_vec = np.zeros(ROLE_DIM, dtype=np.float64)
            a_vec[1], b_vec[0] = 1.0, 1.0
            angles = base_angles[::-1].copy()
            m_idx = int(rng.integers(0, N_SLOTS))
        elif split == "role_rotated":
            q_mat = _random_orthogonal(rng, ROLE_DIM, det=1)
            a_vec, b_vec = q_mat[:, 0], q_mat[:, 1]
            ang_order = rng.permutation(N_SLOTS)
            angles = base_angles[ang_order] + rng.uniform(-0.18, 0.18, size=N_SLOTS)
            m_idx = int(rng.integers(0, N_SLOTS))
        else:
            raise ValueError(f"unknown role_transport split {split!r}")

        c_a = rng.standard_normal(CONTENT_DIM)
        c_b = rng.standard_normal(CONTENT_DIM)
        lbl = 1 if (c_a[0] * c_b[0] + 0.5 * c_a[1] > 0.0) else 0
        for s in range(N_SLOTS):
            r_s = math.cos(angles[s]) * a_vec + math.sin(angles[s]) * b_vec
            x_s = math.cos(angles[s]) * c_a + math.sin(angles[s]) * c_b
            x_s = x_s + noise_std * rng.standard_normal(CONTENT_DIM)
            roles[i, s] = r_s.astype(np.float32)
            raw[i, s] = x_s.astype(np.float32)
        q_roles[i, 0] = a_vec.astype(np.float32)
        q_roles[i, 1] = b_vec.astype(np.float32)
        labels[i] = lbl
        mask[i, m_idx] = True

    return (
        torch.from_numpy(raw),
        torch.from_numpy(roles),
        torch.from_numpy(mask),
        torch.from_numpy(q_roles),
        torch.from_numpy(labels),
    )


def make_order_dependent_data(
    n_samples: int,
    seed: int,
    *,
    reversed_order: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Antisymmetric directed lag-1 cross-product with uniform neutral roles."""
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((n_samples, N_SLOTS, CONTENT_DIM)).astype(np.float32)
    if reversed_order:
        raw = raw[:, ::-1, :].copy()
    area = np.sum(raw[:, :-1, 0] * raw[:, 1:, 1] - raw[:, :-1, 1] * raw[:, 1:, 0], axis=1)
    labels = (area > 0.0).astype(np.int64)
    neutral = np.full((ROLE_DIM,), 1.0 / math.sqrt(ROLE_DIM), dtype=np.float32)
    roles = np.broadcast_to(neutral, (n_samples, N_SLOTS, ROLE_DIM)).copy()
    q_roles = np.broadcast_to(neutral, (n_samples, N_QUERIES, ROLE_DIM)).copy()
    mask = np.zeros((n_samples, N_SLOTS), dtype=bool)
    return (
        torch.from_numpy(raw),
        torch.from_numpy(roles),
        torch.from_numpy(mask),
        torch.from_numpy(q_roles),
        torch.from_numpy(labels),
    )


def make_stat_sufficient_data(
    n_samples: int,
    seed: int,
    *,
    noise_std: float = TRAIN_CONFIG["stat_noise_std"],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mean-sufficient linear sign task with irrelevant random orthogonal roles."""
    rng = np.random.default_rng(seed)
    w = np.asarray(TRAIN_CONFIG["stat_weights"], dtype=np.float32)
    raw = np.zeros((n_samples, N_SLOTS, CONTENT_DIM), dtype=np.float32)
    roles = np.zeros((n_samples, N_SLOTS, ROLE_DIM), dtype=np.float32)
    q_roles = np.zeros((n_samples, N_QUERIES, ROLE_DIM), dtype=np.float32)
    mask = np.zeros((n_samples, N_SLOTS), dtype=bool)
    for i in range(n_samples):
        mu = rng.standard_normal(CONTENT_DIM).astype(np.float32)
        eps = rng.standard_normal((N_SLOTS, CONTENT_DIM)).astype(np.float32)
        raw[i] = mu + noise_std * eps
        q_mat = _random_orthogonal(rng, ROLE_DIM)
        roles[i] = q_mat.T.astype(np.float32)
        q_roles[i] = q_mat[:, :N_QUERIES].T.astype(np.float32)
    mean_x = raw.mean(axis=1)
    labels = ((mean_x @ w) > 0.0).astype(np.int64)
    return (
        torch.from_numpy(raw),
        torch.from_numpy(roles),
        torch.from_numpy(mask),
        torch.from_numpy(q_roles),
        torch.from_numpy(labels),
    )


def _task_datasets(task: str, seed: int) -> tuple[tuple[torch.Tensor, ...], dict[str, tuple[torch.Tensor, ...]]]:
    n_tr = TRAIN_CONFIG["n_train"]
    n_ev = TRAIN_CONFIG["n_eval"]
    if task == "role_transport":
        tr = make_role_transport_data(n_tr, seed + 1000, split="train")
        evals = {
            "id_static": make_role_transport_data(n_ev, seed + 2000, split="id_static"),
            "role_swap": make_role_transport_data(n_ev, seed + 3000, split="role_swap"),
            "role_rotated": make_role_transport_data(n_ev, seed + 4000, split="role_rotated"),
        }
        return tr, evals
    if task == "order_dependent":
        tr = make_order_dependent_data(n_tr, seed + 5000, reversed_order=False)
        evals = {
            "order_id": make_order_dependent_data(n_ev, seed + 6000, reversed_order=False),
            "order_reversed": make_order_dependent_data(n_ev, seed + 6000, reversed_order=True),
        }
        return tr, evals
    if task == "stat_sufficient":
        tr = make_stat_sufficient_data(n_tr, seed + 7000)
        evals = {
            "stat_id": make_stat_sufficient_data(n_ev, seed + 8000),
        }
        return tr, evals
    raise ValueError(f"unknown task {task!r}")


# ---------------------------------------------------------------------------
# Lock spec builder and verifier
# ---------------------------------------------------------------------------

def build_lock_spec() -> dict[str, Any]:
    seed_audit = verify_seed_disjointness()
    if not seed_audit["ok"]:
        raise RuntimeError(f"A05 seed collision detected: {seed_audit}")

    models_info: dict[str, Any] = {}
    rf_full_macs = model_macs("rf_full")
    for name in MODEL_ORDER:
        m = build_model(name, A05_MODEL_SEED)
        macs = model_macs(name)
        rel_err = (macs - rf_full_macs) / rf_full_macs
        if name == "direct":
            loss_desc = "cross_entropy(logits, labels)"
        elif name in ("rf_full", "rf_no_binding"):
            loss_desc = "cross_entropy(logits) + 0.25*cross_entropy(direct_logits) + hr_w*mse(decoded, raw)"
        elif name == "rf_reduced":
            loss_desc = "cross_entropy(logits) + hr_w*mse(decoded, raw)"
        else:
            loss_desc = "cross_entropy(logits, labels)"
        models_info[name] = {
            "params": int(count_params(m)),
            "macs_per_sample": int(macs),
            "macs_ratio_vs_rf_full": _r(macs / rf_full_macs, 4),
            "macs_rel_diff_vs_rf_full": _r(rel_err, 4),
            "loss_formula": loss_desc,
        }

    for matched in ("mlp_matched", "cnn_matched", "self_attn"):
        if abs(models_info[matched]["macs_rel_diff_vs_rf_full"]) > 0.05:
            raise RuntimeError(f"{matched} exceeds +/-5% MAC match: {models_info[matched]}")

    locked_core = {
        "schema_version": 1,
        "node": "A05",
        "version": "1.2.0.dev0",
        "default_policy": policies.DEFAULT,
        "default_style": policies.DEFAULT_STYLE,
        "dimensions": {
            "content_dim": CONTENT_DIM,
            "role_dim": ROLE_DIM,
            "rank": RANK,
            "n_slots": N_SLOTS,
            "n_queries": N_QUERIES,
            "outputs": OUTPUTS,
        },
        "matched_widths": {
            "mlp_h1": MLP_H1,
            "mlp_h2": MLP_H2,
            "cnn_channels": CNN_CH,
            "cnn_head_hidden": CNN_HEAD,
            "attn_dim": ATTN_DIM,
            "attn_heads": ATTN_HEADS,
            "attn_ff_dim": ATTN_FF,
        },
        "model_order": list(MODEL_ORDER),
        "models": models_info,
        "tasks": {k: list(v) for k, v in TASK_SPLITS.items()},
        "train_config": TRAIN_CONFIG,
        "cost_accounting": {
            "meter": "clipr_net.cost.EventMeter",
            "phases_non_nested": ["transfer_h2d", "train_retrain", "infer_eval", "transfer_d2h"],
            "sync_top_level_entry": True,
            "overlap_tol_ms": OVERLAP_TOL_MS,
            "amortization_formula": "retrain_cost_ms * 1000 / H + infer_us_per_sample",
            "horizon_grid": list(HORIZON_GRID),
            "ref_horizon": REF_HORIZON,
            "ref_cost_lambda_per_us": REF_COST_LAMBDA,
            "principle_8_separate_recon": True,
        },
        "seeds": {
            "audit_seed": A05_AUDIT_SEED,
            "eval_seeds": list(A05_SEEDS),
            "model_seed_anchor": A05_MODEL_SEED,
            "comp_seed": A05_COMP_SEED,
        },
        "seed_disjointness": seed_audit,
        "expected_csv_rows": int(len(A05_SEEDS) * len(MODEL_ORDER) * sum(len(v) for v in TASK_SPLITS.values()) * 2),
        "honest_reporting_policy": (
            "All 7 models and all 3 task families (including negative regimes where "
            "relational nets lose to direct, CNN, or MLP) are emitted verbatim."
        ),
    }
    return {
        **locked_core,
        "protocol_sha256": _canonical_sha256(locked_core),
    }


def verify_lock_file(lock_path: Path) -> dict[str, Any]:
    saved = json.loads(lock_path.read_text(encoding="utf-8"))
    saved_sha = saved.get("protocol_sha256")
    core = {k: v for k, v in saved.items() if k != "protocol_sha256"}
    if _canonical_sha256(core) != saved_sha:
        raise RuntimeError(f"architecture_lock.json hash mismatch at {lock_path}")
    live = build_lock_spec()
    if live["protocol_sha256"] != saved_sha:
        raise RuntimeError("live A05 configuration diverges from architecture_lock.json")
    return saved


# ---------------------------------------------------------------------------
# Zero-leakage audit for all 7 architectures
# ---------------------------------------------------------------------------

def audit_all_models_zero_leakage(seed: int = A05_AUDIT_SEED) -> dict[str, Any]:
    """Perturb raw[mask] by +1e5 and verify exact 0.0 forward and autograd leak."""
    raw, roles, mask, q_roles, _ = make_role_transport_data(16, seed, split="role_rotated")
    report: dict[str, Any] = {}
    all_ok = True
    for name in MODEL_ORDER:
        m = build_model(name, seed)
        m.eval()
        r0 = raw.clone().detach()
        r1 = r0.clone()
        r1[mask] += 1e5
        with torch.no_grad():
            y0, aux0 = m(r0, roles, mask, q_roles)
            y1, aux1 = m(r1, roles, mask, q_roles)
            fwd_diff = float((y1 - y0).abs().max().item())
            dec_diff = (
                float((aux1["decoded"] - aux0["decoded"]).abs().max().item())
                if "decoded" in aux0
                else 0.0
            )
            bypass = bool(aux0.get("alin_stats", {}).get("dense_mask_bypass", False)) or bool(
                aux0.get("dense_mask_bypass", False)
            )
        req = raw.clone().detach().requires_grad_(True)
        y_req, aux_req = m(req, roles, mask, q_roles)
        loss = y_req.sum() + (aux_req["decoded"].sum() if "decoded" in aux_req else 0.0)
        loss.backward()
        grad_leak = float(req.grad[mask].abs().max().item()) if req.grad is not None else 0.0
        ok = (fwd_diff == 0.0) and (dec_diff == 0.0) and (grad_leak == 0.0) and (not bypass)
        all_ok = all_ok and ok
        report[name] = {
            "fwd_diff_logits": fwd_diff,
            "fwd_diff_decoded": dec_diff,
            "autograd_grad_masked": grad_leak,
            "dense_mask_bypass": bypass,
            "ok": ok,
        }
    return {"all_ok": all_ok, "models": report}


# ---------------------------------------------------------------------------
# Determinism and metered CPU / CUDA execution
# ---------------------------------------------------------------------------

def _configure_device(device_kind: str) -> torch.device:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if device_kind == "cpu":
        if torch.cuda.is_available():
            raise RuntimeError("CPU run expects CUDA_VISIBLE_DEVICES='' so CUDA is invisible")
        return torch.device("cpu")
    if device_kind == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        cublas_cfg = os.environ.get("CUBLAS_WORKSPACE_CONFIG", "")
        if cublas_cfg not in (":4096:8", ":16:8"):
            raise RuntimeError(f"CUBLAS_WORKSPACE_CONFIG must be :4096:8 or :16:8, got {cublas_cfg!r}")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        return torch.device("cuda", 0)
    raise ValueError(f"unknown device_kind {device_kind!r}")


def _make_meter(device: torch.device) -> EventMeter:
    return EventMeter(device=None if device.type == "cpu" else device, sync_top_level_entry=True)


def _to_device(batch: tuple[torch.Tensor, ...], device: torch.device) -> tuple[torch.Tensor, ...]:
    return tuple(t.to(device) for t in batch)


def _run_one(
    device_kind: str,
    device: torch.device,
    task: str,
    model_name: str,
    seed: int,
    tr_cpu: tuple[torch.Tensor, ...],
    evals_cpu: dict[str, tuple[torch.Tensor, ...]],
) -> list[dict[str, Any]]:
    torch.manual_seed(seed)
    model = build_model(model_name, seed).to(device)
    params = count_params(model)
    macs = model_macs(model_name)

    epochs = int(TRAIN_CONFIG["epochs"])
    batch_size = int(TRAIN_CONFIG["batch_size"])
    lr = float(TRAIN_CONFIG["lr"])
    n_tr = int(tr_cpu[0].shape[0])
    n_ev = int(next(iter(evals_cpu.values()))[0].shape[0])
    warmup = int(TRAIN_CONFIG["infer_warmup_iters"])
    timed_iters = int(TRAIN_CONFIG["infer_timed_iters"])
    sfl_w = float(TRAIN_CONFIG["rf_full_sfl_weight"]) if model_name in ("rf_full", "rf_no_binding") else 0.0
    hr_w = (
        float(TRAIN_CONFIG["rf_hr_weight_role_transport"])
        if (task == "role_transport" and model_name in ("rf_full", "rf_reduced", "rf_no_binding"))
        else 0.0
    )

    # Pre-generate deterministic batch order on CPU for exact CPU/CUDA parity.
    g = torch.Generator(device="cpu")
    g.manual_seed(seed + 909)
    perms = [torch.randperm(n_tr, generator=g) for _ in range(epochs)]

    # Warm CUDA allocator/kernels lightly outside timing on first calls.
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    meter = _make_meter(device)
    with meter.phase("transfer_h2d", rows=n_tr + sum(v[0].shape[0] for v in evals_cpu.values()), kind="transfer_h2d"):
        tr_dev = _to_device(tr_cpu, device)
        evals_dev = {k: _to_device(v, device) for k, v in evals_cpu.items()}
        perms_dev = [p.to(device) for p in perms]

    raw_tr, roles_tr, mask_tr, q_tr, lbl_tr = tr_dev
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    with meter.phase("train_retrain", rows=epochs * n_tr, kind="compute"):
        for ep in range(epochs):
            perm = perms_dev[ep]
            for start in range(0, n_tr, batch_size):
                idx = perm[start : start + batch_size]
                opt.zero_grad()
                logits, aux = model(raw_tr[idx], roles_tr[idx], mask_tr[idx], q_tr[idx])
                loss = F.cross_entropy(logits, lbl_tr[idx])
                if sfl_w > 0.0 and "direct_logits" in aux:
                    loss = loss + sfl_w * F.cross_entropy(aux["direct_logits"], lbl_tr[idx])
                if hr_w > 0.0 and "decoded" in aux:
                    loss = loss + hr_w * F.mse_loss(aux["decoded"], raw_tr[idx])
                loss.backward()
                opt.step()

    model.eval()
    primary_split = TASK_SPLITS[task][0]
    p_raw, p_roles, p_mask, p_q, _ = evals_dev[primary_split]
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(p_raw, p_roles, p_mask, p_q)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    with meter.phase("infer_eval", rows=timed_iters * n_ev, kind="compute"):
        with torch.no_grad():
            for _ in range(timed_iters):
                last_logits, _ = model(p_raw, p_roles, p_mask, p_q)

    with meter.phase("transfer_d2h", rows=n_ev, kind="transfer_d2h"):
        _ = last_logits.argmax(dim=-1).cpu()

    summary = meter.summary()
    totals = meter.equal_compute_totals()
    sum_excl_wall = sum(r["excl_wall_ms"] for name, r in summary.items() if name != "entry_sync")
    overlap_diff = abs(totals["total_excl_wall_ms"] - sum_excl_wall)
    if overlap_diff > OVERLAP_TOL_MS:
        raise RuntimeError(f"EventMeter overlap double-count detected: {overlap_diff}")

    retrain_wall_ms = summary["train_retrain"]["excl_wall_ms"]
    retrain_gpu_ms = summary["train_retrain"]["excl_gpu_event_ms"]
    retrain_cpu_sub = summary["train_retrain"]["excl_cpu_submit_ms"]
    retrain_cpu_sync = summary["train_retrain"]["cpu_sync_ms"]
    infer_wall_us = summary["infer_eval"]["excl_wall_ms"] * 1000.0 / float(timed_iters * n_ev)
    infer_gpu_us = summary["infer_eval"]["excl_gpu_event_ms"] * 1000.0 / float(timed_iters * n_ev)
    h2d_gpu_ms = totals["transfer_h2d_gpu_ms"]
    d2h_gpu_ms = totals["transfer_d2h_gpu_ms"]

    # Evaluate accuracy and (separately, Principle 8) masked raw reconstruction.
    rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for split_name in TASK_SPLITS[task]:
            eraw, eroles, emask, eq, elbl = evals_dev[split_name]
            logits, aux = model(eraw, eroles, emask, eq)
            acc = float((logits.argmax(dim=-1) == elbl).to(torch.float32).mean().item())
            bypass = bool(aux.get("alin_stats", {}).get("dense_mask_bypass", False)) or bool(
                aux.get("dense_mask_bypass", False)
            )
            masked_r2_str = ""
            if task == "role_transport" and "decoded" in aux and emask.any():
                masked_r2_str = f"{_r(_r2_score(aux['decoded'][emask], eraw[emask]), 6):.6f}"

            row: dict[str, Any] = {
                "device": device_kind,
                "task": task,
                "eval_split": split_name,
                "model": model_name,
                "seed": int(seed),
                "params": int(params),
                "macs_per_sample": int(macs),
                "dense_mask_bypass": int(bypass),
                "task_acc": _r(acc, 6),
                "masked_r2": masked_r2_str,
                "retrain_wall_ms": _r(retrain_wall_ms, 4),
                "retrain_gpu_ms": _r(retrain_gpu_ms, 4),
                "retrain_cpu_submit_ms": _r(retrain_cpu_sub, 4),
                "retrain_cpu_sync_ms": _r(retrain_cpu_sync, 4),
                "infer_wall_us_per_sample": _r(infer_wall_us, 4),
                "infer_gpu_us_per_sample": _r(infer_gpu_us, 4),
                "h2d_gpu_ms": _r(h2d_gpu_ms, 4),
                "d2h_gpu_ms": _r(d2h_gpu_ms, 4),
                "total_excl_wall_ms": _r(totals["total_excl_wall_ms"], 4),
                "overlap_diff_ms": _r(overlap_diff, 8),
                "delta_acc_vs_direct": 0.0,
                "intervention_gain_vs_id": 0.0,
                "net_util_wall_h1024": 0.0,
                "net_util_gpu_h1024": 0.0,
            }
            for h in HORIZON_GRID:
                row[f"amort_wall_us_h{h}"] = _r(retrain_wall_ms * 1000.0 / h + infer_wall_us, 4)
                row[f"amort_gpu_us_h{h}"] = _r(retrain_gpu_ms * 1000.0 / h + infer_gpu_us, 4)
            rows.append(row)
    return rows


def _annotate_relative_metrics(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    idx_direct: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    idx_id: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    for row in rows:
        dev, task, split, model, seed = (
            row["device"],
            row["task"],
            row["eval_split"],
            row["model"],
            int(row["seed"]),
        )
        if model == "direct":
            idx_direct[(dev, task, split, seed)] = row
        if split == TASK_SPLITS[task][0]:
            idx_id[(dev, task, model, seed)] = row

    for row in rows:
        dev, task, split, model, seed = (
            row["device"],
            row["task"],
            row["eval_split"],
            row["model"],
            int(row["seed"]),
        )
        base = idx_direct[(dev, task, split, seed)]
        d_acc = float(row["task_acc"]) - float(base["task_acc"])
        row["delta_acc_vs_direct"] = _r(d_acc, 6)
        id_row = idx_id[(dev, task, model, seed)]
        row["intervention_gain_vs_id"] = _r(float(row["task_acc"]) - float(id_row["task_acc"]), 6)
        d_wall = float(row[f"amort_wall_us_h{REF_HORIZON}"]) - float(base[f"amort_wall_us_h{REF_HORIZON}"])
        d_gpu = float(row[f"amort_gpu_us_h{REF_HORIZON}"]) - float(base[f"amort_gpu_us_h{REF_HORIZON}"])
        row["net_util_wall_h1024"] = _r(d_acc - REF_COST_LAMBDA * d_wall, 6)
        row["net_util_gpu_h1024"] = _r(d_acc - REF_COST_LAMBDA * d_gpu, 6)

    rows.sort(key=lambda r: (r["device"], r["task"], r["eval_split"], r["model"], int(r["seed"])))
    return rows


def _write_csv(rows: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in CSV_FIELDS})


def _read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _summarize_csv(csv_path: Path) -> dict[str, Any]:
    rows = _read_csv(csv_path)
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for r in rows:
        key = (r["device"], r["task"], r["eval_split"], r["model"])
        groups.setdefault(key, []).append(r)

    summary: dict[str, Any] = {
        "row_count": len(rows),
        "csv_bytes": csv_path.stat().st_size,
        "dense_mask_bypass_any": any(int(r["dense_mask_bypass"]) != 0 for r in rows),
        "max_overlap_diff_ms": max(float(r["overlap_diff_ms"]) for r in rows),
        "cells": {},
        "pareto_h1024_wall": {},
        "breakeven_horizon_wall_vs_direct": {},
    }

    for dev in sorted({r["device"] for r in rows}):
        summary["cells"][dev] = {}
        summary["pareto_h1024_wall"][dev] = {}
        summary["breakeven_horizon_wall_vs_direct"][dev] = {}
        for task in TASKS:
            summary["cells"][dev][task] = {}
            summary["pareto_h1024_wall"][dev][task] = {}
            summary["breakeven_horizon_wall_vs_direct"][dev][task] = {}
            for split in TASK_SPLITS[task]:
                split_stats: dict[str, Any] = {}
                for model in MODEL_ORDER:
                    rs = groups.get((dev, task, split, model), [])
                    if not rs:
                        continue
                    accs = [float(x["task_acc"]) for x in rs]
                    r2s = [float(x["masked_r2"]) for x in rs if x["masked_r2"] != ""]
                    split_stats[model] = {
                        "acc_mean": _r(float(np.mean(accs)), 4),
                        "acc_std": _r(float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0, 4),
                        "masked_r2_mean": _r(float(np.mean(r2s)), 4) if r2s else None,
                        "retrain_wall_ms": _r(float(np.mean([float(x["retrain_wall_ms"]) for x in rs])), 2),
                        "retrain_gpu_ms": _r(float(np.mean([float(x["retrain_gpu_ms"]) for x in rs])), 2),
                        "infer_wall_us": _r(float(np.mean([float(x["infer_wall_us_per_sample"]) for x in rs])), 3),
                        "infer_gpu_us": _r(float(np.mean([float(x["infer_gpu_us_per_sample"]) for x in rs])), 3),
                        "amort_wall_us_h1024": _r(float(np.mean([float(x["amort_wall_us_h1024"]) for x in rs])), 2),
                        "amort_gpu_us_h1024": _r(float(np.mean([float(x["amort_gpu_us_h1024"]) for x in rs])), 2),
                        "delta_acc_vs_direct": _r(float(np.mean([float(x["delta_acc_vs_direct"]) for x in rs])), 4),
                        "net_util_wall_h1024": _r(float(np.mean([float(x["net_util_wall_h1024"]) for x in rs])), 4),
                    }
                summary["cells"][dev][task][split] = split_stats
                # Pareto frontier on (min amort_wall_us_h1024, max acc_mean).
                front = []
                for m_name, st in split_stats.items():
                    dominated = any(
                        (other_st["amort_wall_us_h1024"] <= st["amort_wall_us_h1024"])
                        and (other_st["acc_mean"] >= st["acc_mean"])
                        and (
                            other_st["amort_wall_us_h1024"] < st["amort_wall_us_h1024"]
                            or other_st["acc_mean"] > st["acc_mean"]
                        )
                        for other_name, other_st in split_stats.items()
                        if other_name != m_name
                    )
                    if not dominated:
                        front.append(m_name)
                summary["pareto_h1024_wall"][dev][task][split] = front
                # Break-even lifetime H* where delta_acc > REF_COST_LAMBDA * delta_amort_wall_us.
                base = split_stats["direct"]
                be: dict[str, Any] = {}
                for m_name, st in split_stats.items():
                    if m_name == "direct":
                        continue
                    d_acc = st["acc_mean"] - base["acc_mean"]
                    d_ret_us = (st["retrain_wall_ms"] - base["retrain_wall_ms"]) * 1000.0
                    d_inf_us = st["infer_wall_us"] - base["infer_wall_us"]
                    if d_acc <= 0.0:
                        be[m_name] = None
                    else:
                        budget_us = d_acc / REF_COST_LAMBDA - d_inf_us
                        if budget_us <= 0.0:
                            be[m_name] = "never"
                        elif d_ret_us <= 0.0:
                            be[m_name] = 1
                        else:
                            be[m_name] = int(math.ceil(d_ret_us / budget_us))
                summary["breakeven_horizon_wall_vs_direct"][dev][task][split] = be
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", action="store_true", help="Write deterministic architecture_lock.json")
    parser.add_argument("--lock-path", type=Path, default=DEFAULT_LOCK_OUT)
    parser.add_argument("--run", action="store_true", help="Execute locked CPU or CUDA benchmark")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_CSV_OUT)
    parser.add_argument("--merge", nargs="+", type=Path, help="Merge CPU and CUDA CSV files deterministically")
    parser.add_argument("--summarize", action="store_true", help="Print compact JSON summary of CSV")
    parser.add_argument("--csv-path", type=Path, default=DEFAULT_CSV_OUT)
    parser.add_argument("--leak-audit", action="store_true", help="Run zero-leakage audit across all 7 models")
    args = parser.parse_args()

    if args.lock:
        spec = build_lock_spec()
        args.lock_path.parent.mkdir(parents=True, exist_ok=True)
        args.lock_path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "locked": str(args.lock_path.relative_to(ROOT)) if args.lock_path.is_relative_to(ROOT) else str(args.lock_path),
                    "protocol_sha256": spec["protocol_sha256"],
                    "seed_disjoint_ok": spec["seed_disjointness"]["ok"],
                    "expected_csv_rows": spec["expected_csv_rows"],
                },
                sort_keys=True,
            )
        )
        return

    if args.leak_audit:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        print(json.dumps(audit_all_models_zero_leakage(), indent=2, sort_keys=True))
        return

    if args.merge:
        combined: list[dict[str, Any]] = []
        for p in args.merge:
            combined.extend(_read_csv(p))
        combined = _annotate_relative_metrics(combined)
        _write_csv(combined, args.out_csv)
        print(json.dumps({"merged_rows": len(combined), "bytes": args.out_csv.stat().st_size}, sort_keys=True))
        return

    if args.summarize:
        print(json.dumps(_summarize_csv(args.csv_path), indent=2, sort_keys=True))
        return

    if args.run:
        lock = verify_lock_file(args.lock_path)
        device = _configure_device(args.device)
        all_rows: list[dict[str, Any]] = []
        # Light GPU context warmup outside meter before loop.
        if device.type == "cuda":
            _tmp = torch.ones((16, 16), device=device)
            _ = (_tmp @ _tmp).sum().item()
            torch.cuda.synchronize(device)

        for task in TASKS:
            for seed in A05_SEEDS:
                tr_cpu, evals_cpu = _task_datasets(task, seed)
                for model_name in MODEL_ORDER:
                    all_rows.extend(
                        _run_one(args.device, device, task, model_name, seed, tr_cpu, evals_cpu)
                    )
        all_rows = _annotate_relative_metrics(all_rows)
        _write_csv(all_rows, args.out_csv)
        print(
            json.dumps(
                {
                    "device": args.device,
                    "protocol_sha256": lock["protocol_sha256"],
                    "rows": len(all_rows),
                    "bytes": args.out_csv.stat().st_size,
                    "python": platform.python_version(),
                    "torch": torch.__version__,
                },
                sort_keys=True,
            )
        )
        return

    parser.error("specify one of --lock, --run, --merge, --summarize, or --leak-audit")


if __name__ == "__main__":
    main()
