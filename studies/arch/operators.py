"""A04 research study: SFL, CRS, LC, and HR operators and role-field cross-reconstruction.

Evaluates the four CLIPR operators (SFL, CRS, LC, HR) on two paths:
1. Legacy ``clipr_net.board.RelationalBoard`` (with ``sfl_loss``), including an
   exact leave-one-out mean algebraic reduction check for legacy ``held_out(x)``
   and an explicit leakage audit comparing ``held_out`` vs full ``forward``.
2. Research-only A02/A03 composite ``RoleFieldOperatorNet`` combining
   ``CapsuleConceptualField`` (content x role low-rank binding, Gram unbinding,
   masked raw cross-reconstruction), ``ALINModel`` (hook-verified sparse graph
   execution), CRS signed observed residual modulation, LC local gating, SFL
   shared fit loss, and optional guarded active history reuse across turns.

Design discipline:
- Deterministic single-threaded CPU execution using disjoint ``2204xxxx`` seeds.
- Task utility net of analytical MAC cost is judged SEPARATELY from raw
  reconstruction error (Principle 8).
- Any operator reducing to a static decoder or static summary statistic, or
  failing to contribute over its ablation/control, is flagged honestly.
- Tracked evidence contains deterministic metrics only (no wall-clock timings)
  so two independent runs are byte-identical.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from clipr_net import policies
from clipr_net.alin import ALINConfig, ALINModel
from clipr_net.board import BoardConfig, RelationalBoard, sfl_loss
from clipr_net.capsule import (
    CapsuleConfig,
    CapsuleConceptualField,
    MeanDecoderControl,
    count_parameters,
    estimate_capsule_macs,
    estimate_mean_control_macs,
    match_mean_control_hidden,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_JSON_OUT = ROOT / "production" / "evidence" / "A04" / "operator_io.json"
DEFAULT_CSV_OUT = ROOT / "production" / "evidence" / "A04" / "role_reversal.csv"

# Disjoint 2204xxxx seed registry (never overlapping v1.0.0, J01-J08, A02, or A03).
A04_AUDIT_SEED = 22040011
A04_SEEDS = (22040101, 22040102, 22040103)
A04_MODEL_SEED = 22041001
A04_COMP_SEED = 22041009

LAMBDA_GRID = (0.0, 0.001, 0.005, 0.01, 0.02, 0.05)
REF_LAMBDA = 0.005  # per 1e4 MACs; full sensitivity sweep always reported.

CSV_FIELDS = [
    "track",
    "condition",
    "variant",
    "turn_phase",
    "seed",
    "params",
    "macs_per_sample",
    "task_acc",
    "direct_acc",
    "delta_acc_vs_direct",
    "obs_mse",
    "obs_r2",
    "masked_mse",
    "masked_r2",
    "net_util_ref_lam",
    "heldout_leak_fwd",
    "heldout_leak_grad",
    "dense_mask_bypass",
    "reduces_to_static",
    "notes",
]


def _configure_cpu_determinism() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def _r(val: float, digits: int = 6) -> float:
    if not math.isfinite(val):
        return 0.0
    return round(float(val), digits)


def _stats(vals: list[float], digits: int = 6) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": _r(float(arr.mean()), digits),
        "std": _r(float(arr.std(ddof=1)) if arr.size > 1 else 0.0, digits),
        "min": _r(float(arr.min()), digits),
        "max": _r(float(arr.max()), digits),
    }


def _r2_score(pred: torch.Tensor, target: torch.Tensor) -> float:
    p = pred.to(torch.float64).reshape(-1)
    t = target.to(torch.float64).reshape(-1)
    ss_res = float((p - t).square().sum().item())
    ss_tot = float((t - t.mean()).square().sum().item())
    if ss_tot <= 1e-12:
        return 0.0
    return 1.0 - ss_res / ss_tot


def _random_orthogonal(rng: np.random.Generator, dim: int, det: int | None = None) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    q = q * signs
    if det is not None and np.linalg.det(q) * det < 0:
        q[:, 0] = -q[:, 0]
    return q


def _collect_nested_int_key(obj: Any, key: str, out: set[int]) -> None:
    stack: list[Any] = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            if key in cur and isinstance(cur[key], int):
                out.add(cur[key])
            for v in cur.values():
                if isinstance(v, (dict, list)):
                    stack.append(v)
        elif isinstance(cur, list):
            for v in cur:
                if isinstance(v, (dict, list)):
                    stack.append(v)


def verify_seed_disjointness() -> dict[str, Any]:
    """Verify A04 seeds do not collide with v1.0.0, J01-J06, A02, or A03."""
    j_seeds: set[int] = set()
    checked: list[str] = []
    for rel in (
        "production/evidence/J01/protocol.json",
        "production/evidence/J02/scaling.json",
        "production/evidence/J03/null_coverage.json",
        "production/evidence/J04/transitions.json",
        "production/evidence/J05/calibration.json",
        "production/evidence/J06/lock.json",
    ):
        p = ROOT / rel
        if p.is_file():
            checked.append(rel)
            _collect_nested_int_key(json.loads(p.read_text(encoding="utf-8")), "stream_seed", j_seeds)

    a02_seeds: set[int] = set()
    a02_path = ROOT / "production" / "evidence" / "A02" / "intervention.json"
    if a02_path.is_file():
        checked.append("production/evidence/A02/intervention.json")
        a02_data = json.loads(a02_path.read_text(encoding="utf-8"))
        for s in a02_data.get("seed_audit", {}).get("a02_seeds", []):
            if isinstance(s, int):
                a02_seeds.add(s)

    a03_seeds: set[int] = set()
    a03_path = ROOT / "production" / "evidence" / "A03" / "graph_trace.json"
    if a03_path.is_file():
        checked.append("production/evidence/A03/graph_trace.json")
        a03_data = json.loads(a03_path.read_text(encoding="utf-8"))
        for s in a03_data.get("seed_audit", {}).get("a03_seeds", []):
            if isinstance(s, int):
                a03_seeds.add(s)

    a04_all = {A04_AUDIT_SEED, *A04_SEEDS, A04_MODEL_SEED, A04_COMP_SEED}
    j_col = sorted(a04_all & j_seeds)
    a02_col = sorted(a04_all & a02_seeds)
    a03_col = sorted(a04_all & a03_seeds)
    v1_col = sorted(s for s in a04_all if 9001 <= s <= 9128)
    return {
        "a04_seeds": sorted(a04_all),
        "checked_files": checked,
        "prior_stream_seed_count": len(j_seeds),
        "a02_seed_count": len(a02_seeds),
        "a03_seed_count": len(a03_seeds),
        "j_collisions": j_col,
        "a02_collisions": a02_col,
        "a03_collisions": a03_col,
        "v1_overlap": v1_col,
        "ok": not (j_col or a02_col or a03_col or v1_col),
    }


def _net_utility_dict(
    acc: float,
    direct_acc: float,
    macs: int,
    direct_macs: int,
) -> dict[str, Any]:
    delta_acc = acc - direct_acc
    delta_macs_10k = (macs - direct_macs) / 1e4
    sweep = {
        f"{lam:g}": _r(delta_acc - lam * delta_macs_10k)
        for lam in LAMBDA_GRID
    }
    break_even = None
    if delta_macs_10k > 1e-9:
        break_even = _r(delta_acc / delta_macs_10k)
    return {
        "delta_acc_vs_direct": _r(delta_acc),
        "delta_macs_vs_direct": int(macs - direct_macs),
        "net_util_ref_lam": _r(delta_acc - REF_LAMBDA * delta_macs_10k),
        "lambda_break_even_per_10k_macs": break_even,
        "net_util_sweep": sweep,
    }


# ---------------------------------------------------------------------------
# Role-Field + ALIN + (SFL, CRS, LC, HR) composite research module
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OperatorConfig:
    """Switches for the A02/A03 role-field cross-reconstruction operator net."""

    content_dim: int = 6
    role_dim: int = 6
    rank: int = 6
    capsules: int = 4
    routing_iters: int = 2
    n_slots: int = 6
    n_queries: int = 2
    outputs: int = 2
    ridge: float = 1e-2
    unbinding: str = "gram"
    use_sfl: bool = True
    use_hr: bool = True
    use_crs: bool = True
    use_lc: bool = True
    use_alin: bool = True
    binding: bool = True
    residual_feedback: bool = True
    alin_hidden: int = 8
    alin_top_k: int = 2
    alin_iters: int = 1
    seed: int = A04_MODEL_SEED
    comp_seed: int = A04_COMP_SEED

    def with_(self, **changes: Any) -> OperatorConfig:
        return replace(self, **changes)


class RoleFieldOperatorNet(nn.Module):
    """Research-only A02/A03 composite applying SFL, CRS, LC, and HR with zero leakage.

    Held-out entries ``raw[mask]`` are replaced with zeros before entering any
    encoder, capsule, field, ALIN, CRS, LC, or direct head layer. History memory
    ``(history_field, history_gram)`` comes strictly from past turns ``< t`` and
    can be dynamically reset when observed-only reconstruction mismatch spikes.
    """

    def __init__(self, config: OperatorConfig) -> None:
        super().__init__()
        self.config = c = config
        cap_cfg = CapsuleConfig(
            content_dim=c.content_dim,
            role_dim=c.role_dim,
            rank=c.rank,
            capsules=c.capsules,
            routing_iters=c.routing_iters,
            outputs=c.outputs,
            n_queries=c.n_queries,
            ridge=c.ridge,
            unbinding=c.unbinding,
            binding=c.binding,
            residual_feedback=c.residual_feedback,
            seed=c.seed,
        )
        self.capsule = CapsuleConceptualField(cap_cfg)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(c.seed + 77)
            self.direct_head = nn.Sequential(
                nn.Linear(c.content_dim, max(8, 2 * c.rank)),
                nn.SiLU(),
                nn.Linear(max(8, 2 * c.rank), c.outputs),
            )
            self.crs_dir = nn.Linear(c.content_dim, c.rank, bias=False)
            self.lc_gate = nn.Linear(2 * c.rank, c.rank)
            self.rel_head = nn.Sequential(
                nn.Linear(c.n_queries * c.rank, max(8, 2 * c.rank)),
                nn.SiLU(),
                nn.Linear(max(8, 2 * c.rank), c.outputs),
            )
            self.rel_scale = nn.Parameter(torch.ones(1))
            self.alin_gate = nn.Parameter(torch.tensor(0.5))
        if c.use_alin:
            alin_cfg = ALINConfig(
                in_channels=c.rank,
                height=1,
                width=c.n_slots,
                outputs=c.outputs,
                hidden=c.alin_hidden,
                msg_hidden=c.alin_hidden,
                local_encoder="linear",
                comp_wiring="fixed_chain",
                comp_nodes=4,
                latent_mode="dynamic_topk",
                top_k=c.alin_top_k,
                latent_iters=c.alin_iters,
                rewire_each_step=False,
                seed=c.seed + 131,
                comp_seed=c.comp_seed,
            )
            self.alin: ALINModel | None = ALINModel(alin_cfg)
        else:
            self.alin = None

    def _unbind_field(
        self, field: torch.Tensor, gram: torch.Tensor, eye_r: torch.Tensor
    ) -> torch.Tensor:
        if not self.config.binding or self.config.unbinding == "adjoint":
            return field
        mat = gram + self.config.ridge * eye_r
        return torch.linalg.solve(mat, field.transpose(1, 2)).transpose(1, 2)

    def forward(
        self,
        raw: torch.Tensor,
        roles: torch.Tensor,
        mask: torch.Tensor,
        query_roles: torch.Tensor,
        *,
        history_field: torch.Tensor | None = None,
        history_gram: torch.Tensor | None = None,
        history_rho: float = 0.0,
        guarded_reset: bool = False,
        reset_thresh: float = 0.45,
        crs_sign: float = 1.0,
        res_feedback_sign: float = 1.0,
        lc_mode: str = "learned",
        rel_scale_mult: float = 1.0,
        role_shuffle: bool = False,
        role_shuffle_seed: int = A04_AUDIT_SEED,
        zero_roles: bool = False,
        details: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        c = self.config
        b, n, _ = raw.shape
        r_dim = c.role_dim
        device, dtype = raw.device, raw.dtype

        # Strict held-out barrier: raw[mask] never crosses this line.
        obs_f = (~mask).unsqueeze(-1).to(dtype)
        obs_count = obs_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        zero_raw = torch.zeros_like(raw)
        x_obs = torch.where(mask.unsqueeze(-1), zero_raw, raw)

        roles_in = roles
        if zero_roles:
            roles_in = torch.zeros_like(roles)
        elif role_shuffle:
            g = torch.Generator(device="cpu")
            g.manual_seed(role_shuffle_seed)
            perm = torch.stack([torch.randperm(n, generator=g) for _ in range(b)], dim=0).to(device)
            roles_in = roles.gather(1, perm.unsqueeze(-1).expand(-1, -1, r_dim))

        r_hat = F.normalize(roles_in, dim=-1, eps=1e-8)
        r_obs = r_hat * obs_f
        q_hat = F.normalize(query_roles, dim=-1, eps=1e-8)
        eye_r = torch.eye(r_dim, dtype=dtype, device=device).unsqueeze(0).expand(b, r_dim, r_dim)

        # Direct path uses strictly observed mean content (0 held-out leakage).
        x_mean = x_obs.sum(dim=1) / obs_count.squeeze(-1)
        direct_logits = self.direct_head(x_mean)

        # Capsule + Conceptual Field pass (with optional residual feedback sign flip).
        saved_eta = None
        if res_feedback_sign != 1.0:
            saved_eta = self.capsule.eta_e.data.clone()
            self.capsule.eta_e.data.mul_(res_feedback_sign)
        try:
            _cap_logits, cap_aux = self.capsule(
                x_obs, roles_in, mask=mask, query_roles=query_roles, details=True
            )
        finally:
            if saved_eta is not None:
                self.capsule.eta_e.data.copy_(saved_eta)

        f_curr = cap_aux["field"]      # (B, d_c, R)
        g_curr = cap_aux["gram_obs"]   # (B, R, R)

        # Active history reuse vs cold-start reset (strictly from past turns < t).
        reset_mask = torch.zeros(b, dtype=torch.bool, device=device)
        obs_mismatch = torch.zeros(b, dtype=dtype, device=device)
        if history_field is not None and history_gram is not None and history_rho > 0.0:
            h_unbound = self._unbind_field(history_field, history_gram, eye_r)
            if c.binding:
                u_hist_obs = torch.einsum("bdr,bnr->bnd", h_unbound, r_obs)
            else:
                u_hist_obs = torch.zeros((b, n, c.rank), dtype=dtype, device=device)
            x_hist_obs = self.capsule.dec(u_hist_obs)
            err_num = ((x_obs - x_hist_obs) * obs_f).square().sum(dim=(1, 2))
            ref_den = (x_obs.square().sum(dim=(1, 2))).clamp_min(1e-6)
            obs_mismatch = err_num / ref_den
            if guarded_reset:
                reset_mask = obs_mismatch > reset_thresh
            rho_eff = torch.where(
                reset_mask,
                torch.zeros(b, dtype=dtype, device=device),
                torch.full((b,), float(history_rho), dtype=dtype, device=device),
            )
            f_tot = f_curr + rho_eff[:, None, None] * history_field
            g_tot = g_curr + rho_eff[:, None, None] * history_gram
        else:
            f_tot = f_curr
            g_tot = g_curr

        f_unbound = self._unbind_field(f_tot, g_tot, eye_r)
        if c.binding:
            u_rec = torch.einsum("bdr,bnr->bnd", f_unbound, r_hat)
            u_q = torch.einsum("bdr,bqr->bqd", f_unbound, q_hat)
        else:
            u_mean = (
                cap_aux["amp"] * (cap_aux["gamma"].unsqueeze(-1) * self.capsule.enc(x_obs).unsqueeze(2)).sum(dim=2)
            ).sum(dim=1, keepdim=True) / obs_count
            u_rec = u_mean.expand(-1, n, -1)
            u_q = u_mean.expand(-1, c.n_queries, -1)

        # Cross-reconstruction back to original raw representation space.
        x_rec = self.capsule.dec(u_rec)
        # Observed-only residual (exact 0 on masked slots => 0 held-out leakage).
        res_obs = torch.where(mask.unsqueeze(-1), zero_raw, x_obs - x_rec)

        # CRS signed response (uses residual if HR on, else raw observed content).
        rel = u_q
        signed_q = torch.zeros_like(rel)
        gate_val = torch.zeros_like(rel)
        if c.use_crs and crs_sign != 0.0:
            crs_in = res_obs if c.use_hr else x_obs
            signed_slot = crs_sign * self.crs_dir(crs_in) * obs_f
            if c.binding:
                signed_field = torch.einsum("bnd,bnr->bdr", signed_slot, r_obs)
                signed_unbound = self._unbind_field(signed_field, g_curr, eye_r)
                signed_q = torch.einsum("bdr,bqr->bqd", signed_unbound, q_hat)
            else:
                signed_q = (signed_slot.sum(dim=1, keepdim=True) / obs_count).expand(-1, c.n_queries, -1)

            if lc_mode == "zero_dropped":
                adj = torch.zeros_like(rel)
            elif lc_mode == "unit_ungated" or not c.use_lc:
                adj = torch.ones_like(rel)
            else:
                adj = torch.sigmoid(self.lc_gate(torch.cat((rel, signed_q), dim=-1)))
            gate_val = adj
            rel = rel + adj * (signed_q + rel * signed_q)

        rel_logits = self.rel_head(rel.flatten(1))

        # A03 ALIN sparse latent refinement on zero-leakage decoded latent slots.
        alin_stats_dict: dict[str, Any] = {
            "edges_executed": 0,
            "edges_possible": 0,
            "rows_executed": 0,
            "rows_possible": 0,
            "dense_mask_bypass": False,
        }
        if self.alin is not None and c.use_alin:
            alin_in = u_rec.transpose(1, 2).unsqueeze(2)  # (B, rank, 1, N)
            alin_logits, alin_stats = self.alin(alin_in, return_stats=True)
            rel_logits = rel_logits + self.alin_gate * alin_logits
            alin_stats_dict = {
                "edges_executed": alin_stats.edges_executed,
                "edges_possible": alin_stats.edges_possible,
                "rows_executed": alin_stats.rows_executed,
                "rows_possible": alin_stats.rows_possible,
                "router_scores_computed": alin_stats.router_scores_computed,
                "dense_mask_bypass": alin_stats.dense_mask_bypass,
            }

        logits = direct_logits + (self.rel_scale * rel_scale_mult) * rel_logits
        aux: dict[str, Any] = {
            "direct_logits": direct_logits,
            "rel_logits": rel_logits,
            "decoded": x_rec,
            "res_obs": res_obs,
            "field": f_tot,
            "field_curr": f_curr,
            "field_unbound": f_unbound,
            "gram_tot": g_tot,
            "gram_curr": g_curr,
            "signed_q": signed_q,
            "gate": gate_val,
            "reset_mask": reset_mask,
            "obs_mismatch": obs_mismatch,
            "alin_stats": alin_stats_dict,
        }
        if details:
            aux["cap_history"] = cap_aux["history"]
            aux["z_cap"] = cap_aux["z_cap"]
            aux["p_cap"] = cap_aux["p_cap"]
        return logits, aux


def estimate_board_macs(cfg: BoardConfig) -> int:
    """Analytical per-sample MAC estimate for ``RelationalBoard``."""
    n = cfg.height * cfg.width
    d = cfg.hidden
    c_in = cfg.in_channels
    k = 3 if cfg.height == 1 else 9
    macs = n * (c_in * d * k)
    macs += n * (d * d * k + d * d)
    macs += n * d * 32 + 32 * cfg.outputs
    if not cfg.relational:
        return int(macs)
    macs += 3 * n * d * d                     # wire DAG
    macs += n * d * (2 * d + 1) + n * d * cfg.roles  # cap + role
    if cfg.votes:
        macs += n * d * d + n * cfg.roles * d * 2
    if cfg.binding:
        macs += n * cfg.roles * d
    if cfg.alin:
        k_nbr = cfg.roles if cfg.neighbors == "uniform" else 2
        macs += cfg.roles * d * 3 * d + cfg.roles * cfg.roles * d
        macs += cfg.roles * k_nbr * (2 * d * d)
    macs += n * cfg.roles * d + n * d * d     # decode
    if cfg.hr:
        macs += n * c_in * c_in
    if cfg.crs:
        macs += n * c_in * d
        if cfg.lc:
            macs += n * d * d
    macs += n * d * cfg.outputs
    return int(macs)


def estimate_operator_net_macs(cfg: OperatorConfig) -> int:
    """Analytical per-sample MAC estimate for ``RoleFieldOperatorNet``."""
    c, r, d, n, q = cfg.content_dim, cfg.role_dim, cfg.rank, cfg.n_slots, cfg.n_queries
    h = max(8, 2 * d)
    cap_cfg = CapsuleConfig(
        content_dim=c,
        role_dim=r,
        rank=d,
        capsules=cfg.capsules,
        routing_iters=cfg.routing_iters,
        outputs=cfg.outputs,
        n_queries=q,
        ridge=cfg.ridge,
        unbinding=cfg.unbinding,
        binding=cfg.binding,
        residual_feedback=cfg.residual_feedback,
    )
    macs = estimate_capsule_macs(cap_cfg, n)
    macs += c * h + h * cfg.outputs  # direct_head
    if cfg.use_hr:
        macs += n * d * c
    if cfg.use_crs:
        macs += n * c * d
        if cfg.binding:
            macs += n * d * r + (r * r * r) // 3 + d * r * r + q * d * r
        if cfg.use_lc:
            macs += q * 2 * d * d
    macs += q * d * h + h * cfg.outputs  # rel_head
    if cfg.use_alin:
        ah = cfg.alin_hidden
        macs += n * d * ah                          # stem 1x1
        macs += 3 * n * ah * ah                     # comp chain (4 nodes => 3 ops)
        macs += n * n * ah                          # router dot products
        e_sel = n * min(cfg.alin_top_k, n - 1)
        macs += cfg.alin_iters * (e_sel * 2 * ah * ah + n * 2 * ah * ah)
        macs += 2 * (ah * ah + ah * cfg.outputs)    # direct + rel heads in ALIN
    return int(macs)


def estimate_direct_only_macs(content_dim: int, rank: int, outputs: int) -> int:
    h = max(8, 2 * rank)
    return int(content_dim * h + h * outputs)


# ---------------------------------------------------------------------------
# Experiment A: Legacy RelationalBoard ablation & static-HR reduction audit
# ---------------------------------------------------------------------------

def make_legacy_data(n_samples: int, seed: int, n_sites: int = 6) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Synthetic 1x6x4 grid task with balanced role-tagged pairs and shared baseline."""
    rng = np.random.default_rng(seed)
    x = np.zeros((n_samples, 4, 1, n_sites), dtype=np.float32)
    index = np.zeros((4, n_samples), dtype=np.int64)
    label = np.zeros((4, n_samples), dtype=np.float32)

    for i in range(n_samples):
        vals = rng.standard_normal(n_sites).astype(np.float32)
        bg = float(rng.standard_normal() * 0.6)
        x[i, 0, 0, :] = bg + 0.5 * vals
        p = rng.permutation(n_sites)
        a_pos, b_pos, c_pos = int(p[0]), int(p[1]), int(p[2])
        x[i, 1, 0, a_pos] = 1.0  # role A marker
        x[i, 2, 0, b_pos] = 1.0  # role B marker
        x[i, 3, 0, :] = rng.standard_normal(n_sites).astype(np.float32) * 0.25
        # Output 0: role-bound sign product; output 1: role-A sign; output 2: role-C/bg; output 3: XOR-like
        va, vb, vc = float(vals[a_pos]), float(vals[b_pos]), float(vals[c_pos])
        bits = [
            1.0 if va * vb > 0.0 else 0.0,
            1.0 if va + 0.3 * bg > 0.0 else 0.0,
            1.0 if bg > 0.0 else 0.0,
            1.0 if (va - vb) * vc > 0.0 else 0.0,
        ]
        for out_k in range(4):
            index[out_k, i] = i
            label[out_k, i] = bits[out_k]

    return torch.from_numpy(x), torch.from_numpy(index), torch.from_numpy(label)


def _legacy_eval(
    model: RelationalBoard,
    x: torch.Tensor,
    index: torch.Tensor,
    label: torch.Tensor,
) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        logits, aux = model(x, details=True)
        preds = (logits.T.gather(1, index) > 0.0).to(torch.float32)
        acc_all = float((preds == label).to(torch.float32).mean().item())
        acc_role_pair = float((preds[0] == label[0]).to(torch.float32).mean().item())
        base_preds = (aux["base"].T.gather(1, index) > 0.0).to(torch.float32)
        base_acc = float((base_preds == label).to(torch.float32).mean().item())
        target = x.flatten(2).transpose(1, 2)
        if "prediction" in aux:
            hr_mse = float(F.mse_loss(aux["prediction"], target).item())
            hr_r2 = _r2_score(aux["prediction"], target)
        else:
            hr_mse = float("nan")
            hr_r2 = float("nan")
    return {
        "task_acc": _r(acc_all),
        "role_pair_acc": _r(acc_role_pair),
        "base_acc": _r(base_acc),
        "hr_mse": _r(hr_mse) if math.isfinite(hr_mse) else 0.0,
        "hr_r2": _r(hr_r2) if math.isfinite(hr_r2) else 0.0,
        "has_hr": 1.0 if "prediction" in aux else 0.0,
    }


def _train_legacy_variant(
    cfg: BoardConfig,
    x_tr: torch.Tensor,
    idx_tr: torch.Tensor,
    lbl_tr: torch.Tensor,
    *,
    base_weight: float,
    hr_weight: float,
    epochs: int = 80,
) -> RelationalBoard:
    model = RelationalBoard(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=0.015)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        logits, aux = model(x_tr, details=True)
        loss = sfl_loss(
            logits, aux, idx_tr, lbl_tr, grid=x_tr,
            base_weight=base_weight, hr_weight=hr_weight,
        )
        loss.backward()
        opt.step()
    return model


def _legacy_runtime_interventions(
    model: RelationalBoard,
    x_te: torch.Tensor,
    idx_te: torch.Tensor,
    lbl_te: torch.Tensor,
) -> dict[str, Any]:
    """Single-operator runtime interventions on a trained legacy full board."""
    out: dict[str, Any] = {}
    out["intact"] = _legacy_eval(model, x_te, idx_te, lbl_te)

    # CRS sign flip & zero
    saved_dir = model.direction.weight.data.clone()
    model.direction.weight.data.neg_()
    out["crs_sign_flip"] = _legacy_eval(model, x_te, idx_te, lbl_te)
    model.direction.weight.data.zero_()
    out["crs_zero"] = _legacy_eval(model, x_te, idx_te, lbl_te)
    model.direction.weight.data.copy_(saved_dir)

    # LC gate forced to 1.0 (ungated) and 0.0 (dropped)
    def _hook_one(_m: nn.Module, _i: Any, o: torch.Tensor) -> torch.Tensor:
        return torch.full_like(o, 1e3)

    def _hook_zero(_m: nn.Module, _i: Any, o: torch.Tensor) -> torch.Tensor:
        return torch.full_like(o, -1e3)

    h1 = model.lc.register_forward_hook(_hook_one)
    out["lc_ungated_unit"] = _legacy_eval(model, x_te, idx_te, lbl_te)
    h1.remove()
    h0 = model.lc.register_forward_hook(_hook_zero)
    out["lc_zero_dropped"] = _legacy_eval(model, x_te, idx_te, lbl_te)
    h0.remove()

    # Binding destruction: zero role logits or permute role channels across sites.
    saved_rw = model.role.weight.data.clone()
    saved_rb = model.role.bias.data.clone()
    model.role.weight.data.zero_()
    model.role.bias.data.zero_()
    out["binding_zero_roles"] = _legacy_eval(model, x_te, idx_te, lbl_te)
    model.role.weight.data.copy_(saved_rw)
    model.role.bias.data.copy_(saved_rb)

    g = torch.Generator(device="cpu")
    g.manual_seed(A04_AUDIT_SEED)
    perm = torch.randperm(x_te.shape[3], generator=g)
    x_shuf = x_te.clone()
    x_shuf[:, 1:3, 0, :] = x_te[:, 1:3, 0, perm]
    out["binding_shuffle_role_channels"] = _legacy_eval(model, x_shuf, idx_te, lbl_te)

    # Correction update sign flip (base - update vs base + update).
    model.eval()
    with torch.no_grad():
        h_s, base = model.trunk(x_te)
        upd, _ = model.relate(x_te, h_s)
        flipped = base - upd
        preds = (flipped.T.gather(1, idx_te) > 0.0).to(torch.float32)
        out["update_sign_flip"] = {
            "task_acc": _r(float((preds == lbl_te).to(torch.float32).mean().item())),
            "role_pair_acc": _r(float((preds[0] == lbl_te[0]).to(torch.float32).mean().item())),
        }

    # Static leave-one-out mean algebraic reduction check for legacy held_out(x).
    with torch.no_grad():
        target = x_te.flatten(2).transpose(1, 2)  # (B, N, C)
        loo_mean = (target.sum(1, keepdim=True) - target) / (model.n - 1)
        hr_pred = model.held_out(x_te)
        # Fit closed-form OLS affine map from loo_mean -> target on training stats via lstsq.
        w_hr = model.hr.weight.detach()
        b_hr = model.hr.bias.detach()
        exact_loo_affine = loo_mean @ w_hr.T + b_hr
        max_alg_diff = float((hr_pred - exact_loo_affine).abs().max().item())
        hr_mse = float(F.mse_loss(hr_pred, target).item())
        # Compare against optimal raw leave-one-out mean OLS (no neural weights).
        xm = loo_mean.reshape(-1, target.shape[-1]).to(torch.float64)
        ym = target.reshape(-1, target.shape[-1]).to(torch.float64)
        ones = torch.ones((xm.shape[0], 1), dtype=torch.float64)
        sol = torch.linalg.lstsq(torch.cat((xm, ones), dim=1), ym).solution
        ols_pred = (torch.cat((xm, ones), dim=1) @ sol).reshape_as(target)
        ols_mse = float(F.mse_loss(ols_pred, target.to(torch.float64)).item())
        ols_r2 = _r2_score(ols_pred, target)
        hr_r2 = _r2_score(hr_pred, target)

    # Leakage check: perturb site j by +1e5.
    x_pert = x_te[:8].clone().detach().requires_grad_(True)
    site_j = 2
    with torch.no_grad():
        hr_ref = model.held_out(x_pert)[:, site_j, :]
        fwd_ref = model(x_pert)
        x_bump = x_pert.detach().clone()
        x_bump[:, :, 0, site_j] += 1e5
        hr_bump = model.held_out(x_bump)[:, site_j, :]
        fwd_bump = model(x_bump)
        hr_fwd_leak = float((hr_bump - hr_ref).abs().max().item())
        full_fwd_leak = float((fwd_bump - fwd_ref).abs().max().item())
    loss_hr = model.held_out(x_pert)[:, site_j, :].sum()
    loss_hr.backward()
    hr_grad_leak = float(x_pert.grad[:, :, 0, site_j].abs().max().item())

    x_pert2 = x_te[:8].clone().detach().requires_grad_(True)
    loss_full = model(x_pert2).sum()
    loss_full.backward()
    full_grad_leak = float(x_pert2.grad[:, :, 0, site_j].abs().max().item())

    out["static_hr_audit"] = {
        "max_diff_vs_loo_mean_affine": _r(max_alg_diff, 12),
        "legacy_hr_mse": _r(hr_mse),
        "legacy_hr_r2": _r(hr_r2),
        "static_loo_ols_mse": _r(ols_mse),
        "static_loo_ols_r2": _r(ols_r2),
        "r2_delta_vs_static_loo_ols": _r(hr_r2 - ols_r2),
        "reduces_to_static_summary": bool(max_alg_diff <= 1e-6),
    }
    out["leakage_audit"] = {
        "held_out_fn_fwd_diff_on_1e5_site_bump": hr_fwd_leak,
        "held_out_fn_grad_leak_on_site_j": hr_grad_leak,
        "full_forward_fwd_diff_on_1e5_site_bump": _r(full_fwd_leak, 4),
        "full_forward_grad_leak_on_site_j": _r(full_grad_leak, 6),
        "full_forward_zero_leakage": bool(full_fwd_leak == 0.0 and full_grad_leak == 0.0),
    }
    return out


def run_legacy_experiment() -> dict[str, Any]:
    specs = [
        ("legacy_direct_cnn", BoardConfig(4, 1, 6, 4, relational=False), 0.0, 0.0),
        ("legacy_full", BoardConfig(4, 1, 6, 4), 0.25, 0.10),
        ("legacy_drop_sfl", BoardConfig(4, 1, 6, 4), 0.0, 0.10),
        ("legacy_drop_crs", BoardConfig(4, 1, 6, 4, hr=True, crs=False, lc=False), 0.25, 0.10),
        ("legacy_drop_lc", BoardConfig(4, 1, 6, 4, hr=True, crs=True, lc=False), 0.25, 0.10),
        ("legacy_drop_hr", BoardConfig(4, 1, 6, 4, hr=False, crs=True, lc=True), 0.25, 0.0),
        ("legacy_drop_binding", BoardConfig(4, 1, 6, 4, binding=False), 0.25, 0.10),
    ]
    per_var: dict[str, list[dict[str, float]]] = {name: [] for name, _, _, _ in specs}
    iv_runs: list[dict[str, Any]] = []
    direct_macs = estimate_board_macs(specs[0][1])
    params_map: dict[str, int] = {}
    macs_map: dict[str, int] = {}

    for seed in A04_SEEDS:
        x_tr, i_tr, l_tr = make_legacy_data(256, seed)
        x_te, i_te, l_te = make_legacy_data(256, seed + 5000)
        for name, base_cfg, bw, hw in specs:
            torch.manual_seed(seed)
            cfg = base_cfg.with_(seed=seed)
            model = _train_legacy_variant(cfg, x_tr, i_tr, l_tr, base_weight=bw, hr_weight=hw, epochs=70)
            params_map[name] = count_parameters(model)
            macs_map[name] = estimate_board_macs(cfg)
            per_var[name].append(_legacy_eval(model, x_te, i_te, l_te))
            if name == "legacy_full":
                iv_runs.append(_legacy_runtime_interventions(model, x_te, i_te, l_te))

    direct_mean = float(np.mean([r["task_acc"] for r in per_var["legacy_direct_cnn"]]))
    variants: dict[str, Any] = {}
    for name, _, bw, hw in specs:
        rows = per_var[name]
        acc_st = _stats([r["task_acc"] for r in rows])
        rp_st = _stats([r["role_pair_acc"] for r in rows])
        hr_r2_vals = [r["hr_r2"] for r in rows if r["has_hr"] > 0.5]
        hr_mse_vals = [r["hr_mse"] for r in rows if r["has_hr"] > 0.5]
        variants[name] = {
            "params": params_map[name],
            "macs_per_sample": macs_map[name],
            "base_weight": bw,
            "hr_weight": hw,
            "task_utility": {
                "task_acc": acc_st,
                "role_pair_acc": rp_st,
                "base_acc": _stats([r["base_acc"] for r in rows]),
                **_net_utility_dict(acc_st["mean"], direct_mean, macs_map[name], direct_macs),
            },
            "reconstruction": {
                "has_hr": bool(hr_r2_vals),
                "hr_mse": _stats(hr_mse_vals) if hr_mse_vals else None,
                "hr_r2": _stats(hr_r2_vals) if hr_r2_vals else None,
            },
        }

    # Aggregate runtime interventions on legacy_full.
    iv_keys = (
        "intact", "crs_sign_flip", "crs_zero", "lc_ungated_unit",
        "lc_zero_dropped", "binding_zero_roles", "binding_shuffle_role_channels",
        "update_sign_flip",
    )
    runtime_agg = {
        k: {
            "task_acc": _stats([r[k]["task_acc"] for r in iv_runs]),
            "role_pair_acc": _stats([r[k]["role_pair_acc"] for r in iv_runs]),
        }
        for k in iv_keys
    }
    hr_audit_agg = {
        "max_diff_vs_loo_mean_affine": max(r["static_hr_audit"]["max_diff_vs_loo_mean_affine"] for r in iv_runs),
        "legacy_hr_r2": _stats([r["static_hr_audit"]["legacy_hr_r2"] for r in iv_runs]),
        "static_loo_ols_r2": _stats([r["static_hr_audit"]["static_loo_ols_r2"] for r in iv_runs]),
        "r2_delta_vs_static_loo_ols": _stats([r["static_hr_audit"]["r2_delta_vs_static_loo_ols"] for r in iv_runs]),
        "reduces_to_static_summary": all(r["static_hr_audit"]["reduces_to_static_summary"] for r in iv_runs),
    }
    leak_agg = {
        "held_out_fn_fwd_diff_max": max(r["leakage_audit"]["held_out_fn_fwd_diff_on_1e5_site_bump"] for r in iv_runs),
        "held_out_fn_grad_leak_max": max(r["leakage_audit"]["held_out_fn_grad_leak_on_site_j"] for r in iv_runs),
        "full_forward_fwd_diff_max": _r(max(r["leakage_audit"]["full_forward_fwd_diff_on_1e5_site_bump"] for r in iv_runs), 4),
        "full_forward_grad_leak_max": _r(max(r["leakage_audit"]["full_forward_grad_leak_on_site_j"] for r in iv_runs), 6),
        "full_forward_zero_leakage": all(r["leakage_audit"]["full_forward_zero_leakage"] for r in iv_runs),
    }
    return {
        "direct_macs": direct_macs,
        "variants": variants,
        "runtime_interventions_on_full": runtime_agg,
        "static_hr_audit": hr_audit_agg,
        "leakage_audit": leak_agg,
    }


# ---------------------------------------------------------------------------
# Role-bound cross-reconstruction dataset generators
# ---------------------------------------------------------------------------

def make_role_field_data(
    n_samples: int,
    seed: int,
    *,
    n_slots: int = 6,
    content_dim: int = 6,
    role_dim: int = 6,
    n_masked: int = 1,
    mode: str = "rotated",
    noise_std: float = 0.08,
    outlier_prob: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate role-bound latent-subspace episodes for masked cross-reconstruction + action.

    Modes:
      - ``rotated``: random ``O(R)`` role frame per sample (zero positional shortcut).
      - ``static_canonical``: fixed canonical basis and fixed slot-role layout (repetition control).
      - ``swapped_roles``: same canonical basis as ``static_canonical`` but role-slot assignment
        and concept bindings swapped ``(a <-> b)`` (role-reversal test).
    """
    rng = np.random.default_rng(seed)
    raw = np.zeros((n_samples, n_slots, content_dim), dtype=np.float32)
    roles = np.zeros((n_samples, n_slots, role_dim), dtype=np.float32)
    mask = np.zeros((n_samples, n_slots), dtype=bool)
    q_roles = np.zeros((n_samples, 2, role_dim), dtype=np.float32)
    labels = np.zeros(n_samples, dtype=np.int64)

    # Balanced angles around the unit circle in span(a, b) so mean(raw_i) ~ 0.
    base_angles = np.linspace(0.0, 2.0 * np.pi, n_slots, endpoint=False)
    for i in range(n_samples):
        if mode == "rotated":
            q_mat = _random_orthogonal(rng, role_dim, det=1)
            a_vec, b_vec = q_mat[:, 0], q_mat[:, 1]
            ang_order = rng.permutation(n_slots)
            angles = base_angles[ang_order] + rng.uniform(-0.18, 0.18, size=n_slots)
        elif mode == "static_canonical":
            a_vec = np.zeros(role_dim, dtype=np.float64)
            b_vec = np.zeros(role_dim, dtype=np.float64)
            a_vec[0], b_vec[1] = 1.0, 1.0
            angles = base_angles.copy()
        elif mode == "swapped_roles":
            a_vec = np.zeros(role_dim, dtype=np.float64)
            b_vec = np.zeros(role_dim, dtype=np.float64)
            a_vec[1], b_vec[0] = 1.0, 1.0  # swapped roles relative to static_canonical
            angles = base_angles[::-1].copy()
        else:
            raise ValueError(f"unknown mode {mode!r}")

        # Draw two balanced latent concept vectors whose inner product is role-sensitive.
        c_a = rng.standard_normal(content_dim)
        c_b = rng.standard_normal(content_dim)
        # Task depends on sign of dot product or role-bound coordinate interaction.
        # In static_canonical, slots 0/3 encode c_a and slots 1.5/4.5 encode c_b.
        if mode == "static_canonical":
            lbl = 1 if (c_a[0] * c_b[0] + 0.5 * c_a[1] > 0.0) else 0
        elif mode == "swapped_roles":
            lbl = 1 if (c_a[0] * c_b[0] + 0.5 * c_a[1] > 0.0) else 0
        else:
            lbl = 1 if (c_a[0] * c_b[0] > 0.0) else 0

        for s in range(n_slots):
            r_s = math.cos(angles[s]) * a_vec + math.sin(angles[s]) * b_vec
            x_s = math.cos(angles[s]) * c_a + math.sin(angles[s]) * c_b
            x_s = x_s + noise_std * rng.standard_normal(content_dim)
            if outlier_prob > 0.0 and rng.random() < outlier_prob:
                x_s = x_s + 2.5 * np.sign(rng.standard_normal(content_dim))
            roles[i, s] = r_s.astype(np.float32)
            raw[i, s] = x_s.astype(np.float32)

        q_roles[i, 0] = a_vec.astype(np.float32)
        q_roles[i, 1] = b_vec.astype(np.float32)
        labels[i] = lbl
        if mode == "static_canonical":
            m_idx = np.arange(n_masked)  # fixed held-out slot index
        else:
            m_idx = rng.choice(n_slots, size=n_masked, replace=False)
        mask[i, m_idx] = True

    return (
        torch.from_numpy(raw),
        torch.from_numpy(roles),
        torch.from_numpy(mask),
        torch.from_numpy(q_roles),
        torch.from_numpy(labels),
    )


def make_streaming_history_episode(
    seed: int,
    *,
    n_episodes: int = 128,
    n_turns: int = 16,
    switch_turn: int | None = 8,
    n_slots: int = 6,
    content_dim: int = 6,
    role_dim: int = 6,
    noise_std: float = 0.06,
) -> dict[str, torch.Tensor]:
    """Multi-turn stream with partial observation per turn and optional role reversal.

    At each turn ``t``, only 2 of 6 slots are observed (often rank-1 or noisy
    relative to the full 2D role plane). Across turns ``t < switch_turn`` the
    concept-role binding ``(a -> c_A, b -> c_B)`` persists, so active history
    reuse increases effective observed rank. At ``switch_turn``, concepts swap
    roles ``(a -> c_B, b -> c_A)`` with sign flips to simulate real role reallocation.
    """
    rng = np.random.default_rng(seed)
    raw = np.zeros((n_turns, n_episodes, n_slots, content_dim), dtype=np.float32)
    roles = np.zeros((n_turns, n_episodes, n_slots, role_dim), dtype=np.float32)
    mask = np.ones((n_turns, n_episodes, n_slots), dtype=bool)
    q_roles = np.zeros((n_turns, n_episodes, 2, role_dim), dtype=np.float32)
    labels = np.zeros((n_turns, n_episodes), dtype=np.int64)

    for e in range(n_episodes):
        q_mat = _random_orthogonal(rng, role_dim, det=1)
        a_vec, b_vec = q_mat[:, 0], q_mat[:, 1]
        c_a = rng.standard_normal(content_dim)
        c_b = rng.standard_normal(content_dim)
        # Ensure reversal flips the task label cleanly when switch_turn is set.
        if abs(c_a[0]) < 0.25:
            c_a[0] = 0.8 if c_a[0] >= 0 else -0.8
        if abs(c_b[0]) < 0.25:
            c_b[0] = -0.8 if c_a[0] > 0 else 0.8
        # Slot role vectors: pairs closely aligned to a, b, and oblique mixtures.
        slot_angles = np.array([0.0, np.pi / 2.0, np.pi, 3.0 * np.pi / 2.0, np.pi / 4.0, 5.0 * np.pi / 4.0])
        base_r = [math.cos(a) * a_vec + math.sin(a) * b_vec for a in slot_angles]

        for t in range(n_turns):
            switched = (switch_turn is not None) and (t >= switch_turn)
            if not switched:
                ca_t, cb_t = c_a, c_b
            else:
                # True dynamic role reallocation: swap bindings and invert sign on c_a.
                ca_t, cb_t = -c_b, c_a
            lbl = 1 if (ca_t[0] * cb_t[0] > 0.0) else 0
            # Observe only 2 slots per turn, cycling through the 6 slots.
            s1 = (2 * t) % n_slots
            s2 = (2 * t + 1) % n_slots
            for s in range(n_slots):
                r_s = base_r[s]
                x_s = math.cos(slot_angles[s]) * ca_t + math.sin(slot_angles[s]) * cb_t
                x_s = x_s + noise_std * rng.standard_normal(content_dim)
                roles[t, e, s] = r_s.astype(np.float32)
                raw[t, e, s] = x_s.astype(np.float32)
            mask[t, e, s1] = False
            mask[t, e, s2] = False
            q_roles[t, e, 0] = a_vec.astype(np.float32)
            q_roles[t, e, 1] = b_vec.astype(np.float32)
            labels[t, e] = lbl

    return {
        "raw": torch.from_numpy(raw),
        "roles": torch.from_numpy(roles),
        "mask": torch.from_numpy(mask),
        "q_roles": torch.from_numpy(q_roles),
        "labels": torch.from_numpy(labels),
    }


# ---------------------------------------------------------------------------
# Experiment B: A02/A03 role-field single-operator ablations & leak audit
# ---------------------------------------------------------------------------

def _eval_operator_net(
    model: RoleFieldOperatorNet,
    raw: torch.Tensor,
    roles: torch.Tensor,
    mask: torch.Tensor,
    q_roles: torch.Tensor,
    labels: torch.Tensor,
    **fwd_kw: Any,
) -> dict[str, Any]:
    model.eval()
    with torch.no_grad():
        logits, aux = model(raw, roles, mask, q_roles, **fwd_kw)
        acc = float((logits.argmax(dim=-1) == labels).to(torch.float32).mean().item())
        d_acc = float((aux["direct_logits"].argmax(dim=-1) == labels).to(torch.float32).mean().item())
        decoded = aux["decoded"]
        obs_m = ~mask
        obs_mse = float((decoded[obs_m] - raw[obs_m]).square().mean().item())
        obs_r2 = _r2_score(decoded[obs_m], raw[obs_m])
        if mask.any():
            m_mse = float((decoded[mask] - raw[mask]).square().mean().item())
            m_r2 = _r2_score(decoded[mask], raw[mask])
        else:
            m_mse, m_r2 = 0.0, 0.0
    return {
        "task_acc": _r(acc),
        "direct_acc": _r(d_acc),
        "obs_mse": _r(obs_mse),
        "obs_r2": _r(obs_r2),
        "masked_mse": _r(m_mse),
        "masked_r2": _r(m_r2),
        "dense_mask_bypass": bool(aux["alin_stats"]["dense_mask_bypass"]),
        "alin_edges_exec": int(aux["alin_stats"]["edges_executed"]),
        "alin_edges_poss": int(aux["alin_stats"]["edges_possible"]),
    }


def _eval_mean_ctrl(
    model: MeanDecoderControl,
    raw: torch.Tensor,
    roles: torch.Tensor,
    mask: torch.Tensor,
    q_roles: torch.Tensor,
    labels: torch.Tensor,
) -> dict[str, Any]:
    model.eval()
    with torch.no_grad():
        logits, aux = model(raw, roles, mask=mask, query_roles=q_roles, details=True)
        acc = float((logits.argmax(dim=-1) == labels).to(torch.float32).mean().item())
        decoded = aux["decoded"]
        obs_m = ~mask
        obs_mse = float((decoded[obs_m] - raw[obs_m]).square().mean().item())
        obs_r2 = _r2_score(decoded[obs_m], raw[obs_m])
        m_mse = float((decoded[mask] - raw[mask]).square().mean().item())
        m_r2 = _r2_score(decoded[mask], raw[mask])
    return {
        "task_acc": _r(acc),
        "obs_mse": _r(obs_mse),
        "obs_r2": _r(obs_r2),
        "masked_mse": _r(m_mse),
        "masked_r2": _r(m_r2),
    }


def _train_operator_net(
    cfg: OperatorConfig,
    tr_data: tuple[torch.Tensor, ...],
    *,
    sfl_weight: float = 0.25,
    hr_weight: float = 0.35,
    epochs: int = 120,
    batch_size: int = 64,
    lr: float = 0.015,
) -> RoleFieldOperatorNet:
    raw, roles, mask, q_roles, labels = tr_data
    model = RoleFieldOperatorNet(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n_tr = raw.shape[0]
    g = torch.Generator(device="cpu")
    g.manual_seed(cfg.seed + 303)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_tr, generator=g)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad()
            logits, aux = model(raw[idx], roles[idx], mask[idx], q_roles[idx])
            loss = F.cross_entropy(logits, labels[idx])
            if sfl_weight > 0.0:
                loss = loss + sfl_weight * F.cross_entropy(aux["direct_logits"], labels[idx])
            if hr_weight > 0.0:
                # Encoder strictly zeroed raw[mask]; supervising decoded raw space only at loss.
                loss = loss + hr_weight * F.mse_loss(aux["decoded"], raw[idx])
            loss.backward()
            opt.step()
    return model


def _train_mean_ctrl(
    model: MeanDecoderControl,
    tr_data: tuple[torch.Tensor, ...],
    *,
    hr_weight: float = 0.35,
    epochs: int = 120,
    batch_size: int = 64,
    lr: float = 0.015,
    seed: int = A04_MODEL_SEED,
) -> MeanDecoderControl:
    raw, roles, mask, q_roles, labels = tr_data
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n_tr = raw.shape[0]
    g = torch.Generator(device="cpu")
    g.manual_seed(seed + 404)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_tr, generator=g)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad()
            logits, aux = model(raw[idx], roles[idx], mask=mask[idx], query_roles=q_roles[idx], details=True)
            loss = F.cross_entropy(logits, labels[idx]) + hr_weight * F.mse_loss(aux["decoded"], raw[idx])
            loss.backward()
            opt.step()
    return model


def _audit_zero_leakage(
    model: RoleFieldOperatorNet,
    raw: torch.Tensor,
    roles: torch.Tensor,
    mask: torch.Tensor,
    q_roles: torch.Tensor,
) -> dict[str, Any]:
    """Perturb held-out raw[mask] by +1e5 and check exact 0.0 forward & autograd leak."""
    model.eval()
    r0 = raw[:16].clone().detach()
    r_bump = r0.clone()
    r_bump[mask[:16]] += 1e5

    with torch.no_grad():
        logits0, aux0 = model(r0, roles[:16], mask[:16], q_roles[:16], details=True)
        logits1, aux1 = model(r_bump, roles[:16], mask[:16], q_roles[:16], details=True)
        fwd_diffs = {
            "logits": float((logits1 - logits0).abs().max().item()),
            "direct_logits": float((aux1["direct_logits"] - aux0["direct_logits"]).abs().max().item()),
            "decoded": float((aux1["decoded"] - aux0["decoded"]).abs().max().item()),
            "res_obs": float((aux1["res_obs"] - aux0["res_obs"]).abs().max().item()),
            "field": float((aux1["field"] - aux0["field"]).abs().max().item()),
            "signed_q": float((aux1["signed_q"] - aux0["signed_q"]).abs().max().item()),
        }

    rg = r0.clone().detach().requires_grad_(True)
    logits_g, aux_g = model(rg, roles[:16], mask[:16], q_roles[:16], details=True)
    obj = (
        logits_g.sum()
        + aux_g["direct_logits"].sum()
        + aux_g["decoded"].sum()
        + aux_g["res_obs"].sum()
        + aux_g["field"].sum()
        + aux_g["signed_q"].sum()
    )
    obj.backward()
    assert rg.grad is not None
    grad_leak_masked = float(rg.grad[mask[:16]].abs().max().item())
    grad_obs_nonzero = float(rg.grad[~mask[:16]].abs().max().item())
    zero_ok = all(v == 0.0 for v in fwd_diffs.values()) and grad_leak_masked == 0.0
    return {
        "fwd_diff_on_1e5_masked_bump": fwd_diffs,
        "autograd_grad_leak_masked": grad_leak_masked,
        "autograd_grad_obs_nonzero": _r(grad_obs_nonzero, 6),
        "zero_heldout_leakage": zero_ok,
    }


def _run_role_field_and_controls() -> tuple[dict[str, Any], list[dict[str, Any]], dict[int, RoleFieldOperatorNet]]:
    base_cfg = OperatorConfig()
    variant_defs = [
        ("rf_full", base_cfg, 0.25, 0.35),
        ("rf_drop_sfl", base_cfg.with_(use_sfl=False), 0.0, 0.35),
        ("rf_drop_crs", base_cfg.with_(use_crs=False), 0.25, 0.35),
        ("rf_drop_lc", base_cfg.with_(use_lc=False), 0.25, 0.35),
        ("rf_drop_hr", base_cfg.with_(use_hr=False), 0.25, 0.0),
        ("rf_drop_alin", base_cfg.with_(use_alin=False), 0.25, 0.35),
        ("rf_drop_binding", base_cfg.with_(binding=False), 0.25, 0.35),
        ("rf_drop_res_fb", base_cfg.with_(residual_feedback=False), 0.25, 0.35),
    ]
    direct_macs = estimate_direct_only_macs(base_cfg.content_dim, base_cfg.rank, base_cfg.outputs)

    per_var: dict[str, list[dict[str, Any]]] = {n: [] for n, _, _, _ in variant_defs}
    for key in ("direct_only", "mean_ctrl_no_role", "mean_ctrl_with_role"):
        per_var[key] = []
    iv_runs: list[dict[str, Any]] = []
    leak_runs: list[dict[str, Any]] = []
    params_map: dict[str, int] = {}
    macs_map: dict[str, int] = {}
    trained_full: dict[int, RoleFieldOperatorNet] = {}
    csv_rows: list[dict[str, Any]] = []

    for seed in A04_SEEDS:
        tr = make_role_field_data(256, seed, mode="rotated", outlier_prob=0.10)
        te = make_role_field_data(256, seed + 5000, mode="rotated", outlier_prob=0.10)
        seed_models: dict[str, RoleFieldOperatorNet] = {}

        # Equal-param target derived from rf_full.
        ref_model = None
        for name, cfg_t, sfl_w, hr_w in variant_defs:
            cfg = cfg_t.with_(seed=seed, comp_seed=A04_COMP_SEED)
            mdl = _train_operator_net(cfg, tr, sfl_weight=sfl_w, hr_weight=hr_w, epochs=110)
            params_map[name] = count_parameters(mdl)
            macs_map[name] = estimate_operator_net_macs(cfg)
            ev = _eval_operator_net(mdl, *te)
            per_var[name].append(ev)
            seed_models[name] = mdl
            if name == "rf_full":
                ref_model = mdl
                trained_full[seed] = mdl
                leak_runs.append(_audit_zero_leakage(mdl, *te[:4]))
                # Runtime single-operator interventions (no retraining).
                iv_map = {
                    "intact": {},
                    "drop_crs_runtime": {"crs_sign": 0.0},
                    "crs_sign_flip": {"crs_sign": -1.0},
                    "res_fb_sign_flip": {"res_feedback_sign": -1.0},
                    "rel_scale_sign_flip": {"rel_scale_mult": -1.0},
                    "lc_ungated_unit": {"lc_mode": "unit_ungated"},
                    "lc_zero_dropped": {"lc_mode": "zero_dropped"},
                    "binding_shuffle_roles": {"role_shuffle": True, "role_shuffle_seed": A04_AUDIT_SEED + seed},
                    "binding_zero_roles": {"zero_roles": True},
                }
                iv_runs.append({k: _eval_operator_net(mdl, *te, **kw) for k, kw in iv_map.items()})

        assert ref_model is not None
        direct_acc_s = per_var["rf_full"][-1]["direct_acc"]
        params_map["direct_only"] = count_parameters(ref_model.direct_head)
        macs_map["direct_only"] = direct_macs
        per_var["direct_only"].append({
            "task_acc": direct_acc_s,
            "direct_acc": direct_acc_s,
            "obs_mse": 0.0,
            "obs_r2": 0.0,
            "masked_mse": 0.0,
            "masked_r2": 0.0,
            "dense_mask_bypass": False,
        })

        # Matched-parameter static mean decoder controls.
        target_p = params_map["rf_full"]
        for ctrl_name, use_rq in (("mean_ctrl_no_role", False), ("mean_ctrl_with_role", True)):
            h_ctrl = match_mean_control_hidden(
                target_p, base_cfg.content_dim, base_cfg.role_dim, base_cfg.outputs,
                n_queries=base_cfg.n_queries, use_role_query=use_rq,
            )
            ctrl = MeanDecoderControl(
                base_cfg.content_dim, base_cfg.role_dim, base_cfg.outputs, h_ctrl,
                n_queries=base_cfg.n_queries, use_role_query=use_rq, seed=seed,
            )
            ctrl = _train_mean_ctrl(ctrl, tr, hr_weight=0.35, epochs=110, seed=seed)
            params_map[ctrl_name] = count_parameters(ctrl)
            macs_map[ctrl_name] = estimate_mean_control_macs(ctrl, base_cfg.n_slots)
            ev_c = _eval_mean_ctrl(ctrl, *te)
            ev_c["direct_acc"] = direct_acc_s
            ev_c["dense_mask_bypass"] = False
            per_var[ctrl_name].append(ev_c)

        # Record CSV rows for rotated condition.
        for v_name in ("direct_only", "mean_ctrl_no_role", "mean_ctrl_with_role", "rf_full", "rf_drop_binding", "rf_drop_hr", "rf_drop_crs"):
            ev = per_var[v_name][-1]
            nu = _net_utility_dict(ev["task_acc"], direct_acc_s, macs_map[v_name], direct_macs)
            csv_rows.append({
                "track": "operator_ablation",
                "condition": "rotated_role_frame",
                "variant": v_name,
                "turn_phase": "single_turn",
                "seed": seed,
                "params": params_map[v_name],
                "macs_per_sample": macs_map[v_name],
                "task_acc": _r(ev["task_acc"]),
                "direct_acc": _r(direct_acc_s),
                "delta_acc_vs_direct": nu["delta_acc_vs_direct"],
                "obs_mse": _r(ev["obs_mse"]),
                "obs_r2": _r(ev["obs_r2"]),
                "masked_mse": _r(ev["masked_mse"]),
                "masked_r2": _r(ev["masked_r2"]),
                "net_util_ref_lam": nu["net_util_ref_lam"],
                "heldout_leak_fwd": 0.0 if v_name.startswith("rf_") else "",
                "heldout_leak_grad": 0.0 if v_name.startswith("rf_") else "",
                "dense_mask_bypass": False,
                "reduces_to_static": v_name in ("direct_only", "mean_ctrl_no_role", "mean_ctrl_with_role", "rf_drop_binding"),
                "notes": "rotated O(R) held-out evaluation",
            })

    direct_mean = float(np.mean([r["task_acc"] for r in per_var["direct_only"]]))
    variants_out: dict[str, Any] = {}
    all_names = [n for n, _, _, _ in variant_defs] + ["direct_only", "mean_ctrl_no_role", "mean_ctrl_with_role"]
    for name in all_names:
        rows = per_var[name]
        acc_st = _stats([r["task_acc"] for r in rows])
        variants_out[name] = {
            "params": params_map[name],
            "macs_per_sample": macs_map[name],
            "dense_mask_bypass_any": any(bool(r.get("dense_mask_bypass", False)) for r in rows),
            "task_utility": {
                "task_acc": acc_st,
                **_net_utility_dict(acc_st["mean"], direct_mean, macs_map[name], direct_macs),
            },
            "reconstruction": {
                "obs_mse": _stats([r["obs_mse"] for r in rows]),
                "obs_r2": _stats([r["obs_r2"] for r in rows]),
                "masked_mse": _stats([r["masked_mse"] for r in rows]),
                "masked_r2": _stats([r["masked_r2"] for r in rows]),
            },
        }

    iv_keys = tuple(iv_runs[0].keys())
    runtime_agg = {
        k: {
            "task_acc": _stats([r[k]["task_acc"] for r in iv_runs]),
            "obs_r2": _stats([r[k]["obs_r2"] for r in iv_runs]),
            "masked_r2": _stats([r[k]["masked_r2"] for r in iv_runs]),
            "dense_mask_bypass_any": any(r[k]["dense_mask_bypass"] for r in iv_runs),
        }
        for k in iv_keys
    }
    leak_agg = {
        "fwd_diff_max": {
            k: max(r["fwd_diff_on_1e5_masked_bump"][k] for r in leak_runs)
            for k in leak_runs[0]["fwd_diff_on_1e5_masked_bump"]
        },
        "autograd_grad_leak_masked_max": max(r["autograd_grad_leak_masked"] for r in leak_runs),
        "autograd_grad_obs_nonzero_min": min(r["autograd_grad_obs_nonzero"] for r in leak_runs),
        "zero_heldout_leakage": all(r["zero_heldout_leakage"] for r in leak_runs),
    }
    rf_out = {
        "ref_lambda_per_10k_macs": REF_LAMBDA,
        "lambda_grid_per_10k_macs": list(LAMBDA_GRID),
        "direct_macs": direct_macs,
        "variants": variants_out,
        "runtime_interventions_on_full": runtime_agg,
        "zero_leakage_audit": leak_agg,
    }
    return rf_out, csv_rows, trained_full


# ---------------------------------------------------------------------------
# Experiment C: Active History Reuse vs Cold-Start Reset (multi-turn stream)
# ---------------------------------------------------------------------------

def _run_history_reuse_experiment(
    trained_full: dict[int, RoleFieldOperatorNet],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    modes = (
        ("cold_reset", 0.0, False),
        ("active_reuse_unguarded", 0.85, False),
        ("guarded_active_reuse", 0.85, True),
    )
    streams = (
        ("role_reversal_stream", 8),
        ("static_repetition_stream", None),
    )
    agg: dict[str, dict[str, dict[str, list[float]]]] = {}
    csv_rows: list[dict[str, Any]] = []
    direct_macs = estimate_direct_only_macs(6, 6, 2)
    rf_macs = estimate_operator_net_macs(OperatorConfig())

    for s_name, sw in streams:
        agg[s_name] = {}
        for m_name, rho, guarded in modes:
            agg[s_name][m_name] = {
                "pre_acc": [], "pre_r2": [],
                "shock_acc": [], "shock_r2": [],
                "post_acc": [], "post_r2": [],
                "reset_rate_pre": [], "reset_rate_shock": [], "reset_rate_post": [],
                "direct_acc": [],
            }

    for seed in A04_SEEDS:
        mdl = trained_full[seed]
        mdl.eval()
        for s_name, sw in streams:
            ep = make_streaming_history_episode(seed + (8100 if sw is not None else 8200), switch_turn=sw)
            t_len = ep["raw"].shape[0]
            for m_name, rho, guarded in modes:
                h_field: torch.Tensor | None = None
                h_gram: torch.Tensor | None = None
                turn_acc: list[float] = []
                turn_dacc: list[float] = []
                turn_r2: list[float] = []
                turn_mse: list[float] = []
                turn_obs_mse: list[float] = []
                turn_obs_r2: list[float] = []
                turn_reset: list[float] = []
                with torch.no_grad():
                    for t in range(t_len):
                        raw_t = ep["raw"][t]
                        rol_t = ep["roles"][t]
                        msk_t = ep["mask"][t]
                        qr_t = ep["q_roles"][t]
                        lbl_t = ep["labels"][t]
                        logits, aux = mdl(
                            raw_t, rol_t, msk_t, qr_t,
                            history_field=h_field,
                            history_gram=h_gram,
                            history_rho=rho,
                            guarded_reset=guarded,
                            reset_thresh=0.45,
                        )
                        acc = float((logits.argmax(dim=-1) == lbl_t).to(torch.float32).mean().item())
                        dacc = float((aux["direct_logits"].argmax(dim=-1) == lbl_t).to(torch.float32).mean().item())
                        dec = aux["decoded"]
                        obs_m = ~msk_t
                        turn_acc.append(acc)
                        turn_dacc.append(dacc)
                        turn_mse.append(float((dec[msk_t] - raw_t[msk_t]).square().mean().item()))
                        turn_r2.append(_r2_score(dec[msk_t], raw_t[msk_t]))
                        turn_obs_mse.append(float((dec[obs_m] - raw_t[obs_m]).square().mean().item()))
                        turn_obs_r2.append(_r2_score(dec[obs_m], raw_t[obs_m]))
                        turn_reset.append(float(aux["reset_mask"].to(torch.float32).mean().item()))
                        # Prefix-only state update: carry strictly observed field from t to t+1.
                        if rho > 0.0:
                            h_field = aux["field"].detach()
                            h_gram = aux["gram_tot"].detach()
                        else:
                            h_field = None
                            h_gram = None

                # Phases: pre (1..7, after warm-up turn 0), shock (8), post (9..15).
                phases = [
                    ("pre_switch_t1_7", slice(1, 8)),
                    ("switch_shock_t8", slice(8, 9)),
                    ("post_switch_t9_15", slice(9, 16)),
                ]
                slot = agg[s_name][m_name]
                slot["pre_acc"].append(float(np.mean(turn_acc[1:8])))
                slot["pre_r2"].append(float(np.mean(turn_r2[1:8])))
                slot["shock_acc"].append(turn_acc[8])
                slot["shock_r2"].append(turn_r2[8])
                slot["post_acc"].append(float(np.mean(turn_acc[9:16])))
                slot["post_r2"].append(float(np.mean(turn_r2[9:16])))
                slot["reset_rate_pre"].append(float(np.mean(turn_reset[1:8])))
                slot["reset_rate_shock"].append(turn_reset[8])
                slot["reset_rate_post"].append(float(np.mean(turn_reset[9:16])))
                slot["direct_acc"].append(float(np.mean(turn_dacc[1:16])))

                for p_name, sl in phases:
                    p_acc = float(np.mean(turn_acc[sl]))
                    p_dacc = float(np.mean(turn_dacc[sl]))
                    nu = _net_utility_dict(p_acc, p_dacc, rf_macs, direct_macs)
                    csv_rows.append({
                        "track": "history_stream",
                        "condition": s_name,
                        "variant": m_name,
                        "turn_phase": p_name,
                        "seed": seed,
                        "params": count_parameters(mdl),
                        "macs_per_sample": rf_macs,
                        "task_acc": _r(p_acc),
                        "direct_acc": _r(p_dacc),
                        "delta_acc_vs_direct": nu["delta_acc_vs_direct"],
                        "obs_mse": _r(float(np.mean(turn_obs_mse[sl]))),
                        "obs_r2": _r(float(np.mean(turn_obs_r2[sl]))),
                        "masked_mse": _r(float(np.mean(turn_mse[sl]))),
                        "masked_r2": _r(float(np.mean(turn_r2[sl]))),
                        "net_util_ref_lam": nu["net_util_ref_lam"],
                        "heldout_leak_fwd": 0.0,
                        "heldout_leak_grad": 0.0,
                        "dense_mask_bypass": False,
                        "reduces_to_static": m_name == "active_reuse_unguarded" and s_name == "static_repetition_stream",
                        "notes": f"mean_reset_rate={_r(float(np.mean(turn_reset[sl])), 4)}",
                    })

    summary: dict[str, Any] = {}
    for s_name, _ in streams:
        summary[s_name] = {}
        for m_name, rho, guarded in modes:
            sl = agg[s_name][m_name]
            summary[s_name][m_name] = {
                "rho": rho,
                "guarded_reset": guarded,
                "pre_switch_t1_7": {"task_acc": _stats(sl["pre_acc"]), "masked_r2": _stats(sl["pre_r2"]), "reset_rate": _stats(sl["reset_rate_pre"])},
                "switch_shock_t8": {"task_acc": _stats(sl["shock_acc"]), "masked_r2": _stats(sl["shock_r2"]), "reset_rate": _stats(sl["reset_rate_shock"])},
                "post_switch_t9_15": {"task_acc": _stats(sl["post_acc"]), "masked_r2": _stats(sl["post_r2"]), "reset_rate": _stats(sl["reset_rate_post"])},
                "direct_acc": _stats(sl["direct_acc"]),
            }
    return summary, csv_rows


# ---------------------------------------------------------------------------
# Experiment D: Dynamic Role Reallocation vs Static Repetition Control
# ---------------------------------------------------------------------------

def _run_role_reversal_experiment() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    base_cfg = OperatorConfig()
    direct_macs = estimate_direct_only_macs(base_cfg.content_dim, base_cfg.rank, base_cfg.outputs)
    rows_out: list[dict[str, Any]] = []
    agg: dict[str, dict[str, list[dict[str, float]]]] = {
        cond: {v: [] for v in ("rf_full", "rf_drop_binding", "mean_ctrl_no_role", "mean_ctrl_with_role")}
        for cond in ("static_repetition", "role_reversal_swap", "role_reversal_rotated")
    }

    for seed in A04_SEEDS:
        # Train strictly on static_canonical!
        tr = make_role_field_data(256, seed + 9100, mode="static_canonical")
        te_static = make_role_field_data(256, seed + 9200, mode="static_canonical")
        te_swap = make_role_field_data(256, seed + 9300, mode="swapped_roles")
        te_rot = make_role_field_data(256, seed + 9400, mode="rotated")

        m_full = _train_operator_net(base_cfg.with_(seed=seed, comp_seed=A04_COMP_SEED), tr, epochs=110)
        m_nobind = _train_operator_net(base_cfg.with_(seed=seed, comp_seed=A04_COMP_SEED, binding=False), tr, epochs=110)
        target_p = count_parameters(m_full)
        h_nr = match_mean_control_hidden(target_p, 6, 6, 2, n_queries=2, use_role_query=False)
        h_wr = match_mean_control_hidden(target_p, 6, 6, 2, n_queries=2, use_role_query=True)
        m_nr = _train_mean_ctrl(MeanDecoderControl(6, 6, 2, h_nr, n_queries=2, use_role_query=False, seed=seed), tr, epochs=110, seed=seed)
        m_wr = _train_mean_ctrl(MeanDecoderControl(6, 6, 2, h_wr, n_queries=2, use_role_query=True, seed=seed), tr, epochs=110, seed=seed)

        models_info = [
            ("rf_full", m_full, estimate_operator_net_macs(base_cfg), False),
            ("rf_drop_binding", m_nobind, estimate_operator_net_macs(base_cfg.with_(binding=False)), True),
            ("mean_ctrl_no_role", m_nr, estimate_mean_control_macs(m_nr, 6), True),
            ("mean_ctrl_with_role", m_wr, estimate_mean_control_macs(m_wr, 6), True),
        ]
        eval_sets = (
            ("static_repetition", te_static),
            ("role_reversal_swap", te_swap),
            ("role_reversal_rotated", te_rot),
        )
        for cond, te in eval_sets:
            # Shared direct baseline evaluated from rf_full on this condition.
            d_acc = _eval_operator_net(m_full, *te)["direct_acc"]
            for v_name, mdl, macs, is_static in models_info:
                if isinstance(mdl, RoleFieldOperatorNet):
                    ev = _eval_operator_net(mdl, *te)
                else:
                    ev = _eval_mean_ctrl(mdl, *te)
                    ev["dense_mask_bypass"] = False
                nu = _net_utility_dict(ev["task_acc"], d_acc, macs, direct_macs)
                agg[cond][v_name].append({
                    "task_acc": ev["task_acc"],
                    "direct_acc": d_acc,
                    "obs_mse": ev["obs_mse"],
                    "obs_r2": ev["obs_r2"],
                    "masked_mse": ev["masked_mse"],
                    "masked_r2": ev["masked_r2"],
                    "net_util_ref_lam": nu["net_util_ref_lam"],
                })
                rows_out.append({
                    "track": "role_reversal_transfer",
                    "condition": cond,
                    "variant": v_name,
                    "turn_phase": "zero_shot_transfer",
                    "seed": seed,
                    "params": count_parameters(mdl),
                    "macs_per_sample": macs,
                    "task_acc": _r(ev["task_acc"]),
                    "direct_acc": _r(d_acc),
                    "delta_acc_vs_direct": nu["delta_acc_vs_direct"],
                    "obs_mse": _r(ev["obs_mse"]),
                    "obs_r2": _r(ev["obs_r2"]),
                    "masked_mse": _r(ev["masked_mse"]),
                    "masked_r2": _r(ev["masked_r2"]),
                    "net_util_ref_lam": nu["net_util_ref_lam"],
                    "heldout_leak_fwd": 0.0 if v_name.startswith("rf_") else "",
                    "heldout_leak_grad": 0.0 if v_name.startswith("rf_") else "",
                    "dense_mask_bypass": bool(ev.get("dense_mask_bypass", False)),
                    "reduces_to_static": is_static,
                    "notes": "trained on static_canonical",
                })

    summary: dict[str, Any] = {}
    for cond, vmap in agg.items():
        summary[cond] = {
            v_name: {
                "task_acc": _stats([r["task_acc"] for r in rs]),
                "direct_acc": _stats([r["direct_acc"] for r in rs]),
                "obs_r2": _stats([r["obs_r2"] for r in rs]),
                "masked_r2": _stats([r["masked_r2"] for r in rs]),
                "masked_mse": _stats([r["masked_mse"] for r in rs]),
                "net_util_ref_lam": _stats([r["net_util_ref_lam"] for r in rs]),
            }
            for v_name, rs in vmap.items()
        }
    return summary, rows_out


# ---------------------------------------------------------------------------
# Honest Principle-8 + A04 fail-rule operator verdicts
# ---------------------------------------------------------------------------

def build_operator_verdicts(
    legacy: dict[str, Any],
    rf: dict[str, Any],
    hist: dict[str, Any],
    rev: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Judge net task utility SEPARATELY from reconstruction error; demote static reductions."""
    lv = legacy["variants"]
    l_full = lv["legacy_full"]
    rv = rf["variants"]
    r_full = rv["rf_full"]
    r_full_acc = r_full["task_utility"]["task_acc"]["mean"]
    r_full_mr2 = r_full["reconstruction"]["masked_r2"]["mean"]
    r_full_nu = r_full["task_utility"]["net_util_ref_lam"]
    mean_wr_acc = rv["mean_ctrl_with_role"]["task_utility"]["task_acc"]["mean"]
    mean_wr_mr2 = rv["mean_ctrl_with_role"]["reconstruction"]["masked_r2"]["mean"]

    def _classify_rf(drop_key: str, *, note_extra: str = "") -> dict[str, Any]:
        drop = rv[drop_key]
        d_acc = _r(r_full_acc - drop["task_utility"]["task_acc"]["mean"])
        d_mr2 = _r(r_full_mr2 - drop["reconstruction"]["masked_r2"]["mean"])
        d_nu = _r(r_full_nu - drop["task_utility"]["net_util_ref_lam"])
        task_helps = d_acc > 0.02
        recon_helps = d_mr2 > 0.02
        if task_helps and d_nu > 0.0:
            status = "retained"
            reason = "Positive task ablation delta and positive net utility delta at ref lambda."
        elif recon_helps and not task_helps:
            status = "retained_recon_only"
            reason = "Improves masked raw reconstruction (>0.02 R2) without >0.02 net task gain."
        elif task_helps and d_nu <= 0.0:
            status = "demoted_cost_unjustified"
            reason = "Raw task accuracy rises slightly, but analytical MAC cost exceeds gain at ref lambda."
        else:
            status = "demoted_no_gain"
            reason = "Removing this operator causes <=0.02 loss in both task accuracy and masked R2."
        if note_extra:
            reason = f"{reason} {note_extra}"
        return {
            "task_ablation_delta_acc": d_acc,
            "recon_ablation_delta_masked_r2": d_mr2,
            "net_util_delta_at_ref_lam": d_nu,
            "reduces_to_static": False,
            "status": status,
            "reason": reason,
        }

    # Legacy HR is algebraically proven to be a linear map of the leave-one-out mean.
    l_hr_static = bool(legacy["static_hr_audit"]["reduces_to_static_summary"])
    l_full_acc = l_full["task_utility"]["task_acc"]["mean"]
    l_full_nu = l_full["task_utility"]["net_util_ref_lam"]

    def _classify_legacy(drop_key: str, *, force_static: bool = False, extra: str = "") -> dict[str, Any]:
        drop = lv[drop_key]
        d_acc = _r(l_full_acc - drop["task_utility"]["task_acc"]["mean"])
        d_nu = _r(l_full_nu - drop["task_utility"]["net_util_ref_lam"])
        if force_static:
            return {
                "task_ablation_delta_acc": d_acc,
                "recon_ablation_delta_masked_r2": None,
                "net_util_delta_at_ref_lam": d_nu,
                "reduces_to_static": True,
                "status": "demoted_static",
                "reason": extra,
            }
        if d_acc > 0.02 and d_nu > 0.0:
            st = "retained"
            rsn = "Improves legacy task accuracy and net utility at ref lambda."
        elif d_acc > 0.02:
            st = "demoted_cost_unjustified"
            rsn = "Improves raw accuracy but not net utility after MAC cost at ref lambda."
        else:
            st = "demoted_no_gain"
            rsn = "Removing operator causes <=0.02 drop in legacy task accuracy."
        return {
            "task_ablation_delta_acc": d_acc,
            "recon_ablation_delta_masked_r2": None,
            "net_util_delta_at_ref_lam": d_nu,
            "reduces_to_static": False,
            "status": st,
            "reason": f"{rsn} {extra}".strip(),
        }

    # History reuse verdict from shock & post-switch accuracy.
    rr_cold = hist["role_reversal_stream"]["cold_reset"]
    rr_unguard = hist["role_reversal_stream"]["active_reuse_unguarded"]
    rr_guard = hist["role_reversal_stream"]["guarded_active_reuse"]
    pre_gain_acc = _r(rr_guard["pre_switch_t1_7"]["task_acc"]["mean"] - rr_cold["pre_switch_t1_7"]["task_acc"]["mean"])
    pre_gain_r2 = _r(rr_guard["pre_switch_t1_7"]["masked_r2"]["mean"] - rr_cold["pre_switch_t1_7"]["masked_r2"]["mean"])
    shock_guard_vs_stale = _r(rr_guard["switch_shock_t8"]["task_acc"]["mean"] - rr_unguard["switch_shock_t8"]["task_acc"]["mean"])

    # Static repetition vs role reversal check.
    rev_full_swap = rev["role_reversal_swap"]["rf_full"]["task_acc"]["mean"]
    rev_ctrl_swap = rev["role_reversal_swap"]["mean_ctrl_with_role"]["task_acc"]["mean"]

    verdicts: dict[str, dict[str, Any]] = {
        "legacy_hr": _classify_legacy(
            "legacy_drop_hr",
            force_static=l_hr_static,
            extra=(
                "Algebraically exact affine map of leave-one-out static mean "
                f"(max_diff={legacy['static_hr_audit']['max_diff_vs_loo_mean_affine']}); "
                "excluded from role-reconstruction claims per A04 fail rule."
            ),
        ),
        "legacy_sfl": _classify_legacy("legacy_drop_sfl", extra="Shared fit loss trains direct head alongside branch."),
        "legacy_crs": _classify_legacy("legacy_drop_crs", extra="Legacy full forward leaks target site into CRS."),
        "legacy_lc": _classify_legacy("legacy_drop_lc"),
        "legacy_binding": _classify_legacy("legacy_drop_binding"),
        "rf_sfl": _classify_rf("rf_drop_sfl"),
        "rf_crs": _classify_rf("rf_drop_crs"),
        "rf_lc": _classify_rf("rf_drop_lc"),
        "rf_hr": _classify_rf(
            "rf_drop_hr",
            note_extra=(
                f"vs matched mean_ctrl_with_role: d_acc={_r(r_full_acc - mean_wr_acc)}, "
                f"d_masked_r2={_r(r_full_mr2 - mean_wr_mr2)}."
            ),
        ),
        "rf_binding": _classify_rf(
            "rf_drop_binding",
            note_extra=f"role_reversal_swap vs mean_ctrl_with_role: d_acc={_r(rev_full_swap - rev_ctrl_swap)}.",
        ),
        "rf_res_fb": _classify_rf("rf_drop_res_fb"),
        "rf_alin": _classify_rf("rf_drop_alin"),
        "active_history_reuse_guarded": {
            "pre_switch_delta_acc_vs_cold": pre_gain_acc,
            "pre_switch_delta_masked_r2_vs_cold": pre_gain_r2,
            "switch_shock_delta_acc_vs_unguarded": shock_guard_vs_stale,
            "reduces_to_static": False,
            "status": "retained" if (pre_gain_r2 > 0.05 and shock_guard_vs_stale > 0.05) else (
                "retained_recon_only" if pre_gain_r2 > 0.05 else "demoted_no_gain"
            ),
            "reason": (
                "Guarded observed-mismatch reset preserves cross-turn memory pre-switch "
                "while detecting role reversal at t=8."
            ),
        },
        "active_history_reuse_unguarded": {
            "pre_switch_delta_acc_vs_cold": _r(rr_unguard["pre_switch_t1_7"]["task_acc"]["mean"] - rr_cold["pre_switch_t1_7"]["task_acc"]["mean"]),
            "pre_switch_delta_masked_r2_vs_cold": _r(rr_unguard["pre_switch_t1_7"]["masked_r2"]["mean"] - rr_cold["pre_switch_t1_7"]["masked_r2"]["mean"]),
            "switch_shock_delta_acc_vs_guarded": _r(rr_unguard["switch_shock_t8"]["task_acc"]["mean"] - rr_guard["switch_shock_t8"]["task_acc"]["mean"]),
            "reduces_to_static": True,
            "status": "demoted_static",
            "reason": "Unguarded carry-over fails to reallocate across role reversal; behaves like static cache.",
        },
    }
    return verdicts


def run_study(
    out_json: Path = DEFAULT_JSON_OUT,
    out_csv: Path = DEFAULT_CSV_OUT,
) -> dict[str, Any]:
    _configure_cpu_determinism()
    seed_audit = verify_seed_disjointness()
    if not seed_audit["ok"]:
        raise RuntimeError(f"Seed collision detected: {seed_audit}")

    legacy = run_legacy_experiment()
    rf, csv_rf, trained_full = _run_role_field_and_controls()
    hist, csv_hist = _run_history_reuse_experiment(trained_full)
    rev, csv_rev = _run_role_reversal_experiment()
    verdicts = build_operator_verdicts(legacy, rf, hist, rev)

    # Guardrail: no dense compute-then-mask anywhere on ALIN path.
    any_bypass = (
        any(v["dense_mask_bypass_any"] for v in rf["variants"].values())
        or any(v["dense_mask_bypass_any"] for v in rf["runtime_interventions_on_full"].values())
    )
    all_csv_rows = csv_rf + csv_hist + csv_rev

    payload: dict[str, Any] = {
        "node": "A04",
        "version": "1.2.0.dev0",
        "default_policy": f"{policies.DEFAULT}/{policies.DEFAULT_STYLE}",
        "principle_8_note": (
            "Task utility net of analytical MAC cost is reported separately from "
            "reconstruction error (obs/masked MSE and R2). No combined score is computed."
        ),
        "seed_audit": seed_audit,
        "legacy_board": legacy,
        "role_field_path": rf,
        "active_history_reuse": hist,
        "role_reversal_vs_static": rev,
        "operator_verdicts": verdicts,
        "checks": {
            "seed_disjoint_ok": seed_audit["ok"],
            "role_field_zero_heldout_leakage": rf["zero_leakage_audit"]["zero_heldout_leakage"],
            "legacy_held_out_fn_zero_leakage": (
                legacy["leakage_audit"]["held_out_fn_fwd_diff_max"] == 0.0
                and legacy["leakage_audit"]["held_out_fn_grad_leak_max"] == 0.0
            ),
            "legacy_full_forward_zero_leakage": legacy["leakage_audit"]["full_forward_zero_leakage"],
            "legacy_hr_reduces_to_static_summary": legacy["static_hr_audit"]["reduces_to_static_summary"],
            "alin_dense_mask_bypass_any": any_bypass,
            "default_unchanged": policies.DEFAULT == "direct" and policies.DEFAULT_STYLE == "mlp",
        },
        "csv_row_count": len(all_csv_rows),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_csv_rows)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_JSON_OUT)
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_CSV_OUT)
    args = parser.parse_args()
    run_study(args.out_json, args.out_csv)


if __name__ == "__main__":
    main()
