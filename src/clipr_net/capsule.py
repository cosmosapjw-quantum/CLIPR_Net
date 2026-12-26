"""Research-only Capsule and Conceptual Field module (lazy-imported, torch-dependent).

Implements:
* Content x role low-rank outer-product tensor binding (Conceptual Field).
* Content-addressed capsule prediction votes with iterative dynamic routing.
* Equivariant role-prototype tracking and Gram/adjoint low-rank unbinding.
* Masked held-out raw-representation decoding directly from the role field,
  explicitly replacing the v1.0.0 HR shortcut (a linear map of the mean of
  other positions) and feeding only unmasked observed residuals into
  subsequent routing iterations (zero held-out target leakage).

This module is research-only and is NOT imported by ``import clipr_net``.
The package default remains ``policies.DEFAULT == "direct"`` and
``DEFAULT_STYLE == "mlp"``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .contract import ContractError
from .model import squash

__all__ = [
    "CapsuleConfig",
    "CapsuleConceptualField",
    "MeanDecoderControl",
    "count_parameters",
    "effective_rank",
    "estimate_capsule_macs",
    "estimate_mean_control_macs",
    "match_mean_control_hidden",
    "mean_offdiag_cosine",
]


@dataclass(frozen=True)
class CapsuleConfig:
    """Configuration for :class:`CapsuleConceptualField`.

    content_dim        Raw slot representation dimension C.
    role_dim           Role vector dimension R.
    rank               Low-rank bottleneck / capsule pose dimension d_c.
    capsules           Number of routing capsules K.
    routing_iters      Number of iterative dynamic routing rounds T.
    outputs            Number of downstream prediction / action logits.
    n_queries          Number of named query roles passed to the action head.
                       When ``None``, the head reads the rotation-invariant
                       capsule pose and role-Gram summary instead.
    ridge              Tikhonov regularization for observed-role Gram unbinding.
    unbinding          ``"gram"`` (low-rank ridge-inverse) or ``"adjoint"``.
    binding            If ``False``, ablates content-role binding to a uniform
                       mean field over observed slots (control ablation).
    residual_feedback  If ``True``, feeds unmasked reconstruction residuals
                       back into subsequent routing iterations.
    seed               Local initialization seed (isolated via ``fork_rng``).
    """

    content_dim: int
    role_dim: int
    rank: int
    capsules: int = 4
    routing_iters: int = 3
    outputs: int = 2
    n_queries: int | None = None
    ridge: float = 1e-2
    unbinding: str = "gram"
    binding: bool = True
    residual_feedback: bool = True
    seed: int = 220201

    def __post_init__(self) -> None:
        ints = (
            self.content_dim,
            self.role_dim,
            self.rank,
            self.capsules,
            self.routing_iters,
            self.outputs,
        )
        if any(not isinstance(v, int) or isinstance(v, bool) or v < 1 for v in ints):
            raise ContractError("dimensions, capsules, routing_iters, and outputs must be positive integers")
        if self.content_dim < 2 or self.role_dim < 2 or self.capsules < 2:
            raise ContractError("content_dim, role_dim, and capsules must be >= 2")
        if self.n_queries is not None and (
            not isinstance(self.n_queries, int) or isinstance(self.n_queries, bool) or self.n_queries < 1
        ):
            raise ContractError("n_queries must be None or a positive integer")
        if self.unbinding not in ("gram", "adjoint"):
            raise ContractError(f"unknown unbinding mode {self.unbinding!r}")
        if not math.isfinite(self.ridge) or self.ridge <= 0:
            raise ContractError("ridge must be positive and finite")


def count_parameters(module: nn.Module) -> int:
    """Count total trainable scalar parameters."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def effective_rank(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Spectral entropy effective rank ``exp(H(sigma / sum(sigma)))`` of a batch of matrices.

    Accepts shape ``(B, M, D)`` or ``(M, D)``. Returns a scalar mean over the batch.
    """
    mat = x.unsqueeze(0) if x.dim() == 2 else x
    if mat.dim() != 3:
        raise ContractError("effective_rank expects a 2D or 3D tensor")
    sv = torch.linalg.svdvals(mat.to(torch.float64))
    total = sv.sum(dim=-1, keepdim=True)
    probs = torch.where(total > eps, sv / total.clamp_min(eps), torch.zeros_like(sv))
    log_p = torch.where(probs > eps, probs.clamp_min(eps).log(), torch.zeros_like(probs))
    ent = -(probs * log_p).sum(dim=-1)
    return torch.where(total.squeeze(-1) > eps, ent.exp(), torch.zeros_like(ent)).mean()


def mean_offdiag_cosine(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Mean off-diagonal cosine similarity across rows of ``(B, M, D)`` or ``(M, D)``."""
    mat = x.unsqueeze(0) if x.dim() == 2 else x
    if mat.dim() != 3 or mat.shape[1] < 2:
        raise ContractError("mean_offdiag_cosine expects shape (..., M, D) with M >= 2")
    m = mat.shape[1]
    unit = F.normalize(mat.to(torch.float64), dim=-1, eps=eps)
    sim = unit @ unit.transpose(-1, -2)
    eye = torch.eye(m, dtype=torch.bool, device=sim.device)
    off = sim.masked_select(~eye.unsqueeze(0))
    return off.mean()


def _validate_inputs(
    raw: torch.Tensor,
    roles: torch.Tensor,
    mask: torch.Tensor | None,
    query_roles: torch.Tensor | None,
    content_dim: int,
    role_dim: int,
    n_queries: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if raw.dim() != 3 or raw.shape[-1] != content_dim:
        raise ContractError(f"raw must have shape (B, N, {content_dim})")
    b, n, _ = raw.shape
    if n < 2:
        raise ContractError("at least two slots are required")
    if roles.shape != (b, n, role_dim):
        raise ContractError(f"roles must have shape ({b}, {n}, {role_dim})")
    if not raw.is_floating_point() or not roles.is_floating_point():
        raise ContractError("raw and roles must be floating point tensors")
    if mask is None:
        mask_bool = torch.zeros((b, n), dtype=torch.bool, device=raw.device)
    else:
        if mask.dtype != torch.bool or mask.shape != (b, n):
            raise ContractError(f"mask must be a bool tensor of shape ({b}, {n})")
        mask_bool = mask
    if not (~mask_bool).any(dim=1).all():
        raise ContractError("each example must have at least one observed slot")
    if n_queries is None:
        if query_roles is not None:
            raise ContractError("query_roles provided but config.n_queries is None")
        q_out = torch.empty((b, 0, role_dim), dtype=raw.dtype, device=raw.device)
    else:
        if query_roles is None or query_roles.shape != (b, n_queries, role_dim):
            raise ContractError(f"query_roles must have shape ({b}, {n_queries}, {role_dim})")
        q_out = query_roles
    return mask_bool, q_out


class CapsuleConceptualField(nn.Module):
    """Low-rank content x role Conceptual Field with iterative dynamic routing.

    Symmetry properties (when ``binding=True``):
    * Slot-permutation invariance for ``field``, ``field_unbound``, ``z_cap``,
      and ``logits``; slot-permutation equivariance for ``decoded`` and ``gamma``.
    * Simultaneous orthogonal role-frame rotation ``(roles, query_roles) ->
      (roles @ Q^T, query_roles @ Q^T)`` for ``Q in O(R)`` yields exact
      equivariance of ``field``, ``field_unbound``, and ``p_cap``, and exact
      invariance of ``decoded``, ``gamma``, and ``logits``.
    * Zero held-out target leakage: ``raw[mask]`` is replaced with zeros prior
      to encoding; ``G_obs``, ``field``, ``z_cap``, ``p_cap``, and residual
      feedback depend strictly on ``~mask``.
    """

    def __init__(self, config: CapsuleConfig) -> None:
        super().__init__()
        self.config = c = config
        d, r, k = c.rank, c.role_dim, c.capsules
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(c.seed)
            self.enc = nn.Linear(c.content_dim, d)
            self.dec = nn.Linear(d, c.content_dim)
            self.amp = nn.Linear(c.content_dim, 1)
            # Capsule prediction vote matrices W_k initialized near identity with
            # small deterministic variation to break capsule symmetry cleanly.
            eye = torch.eye(d).unsqueeze(0).expand(k, d, d).clone()
            noise = torch.randn(k, d, d) * (0.20 / math.sqrt(d))
            self.vote_W = nn.Parameter(eye + noise)
            self.cap_query = nn.Parameter(torch.randn(k, d) * (1.0 / math.sqrt(d)))
            self.res_proj = nn.Linear(c.content_dim, d, bias=False)
            self.eta_v = nn.Parameter(torch.tensor(0.25))
            self.eta_r = nn.Parameter(torch.tensor(0.25))
            self.eta_e = nn.Parameter(torch.tensor(0.25))
            # Mild logit bias at init keeps amp near 0.88 without saturation.
            nn.init.constant_(self.amp.bias, 2.0)
            nn.init.normal_(self.amp.weight, std=0.05)
            # Head sized exclusively for the configured query mode (no dead params).
            if c.n_queries is not None:
                in_dim = c.n_queries * d
                h = max(8, 2 * d)
                self.head = nn.Sequential(nn.Linear(in_dim, h), nn.SiLU(), nn.Linear(h, c.outputs))
            else:
                in_dim = k * d + k * k
                h = max(8, 2 * d)
                self.head = nn.Sequential(nn.Linear(in_dim, h), nn.SiLU(), nn.Linear(h, c.outputs))

    def _unbind(
        self,
        field: torch.Tensor,
        g_obs: torch.Tensor,
        eye_r: torch.Tensor,
    ) -> torch.Tensor:
        if self.config.unbinding == "adjoint":
            return field
        mat = g_obs + self.config.ridge * eye_r
        return torch.linalg.solve(mat, field.transpose(1, 2)).transpose(1, 2)

    def forward(
        self,
        raw: torch.Tensor,
        roles: torch.Tensor,
        mask: torch.Tensor | None = None,
        query_roles: torch.Tensor | None = None,
        *,
        details: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict]:
        c = self.config
        mask_bool, q_roles = _validate_inputs(
            raw, roles, mask, query_roles, c.content_dim, c.role_dim, c.n_queries
        )
        b, n, _ = raw.shape
        d, r, k = c.rank, c.role_dim, c.capsules
        obs_f = (~mask_bool).unsqueeze(-1).to(raw.dtype)
        obs_count = obs_f.sum(dim=1, keepdim=True).clamp_min(1.0)

        # Strict isolation: held-out entries are never read after this line.
        zero_raw = torch.zeros_like(raw)
        x_obs = torch.where(mask_bool.unsqueeze(-1), zero_raw, raw)
        r_hat = F.normalize(roles, dim=-1, eps=1e-8)
        r_obs = r_hat * obs_f

        u_obs = self.enc(x_obs) * obs_f
        amp = torch.sigmoid(self.amp(x_obs)) * obs_f
        # Observed-only role Gram matrix (zero leakage from masked slots).
        g_obs = r_obs.transpose(1, 2) @ r_obs
        eye_r = torch.eye(r, dtype=raw.dtype, device=raw.device).unsqueeze(0).expand(b, r, r)

        # Capsule prediction votes: shape (B, N, K, d_c), exact 0 on masked slots.
        votes = torch.einsum("bnd,kdc->bnkc", u_obs, self.vote_W) * obs_f.unsqueeze(-1)
        # Content-addressed initial routing logits (perm-invariant & O(R)-invariant).
        scale_d = 1.0 / math.sqrt(d)
        b_logits = torch.einsum("bnd,kd->bnk", u_obs, self.cap_query) * scale_d

        history = []
        gamma = torch.zeros((b, n, k), dtype=raw.dtype, device=raw.device)
        z_cap = torch.zeros((b, k, d), dtype=raw.dtype, device=raw.device)
        p_cap = torch.zeros((b, k, r), dtype=raw.dtype, device=raw.device)
        field = torch.zeros((b, d, r), dtype=raw.dtype, device=raw.device)
        field_unbound = field
        x_rec = zero_raw
        res_obs = zero_raw

        for it in range(c.routing_iters):
            gamma = F.softmax(b_logits, dim=-1) * obs_f
            w = amp * gamma
            s_cap = (w.unsqueeze(-1) * votes).sum(dim=1)
            z_cap = squash(s_cap)
            p_raw = torch.einsum("bnk,bnr->bkr", w, r_obs)
            p_cap = F.normalize(p_raw, dim=-1, eps=1e-8)

            u_routed = (gamma.unsqueeze(-1) * votes).sum(dim=2) * obs_f
            if c.binding:
                field = torch.einsum("bnd,bnr->bdr", amp * u_routed, r_obs)
                field_unbound = self._unbind(field, g_obs, eye_r)
                u_rec = torch.einsum("bdr,bnr->bnd", field_unbound, r_hat)
            else:
                # Ablation control: role-blind mean field over observed slots.
                u_mean = (amp * u_routed).sum(dim=1, keepdim=True) / obs_count
                field = torch.einsum("bnd,bnr->bdr", u_mean.expand(-1, n, -1) * obs_f, r_obs)
                field_unbound = field
                u_rec = u_mean.expand(-1, n, -1)

            x_rec = self.dec(u_rec)
            # Residual is strictly masked to observed slots only (ZERO leakage).
            res_obs = torch.where(mask_bool.unsqueeze(-1), zero_raw, x_obs - x_rec)
            obs_mse = (res_obs.square().sum(dim=(1, 2)) / (obs_count.squeeze(-1).squeeze(-1) * c.content_dim)).mean()

            if details:
                g_safe = gamma.clamp_min(1e-12)
                ent = -(gamma * g_safe.log()).sum(dim=-1) * obs_f.squeeze(-1)
                norm_ent = (ent.sum(dim=1) / obs_count.squeeze(-1).squeeze(-1)).mean() / math.log(k)
                history.append(
                    {
                        "iter": it,
                        "obs_mse": float(obs_mse.detach().cpu()),
                        "routing_entropy_norm": float(norm_ent.detach().cpu()),
                        "field_norm": float(field.detach().norm(dim=(1, 2)).mean().cpu()),
                    }
                )

            if it + 1 < c.routing_iters:
                agree_v = torch.einsum("bnkd,bkd->bnk", votes, z_cap) * scale_d
                agree_r = torch.einsum("bnr,bkr->bnk", r_obs, p_cap)
                delta = self.eta_v * agree_v + self.eta_r * agree_r
                if c.residual_feedback:
                    res_lat = self.res_proj(res_obs) * obs_f
                    agree_e = torch.einsum("bnd,kd->bnk", res_lat, self.cap_query) * scale_d
                    delta = delta + self.eta_e * agree_e
                b_logits = b_logits + delta * obs_f

        if c.n_queries is not None:
            q_hat = F.normalize(q_roles, dim=-1, eps=1e-8)
            if c.binding:
                u_q = torch.einsum("bdr,bqr->bqd", field_unbound, q_hat)
            else:
                u_mean = (amp * (gamma.unsqueeze(-1) * votes).sum(dim=2)).sum(dim=1, keepdim=True) / obs_count
                u_q = u_mean.expand(-1, c.n_queries, -1)
            logits = self.head(u_q.flatten(1))
        else:
            p_gram = p_cap @ p_cap.transpose(1, 2)
            logits = self.head(torch.cat((z_cap.flatten(1), p_gram.flatten(1)), dim=-1))

        if not details:
            return logits
        aux = {
            "decoded": x_rec,
            "field": field,
            "field_unbound": field_unbound,
            "z_cap": z_cap,
            "p_cap": p_cap,
            "gamma": gamma,
            "amp": amp,
            "res_obs": res_obs,
            "gram_obs": g_obs,
            "history": history,
        }
        return logits, aux


class MeanDecoderControl(nn.Module):
    """Equal-parameter-budget observed-mean control (v1.0.0 HR-shortcut family).

    When ``use_role_query=False``, reproduces the role-agnostic mean-of-other-
    positions shortcut of ``clipr_net.model.CliprBoard.held_out``.
    When ``use_role_query=True``, additionally concatenates the slot/query role
    vector with the observed mean (stronger non-binding control).
    """

    def __init__(
        self,
        content_dim: int,
        role_dim: int,
        outputs: int,
        hidden: int,
        *,
        n_queries: int | None = None,
        use_role_query: bool = False,
        seed: int = 220202,
    ) -> None:
        super().__init__()
        self.content_dim = content_dim
        self.role_dim = role_dim
        self.outputs = outputs
        self.hidden = hidden
        self.n_queries = n_queries
        self.use_role_query = use_role_query
        dec_in = content_dim + (role_dim if use_role_query else 0)
        head_in = content_dim + (n_queries * role_dim if (use_role_query and n_queries is not None) else 0)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.decoder = nn.Sequential(
                nn.Linear(dec_in, hidden),
                nn.SiLU(),
                nn.Linear(hidden, content_dim),
            )
            self.head = nn.Sequential(
                nn.Linear(head_in, hidden),
                nn.SiLU(),
                nn.Linear(hidden, outputs),
            )

    def forward(
        self,
        raw: torch.Tensor,
        roles: torch.Tensor,
        mask: torch.Tensor | None = None,
        query_roles: torch.Tensor | None = None,
        *,
        details: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict]:
        mask_bool, q_roles = _validate_inputs(
            raw, roles, mask, query_roles, self.content_dim, self.role_dim, self.n_queries
        )
        obs_f = (~mask_bool).unsqueeze(-1).to(raw.dtype)
        x_obs = torch.where(mask_bool.unsqueeze(-1), torch.zeros_like(raw), raw)
        x_mean = x_obs.sum(dim=1, keepdim=True) / obs_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        x_mean_n = x_mean.expand(-1, raw.shape[1], -1)
        if self.use_role_query:
            r_hat = F.normalize(roles, dim=-1, eps=1e-8)
            x_rec = self.decoder(torch.cat((x_mean_n, r_hat), dim=-1))
            if self.n_queries is not None:
                q_hat = F.normalize(q_roles, dim=-1, eps=1e-8)
                h_in = torch.cat((x_mean.squeeze(1), q_hat.flatten(1)), dim=-1)
            else:
                h_in = x_mean.squeeze(1)
        else:
            x_rec = self.decoder(x_mean_n)
            h_in = x_mean.squeeze(1)
        logits = self.head(h_in)
        if not details:
            return logits
        res_obs = torch.where(mask_bool.unsqueeze(-1), torch.zeros_like(x_rec), x_obs - x_rec)
        return logits, {"decoded": x_rec, "res_obs": res_obs, "x_mean": x_mean.squeeze(1)}


def match_mean_control_hidden(
    target_params: int,
    content_dim: int,
    role_dim: int,
    outputs: int,
    *,
    n_queries: int | None = None,
    use_role_query: bool = False,
) -> int:
    """Choose integer ``hidden`` so :class:`MeanDecoderControl` matches ``target_params`` closely."""
    dec_in = content_dim + (role_dim if use_role_query else 0)
    head_in = content_dim + (n_queries * role_dim if (use_role_query and n_queries is not None) else 0)
    slope = dec_in + content_dim + 1 + head_in + outputs + 1
    intercept = content_dim + outputs
    raw_h = round((target_params - intercept) / max(slope, 1))
    return max(2, int(raw_h))


def estimate_capsule_macs(config: CapsuleConfig, n_slots: int) -> int:
    """Analytical multiply-accumulate count per example for :class:`CapsuleConceptualField`."""
    c, d, r, k, t = (
        config.content_dim,
        config.rank,
        config.role_dim,
        config.capsules,
        config.routing_iters,
    )
    macs = 0
    macs += n_slots * (c * d + c)          # enc + amp
    macs += n_slots * r * r                # g_obs
    macs += n_slots * k * d * d            # votes
    macs += n_slots * k * d                # initial b_logits
    # per iteration
    per_iter = n_slots * k * (d + r)       # s_cap, p_raw
    per_iter += n_slots * k * d            # u_routed
    if config.binding:
        per_iter += n_slots * d * r        # field outer product
        if config.unbinding == "gram":
            per_iter += (r * r * r) // 3 + d * r * r  # linear solve
        per_iter += n_slots * d * r        # u_rec
    per_iter += n_slots * d * c            # dec
    macs += t * per_iter
    if t > 1:
        upd = n_slots * k * (d + r)
        if config.residual_feedback:
            upd += n_slots * (c * d + k * d)
        macs += (t - 1) * upd
    h = max(8, 2 * d)
    if config.n_queries is not None:
        macs += config.n_queries * d * r + config.n_queries * d * h + h * config.outputs
    else:
        macs += k * k * r + (k * d + k * k) * h + h * config.outputs
    return int(macs)


def estimate_mean_control_macs(
    model: MeanDecoderControl,
    n_slots: int,
) -> int:
    """Analytical multiply-accumulate count per example for :class:`MeanDecoderControl`."""
    c, r, h, out = model.content_dim, model.role_dim, model.hidden, model.outputs
    dec_in = c + (r if model.use_role_query else 0)
    head_in = c + (model.n_queries * r if (model.use_role_query and model.n_queries is not None) else 0)
    return int(n_slots * (dec_in * h + h * c) + head_in * h + h * out)
