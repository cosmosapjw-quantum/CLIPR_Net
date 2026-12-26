"""A02 research study: Capsule and Conceptual Field invariants, interventions, and transfer.

Evaluates separately on compact deterministic CPU seeds disjoint from J01-J08
and v1.0.0:
1. Joint slot-permutation invariance/equivariance (float64 and float32).
2. Simultaneous role-rotation equivariance/invariance (proper & improper O(R)),
   negative control (unrotated queries), and zero held-out target leakage.
3. Representation collapse diagnostics (effective rank, off-diagonal cosine,
   routing entropy, Gram condition number) and routing-iteration ablations.
4. Causal role intervention (do(role_i <- role_j) and role swap) SEPARATED from
   unobserved held-out target recovery error.
5. Novel-context transfer against equal-parameter-budget (and MAC-reported /
   MAC-matched) mean-decoder controls across three regimes:
   - Regime A: role-bound masked retrieval + action (novel rotation & scale),
   - Regime B: A01-inspired mux(s_a, s_u, s_v) * s_r under unseen rotations,
   - Regime C: mean-sufficient control (honestly drops role claim if parity/worse).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from clipr_net import policies
from clipr_net.capsule import (
    CapsuleConfig,
    CapsuleConceptualField,
    MeanDecoderControl,
    count_parameters,
    effective_rank,
    estimate_capsule_macs,
    estimate_mean_control_macs,
    match_mean_control_hidden,
    mean_offdiag_cosine,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "production" / "evidence" / "A02" / "intervention.json"

# Disjoint 2202xxxx seed registry (never overlapping v1.0.0 or J01-J08 ranges).
A02_SEEDS = (22020101, 22020102, 22020103, 22020104, 22020105)
A02_SYM_SEED = 22020011


def _configure_cpu_determinism() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def _round_float(val: float, digits: int = 8) -> float:
    return round(float(val), digits)


def _stats(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": _round_float(float(arr.mean())),
        "std": _round_float(float(arr.std(ddof=1)) if arr.size > 1 else 0.0),
        "min": _round_float(float(arr.min())),
        "max": _round_float(float(arr.max())),
    }


def _random_orthogonal(rng: np.random.Generator, dim: int, det: int | None = None) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    q = q * signs
    if det is not None and np.linalg.det(q) * det < 0:
        q[:, 0] = -q[:, 0]
    return q


def _fixed_orthogonal(seed: int, dim: int) -> np.ndarray:
    return _random_orthogonal(np.random.default_rng(seed), dim, det=1)


def _r2_score(pred: torch.Tensor, target: torch.Tensor) -> float:
    p = pred.to(torch.float64).reshape(-1)
    t = target.to(torch.float64).reshape(-1)
    ss_res = float((p - t).square().sum().item())
    ss_tot = float((t - t.mean()).square().sum().item())
    if ss_tot < 1e-12:
        return 0.0
    return 1.0 - ss_res / ss_tot


def _cosine_mean(pred: torch.Tensor, target: torch.Tensor) -> float:
    p = F.normalize(pred.to(torch.float64), dim=-1, eps=1e-12)
    t = F.normalize(target.to(torch.float64), dim=-1, eps=1e-12)
    return float((p * t).sum(dim=-1).mean().item())


def verify_seed_disjointness() -> dict[str, Any]:
    """Check A02 seeds against J01/J06/J07 JSON registries when present."""
    prior_seeds: set[int] = set()
    checked: list[str] = []
    for rel in (
        "production/evidence/J01/protocol.json",
        "production/evidence/J02/scaling.json",
        "production/evidence/J03/null_coverage.json",
        "production/evidence/J04/transitions.json",
        "production/evidence/J05/calibration.json",
        "production/evidence/J06/lock.json",
    ):
        path = ROOT / rel
        if not path.is_file():
            continue
        checked.append(rel)
        data = json.loads(path.read_text(encoding="utf-8"))
        stack: list[Any] = [data]
        while stack:
            obj = stack.pop()
            if isinstance(obj, dict):
                if "stream_seed" in obj and isinstance(obj["stream_seed"], int):
                    prior_seeds.add(obj["stream_seed"])
                for v in obj.values():
                    if isinstance(v, (dict, list)):
                        stack.append(v)
            elif isinstance(obj, list):
                for v in obj:
                    if isinstance(v, (dict, list)):
                        stack.append(v)
    a02_all = {A02_SYM_SEED, *A02_SEEDS}
    collisions = sorted(a02_all & prior_seeds)
    # Also ensure disjoint from v1.0.0 confirmation seeds 9001..9128.
    v1_overlap = sorted(s for s in a02_all if 9001 <= s <= 9128)
    return {
        "a02_seeds": sorted(a02_all),
        "checked_files": checked,
        "prior_stream_seed_count": len(prior_seeds),
        "collisions": collisions,
        "v1_overlap": v1_overlap,
        "ok": len(collisions) == 0 and len(v1_overlap) == 0,
    }


def _match_mac_hidden(
    target_macs: int,
    n_slots: int,
    content_dim: int,
    role_dim: int,
    outputs: int,
    *,
    n_queries: int | None,
    use_role_query: bool,
) -> int:
    dec_in = content_dim + (role_dim if use_role_query else 0)
    head_in = content_dim + (n_queries * role_dim if (use_role_query and n_queries is not None) else 0)
    slope = n_slots * (dec_in + content_dim) + head_in + outputs
    return max(2, int(round(target_macs / max(slope, 1))))


# --------------------------------------------------------------------------- #
# Synthetic task generators (deterministic, zero leakage by construction)
# --------------------------------------------------------------------------- #

def make_regime_a_batch(
    seed: int,
    batch_size: int,
    *,
    content_dim: int = 8,
    role_dim: int = 6,
    n_support: int = 4,
    rot_matrix: np.ndarray | None = None,
    content_scale: float = 1.0,
    obs_noise: float = 0.03,
    fixed_class_proj: np.ndarray | None = None,
    dtype: torch.dtype = torch.float32,
) -> dict[str, Any]:
    """Role-bound masked retrieval + action task.

    Each row has ``n_support`` observed slots carrying orthonormal roles (rotated
    by ``rot_matrix`` when provided) and random contents, plus 1 masked query slot
    (index ``n_support``) carrying a chosen support role ``r_{idx}``. Target
    recovery asks for ``raw[masked]`` strictly from observed slots + query role.
    Action label is binary ``content_target @ w_cls > 0``.
    """
    rng = np.random.default_rng(seed)
    if fixed_class_proj is None:
        w_cls = np.zeros(content_dim, dtype=np.float64)
        w_cls[0] = 1.0
        w_cls[1] = -0.7
        w_cls = w_cls / np.linalg.norm(w_cls)
    else:
        w_cls = fixed_class_proj

    n_slots = n_support + 1
    raw = np.zeros((batch_size, n_slots, content_dim), dtype=np.float64)
    roles = np.zeros((batch_size, n_slots, role_dim), dtype=np.float64)
    mask = np.zeros((batch_size, n_slots), dtype=bool)
    query_roles = np.zeros((batch_size, 1, role_dim), dtype=np.float64)
    target_idx = rng.integers(0, n_support, size=batch_size)
    alt_idx = (target_idx + 1 + rng.integers(0, n_support - 1, size=batch_size)) % n_support
    labels = np.zeros(batch_size, dtype=np.int64)
    swapped_labels = np.zeros(batch_size, dtype=np.int64)

    base_frame = np.eye(role_dim, dtype=np.float64)[:n_support]
    for i in range(batch_size):
        q = _random_orthogonal(rng, role_dim) if rot_matrix is None else rot_matrix
        frame = base_frame @ q.T
        contents = rng.standard_normal((n_support, content_dim)) * content_scale
        raw[i, :n_support] = contents + rng.standard_normal((n_support, content_dim)) * obs_noise
        roles[i, :n_support] = frame
        t_i = int(target_idx[i])
        a_i = int(alt_idx[i])
        raw[i, n_support] = contents[t_i]
        roles[i, n_support] = frame[t_i]
        query_roles[i, 0] = frame[t_i]
        mask[i, n_support] = True
        labels[i] = int((contents[t_i] @ w_cls) > 0.0)
        swapped_labels[i] = int((contents[a_i] @ w_cls) > 0.0)

    return {
        "raw": torch.tensor(raw, dtype=dtype),
        "roles": torch.tensor(roles, dtype=dtype),
        "mask": torch.tensor(mask, dtype=torch.bool),
        "query_roles": torch.tensor(query_roles, dtype=dtype),
        "target_raw": torch.tensor(raw[:, n_support], dtype=dtype),
        "labels": torch.tensor(labels, dtype=torch.long),
        "swapped_labels": torch.tensor(swapped_labels, dtype=torch.long),
        "target_idx": torch.tensor(target_idx, dtype=torch.long),
        "alt_idx": torch.tensor(alt_idx, dtype=torch.long),
        "w_cls": w_cls,
    }


def make_regime_b_batch(
    seed: int,
    batch_size: int,
    *,
    content_dim: int = 8,
    role_dim: int = 6,
    rot_matrix: np.ndarray | None = None,
    content_scale: float = 1.0,
    obs_noise: float = 0.03,
    dtype: torch.dtype = torch.float32,
) -> dict[str, Any]:
    """A01-inspired role-bound mux action task: ``y = 1[s_r * mux(s_a, s_u, s_v) > 0]``.

    Four observed slots hold ``(r, u, v, a)`` with random orthogonal roles
    (rotated simultaneously with ``query_roles = (r_r, r_u, r_v, r_a)``).
    """
    rng = np.random.default_rng(seed)
    n_slots = 4
    raw = np.zeros((batch_size, n_slots, content_dim), dtype=np.float64)
    roles = np.zeros((batch_size, n_slots, role_dim), dtype=np.float64)
    query_roles = np.zeros((batch_size, n_slots, role_dim), dtype=np.float64)
    mask = np.zeros((batch_size, n_slots), dtype=bool)
    labels = np.zeros(batch_size, dtype=np.int64)
    swapped_labels = np.zeros(batch_size, dtype=np.int64)
    u_ne_v = np.zeros(batch_size, dtype=bool)

    base_frame = np.eye(role_dim, dtype=np.float64)[:n_slots]
    for i in range(batch_size):
        q = _random_orthogonal(rng, role_dim) if rot_matrix is None else rot_matrix
        frame = base_frame @ q.T
        signs = rng.choice([-1.0, 1.0], size=n_slots) * content_scale
        # Signal sits in dim 0; nuisance noise occupies dims 1..C-1.
        c_mat = rng.standard_normal((n_slots, content_dim)) * 0.5
        c_mat[:, 0] = signs
        raw[i] = c_mat + rng.standard_normal((n_slots, content_dim)) * obs_noise
        roles[i] = frame
        query_roles[i] = frame
        sr, su, sv, sa = signs
        mux_val = su if sa > 0 else sv
        mux_swap = sv if sa > 0 else su
        labels[i] = int(sr * mux_val > 0.0)
        swapped_labels[i] = int(sr * mux_swap > 0.0)
        u_ne_v[i] = bool(su != sv)

    return {
        "raw": torch.tensor(raw, dtype=dtype),
        "roles": torch.tensor(roles, dtype=dtype),
        "mask": torch.tensor(mask, dtype=torch.bool),
        "query_roles": torch.tensor(query_roles, dtype=dtype),
        "labels": torch.tensor(labels, dtype=torch.long),
        "swapped_labels": torch.tensor(swapped_labels, dtype=torch.long),
        "u_ne_v": torch.tensor(u_ne_v, dtype=torch.bool),
    }


def make_regime_c_batch(
    seed: int,
    batch_size: int,
    *,
    content_dim: int = 8,
    role_dim: int = 6,
    n_support: int = 4,
    rot_matrix: np.ndarray | None = None,
    obs_noise: float = 0.03,
    dtype: torch.dtype = torch.float32,
) -> dict[str, Any]:
    """Mean-sufficient control regime: masked target equals observed context mean."""
    rng = np.random.default_rng(seed)
    n_slots = n_support + 1
    raw = np.zeros((batch_size, n_slots, content_dim), dtype=np.float64)
    roles = np.zeros((batch_size, n_slots, role_dim), dtype=np.float64)
    query_roles = np.zeros((batch_size, 1, role_dim), dtype=np.float64)
    mask = np.zeros((batch_size, n_slots), dtype=bool)
    labels = np.zeros(batch_size, dtype=np.int64)
    base_frame = np.eye(role_dim, dtype=np.float64)[:n_support]

    for i in range(batch_size):
        q = _random_orthogonal(rng, role_dim) if rot_matrix is None else rot_matrix
        frame = base_frame @ q.T
        contents = rng.standard_normal((n_support, content_dim))
        raw[i, :n_support] = contents + rng.standard_normal((n_support, content_dim)) * obs_noise
        roles[i, :n_support] = frame
        target = contents.mean(axis=0)
        raw[i, n_support] = target
        q_idx = int(rng.integers(0, n_support))
        roles[i, n_support] = frame[q_idx]
        query_roles[i, 0] = frame[q_idx]
        mask[i, n_support] = True
        labels[i] = int(target[0] > 0.0)

    return {
        "raw": torch.tensor(raw, dtype=dtype),
        "roles": torch.tensor(roles, dtype=dtype),
        "mask": torch.tensor(mask, dtype=torch.bool),
        "query_roles": torch.tensor(query_roles, dtype=torch.float64).to(dtype),
        "target_raw": torch.tensor(raw[:, n_support], dtype=dtype),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


# --------------------------------------------------------------------------- #
# Training helper (deterministic CPU AdamW)
# --------------------------------------------------------------------------- #

def _train_model(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    *,
    steps: int,
    lr: float = 1.2e-2,
    rec_weight: float = 1.0,
    cls_weight: float = 1.0,
) -> float:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    model.train()
    last_loss = 0.0
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        logits, aux = model(
            batch["raw"], batch["roles"], batch["mask"], batch.get("query_roles"), details=True
        )
        loss = torch.tensor(0.0, dtype=logits.dtype)
        if cls_weight > 0.0:
            loss = loss + cls_weight * F.cross_entropy(logits, batch["labels"])
        if rec_weight > 0.0 and "target_raw" in batch:
            m = batch["mask"]
            pred_m = aux["decoded"][m]
            targ_m = batch["target_raw"]
            loss = loss + rec_weight * F.mse_loss(pred_m, targ_m)
        loss.backward()
        opt.step()
        last_loss = float(loss.detach().cpu())
    model.eval()
    return last_loss


def _eval_model(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
) -> dict[str, Any]:
    model.eval()
    with torch.no_grad():
        logits, aux = model(
            batch["raw"], batch["roles"], batch["mask"], batch.get("query_roles"), details=True
        )
        preds = logits.argmax(dim=-1)
        acc = float((preds == batch["labels"]).to(torch.float64).mean().item())
        out: dict[str, Any] = {"acc": acc, "logits": logits, "aux": aux, "preds": preds}
        if "target_raw" in batch:
            m = batch["mask"]
            pred_m = aux["decoded"][m]
            targ_m = batch["target_raw"]
            out["masked_mse"] = float(F.mse_loss(pred_m, targ_m).item())
            out["masked_cosine"] = _cosine_mean(pred_m, targ_m)
            out["masked_r2"] = _r2_score(pred_m, targ_m)
            obs_mse = float(aux["res_obs"].square().sum().item() / max(1, int((~m).sum().item()) * targ_m.shape[-1]))
            out["obs_mse"] = obs_mse
    return out


# --------------------------------------------------------------------------- #
# Section 1: symmetries & zero-leakage audit
# --------------------------------------------------------------------------- #

def evaluate_symmetries_and_leakage(seed: int = A02_SYM_SEED) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    results: dict[str, Any] = {}
    for mode_name, n_queries in (("queried", 1), ("gram_readout", None)):
        cfg = CapsuleConfig(
            content_dim=8,
            role_dim=6,
            rank=5,
            capsules=4,
            routing_iters=3,
            outputs=2,
            n_queries=n_queries,
            seed=seed + (0 if n_queries is not None else 1),
        )
        dtype_res: dict[str, Any] = {}
        for dtype_name, dtype in (("float64", torch.float64), ("float32", torch.float32)):
            model = CapsuleConceptualField(cfg).to(dtype)
            model.eval()
            batch = make_regime_a_batch(seed + 100, 12, content_dim=8, role_dim=6, dtype=dtype)
            raw, roles, mask = batch["raw"], batch["roles"], batch["mask"]
            qr = batch["query_roles"] if n_queries is not None else None
            with torch.no_grad():
                y0, a0 = model(raw, roles, mask, qr, details=True)

            # 1) Joint slot-permutation invariance / equivariance.
            perm_diffs = {k: 0.0 for k in ("logits", "field", "field_unbound", "z_cap", "decoded", "gamma")}
            for _ in range(8):
                pi = torch.tensor(rng.permutation(raw.shape[1]), dtype=torch.long)
                with torch.no_grad():
                    yp, ap = model(raw[:, pi], roles[:, pi], mask[:, pi], qr, details=True)
                perm_diffs["logits"] = max(perm_diffs["logits"], float((yp - y0).abs().max().item()))
                perm_diffs["field"] = max(perm_diffs["field"], float((ap["field"] - a0["field"]).abs().max().item()))
                perm_diffs["field_unbound"] = max(
                    perm_diffs["field_unbound"],
                    float((ap["field_unbound"] - a0["field_unbound"]).abs().max().item()),
                )
                perm_diffs["z_cap"] = max(perm_diffs["z_cap"], float((ap["z_cap"] - a0["z_cap"]).abs().max().item()))
                perm_diffs["decoded"] = max(
                    perm_diffs["decoded"], float((ap["decoded"] - a0["decoded"][:, pi]).abs().max().item())
                )
                perm_diffs["gamma"] = max(
                    perm_diffs["gamma"], float((ap["gamma"] - a0["gamma"][:, pi]).abs().max().item())
                )

            # 2) Simultaneous role-rotation equivariance / invariance (proper + improper O(R)).
            rot_diffs = {k: 0.0 for k in ("logits", "decoded", "gamma", "field_equiv", "field_unbound_equiv", "p_cap_equiv")}
            for idx_q in range(8):
                det = 1 if idx_q < 4 else -1
                q_mat = torch.tensor(_random_orthogonal(rng, 6, det=det), dtype=dtype)
                r_rot = roles @ q_mat.T
                qr_rot = qr @ q_mat.T if qr is not None else None
                with torch.no_grad():
                    yr, ar = model(raw, r_rot, mask, qr_rot, details=True)
                rot_diffs["logits"] = max(rot_diffs["logits"], float((yr - y0).abs().max().item()))
                rot_diffs["decoded"] = max(rot_diffs["decoded"], float((ar["decoded"] - a0["decoded"]).abs().max().item()))
                rot_diffs["gamma"] = max(rot_diffs["gamma"], float((ar["gamma"] - a0["gamma"]).abs().max().item()))
                rot_diffs["field_equiv"] = max(
                    rot_diffs["field_equiv"], float((ar["field"] - a0["field"] @ q_mat.T).abs().max().item())
                )
                rot_diffs["field_unbound_equiv"] = max(
                    rot_diffs["field_unbound_equiv"],
                    float((ar["field_unbound"] - a0["field_unbound"] @ q_mat.T).abs().max().item()),
                )
                rot_diffs["p_cap_equiv"] = max(
                    rot_diffs["p_cap_equiv"], float((ar["p_cap"] - a0["p_cap"] @ q_mat.T).abs().max().item())
                )

            # 3) Negative control: rotate roles WITHOUT rotating query_roles (queried mode only).
            neg_ctrl = None
            if qr is not None:
                q_mat = torch.tensor(_random_orthogonal(rng, 6, det=1), dtype=dtype)
                with torch.no_grad():
                    yn, an = model(raw, roles @ q_mat.T, mask, qr, details=True)
                neg_ctrl = {
                    "logits_max_diff": _round_float(float((yn - y0).abs().max().item()), 10),
                    "decoded_max_diff": _round_float(float((an["decoded"] - a0["decoded"]).abs().max().item()), 10),
                }

            # 4) Zero held-out target leakage audit (forward perturbations + autograd).
            leak_fwd = {k: 0.0 for k in ("decoded_masked", "logits", "field", "field_unbound", "res_obs", "gamma")}
            for scale_tag in ("zero", "pos_1e6", "neg_1e6", "gauss_100"):
                raw_p = raw.clone()
                if scale_tag == "zero":
                    raw_p[mask] = 0.0
                elif scale_tag == "pos_1e6":
                    raw_p[mask] = 1e6
                elif scale_tag == "neg_1e6":
                    raw_p[mask] = -1e6
                else:
                    raw_p[mask] = torch.tensor(rng.standard_normal(raw_p[mask].shape) * 100.0, dtype=dtype)
                with torch.no_grad():
                    yl, al = model(raw_p, roles, mask, qr, details=True)
                leak_fwd["decoded_masked"] = max(
                    leak_fwd["decoded_masked"], float((al["decoded"][mask] - a0["decoded"][mask]).abs().max().item())
                )
                leak_fwd["logits"] = max(leak_fwd["logits"], float((yl - y0).abs().max().item()))
                leak_fwd["field"] = max(leak_fwd["field"], float((al["field"] - a0["field"]).abs().max().item()))
                leak_fwd["field_unbound"] = max(
                    leak_fwd["field_unbound"],
                    float((al["field_unbound"] - a0["field_unbound"]).abs().max().item()),
                )
                leak_fwd["res_obs"] = max(leak_fwd["res_obs"], float((al["res_obs"] - a0["res_obs"]).abs().max().item()))
                leak_fwd["gamma"] = max(leak_fwd["gamma"], float((al["gamma"] - a0["gamma"]).abs().max().item()))

            # Autograd check on masked raw input.
            grad_norms = {}
            for target_name in ("decoded_masked", "logits", "field"):
                raw_g = raw.clone().detach().requires_grad_(True)
                yg, ag = model(raw_g, roles, mask, qr, details=True)
                if target_name == "decoded_masked":
                    scalar = ag["decoded"][mask].square().sum()
                elif target_name == "logits":
                    scalar = yg.square().sum()
                else:
                    scalar = ag["field"].square().sum()
                scalar.backward()
                assert raw_g.grad is not None
                grad_norms[target_name] = float(raw_g.grad[mask].abs().max().item())

            dtype_res[dtype_name] = {
                "slot_permutation_max_abs_diff": {k: float(f"{v:.3e}") for k, v in perm_diffs.items()},
                "role_rotation_max_abs_diff": {k: float(f"{v:.3e}") for k, v in rot_diffs.items()},
                "role_rotation_negative_control": neg_ctrl,
                "zero_leakage_forward_max_abs_diff": {k: float(f"{v:.3e}") for k, v in leak_fwd.items()},
                "zero_leakage_autograd_max_abs_grad": {k: float(f"{v:.3e}") for k, v in grad_norms.items()},
            }
        results[mode_name] = dtype_res
    return results


# --------------------------------------------------------------------------- #
# Section 2-4: multi-seed experiments across Regimes A, B, C
# --------------------------------------------------------------------------- #

def _regime_a_models(seed: int) -> dict[str, nn.Module]:
    cfg_cap = CapsuleConfig(
        content_dim=8, role_dim=6, rank=5, capsules=4, routing_iters=3,
        outputs=2, n_queries=1, ridge=1e-2, unbinding="gram",
        binding=True, residual_feedback=True, seed=seed,
    )
    cap = CapsuleConceptualField(cfg_cap)
    target_params = count_parameters(cap)
    target_macs = estimate_capsule_macs(cfg_cap, n_slots=5)
    h_hr = match_mean_control_hidden(target_params, 8, 6, 2, n_queries=1, use_role_query=False)
    h_mr = match_mean_control_hidden(target_params, 8, 6, 2, n_queries=1, use_role_query=True)
    h_mac = _match_mac_hidden(target_macs, 5, 8, 6, 2, n_queries=1, use_role_query=True)
    return {
        "capsule_gram": cap,
        "capsule_unbound": CapsuleConceptualField(
            CapsuleConfig(**{**cfg_cap.__dict__, "binding": False})
        ),
        "mean_hr_control": MeanDecoderControl(8, 6, 2, h_hr, n_queries=1, use_role_query=False, seed=seed + 100),
        "mean_role_control": MeanDecoderControl(8, 6, 2, h_mr, n_queries=1, use_role_query=True, seed=seed + 200),
        "mean_role_mac_control": MeanDecoderControl(8, 6, 2, h_mac, n_queries=1, use_role_query=True, seed=seed + 300),
    }


def _regime_b_models(seed: int) -> dict[str, nn.Module]:
    cfg_cap = CapsuleConfig(
        content_dim=8, role_dim=6, rank=5, capsules=4, routing_iters=3,
        outputs=2, n_queries=4, ridge=1e-2, unbinding="gram",
        binding=True, residual_feedback=True, seed=seed,
    )
    cap = CapsuleConceptualField(cfg_cap)
    target_params = count_parameters(cap)
    h_hr = match_mean_control_hidden(target_params, 8, 6, 2, n_queries=4, use_role_query=False)
    h_mr = match_mean_control_hidden(target_params, 8, 6, 2, n_queries=4, use_role_query=True)
    return {
        "capsule_gram": cap,
        "capsule_unbound": CapsuleConceptualField(
            CapsuleConfig(**{**cfg_cap.__dict__, "binding": False})
        ),
        "mean_hr_control": MeanDecoderControl(8, 6, 2, h_hr, n_queries=4, use_role_query=False, seed=seed + 100),
        "mean_role_control": MeanDecoderControl(8, 6, 2, h_mr, n_queries=4, use_role_query=True, seed=seed + 200),
    }


def _model_budget_table(models: dict[str, nn.Module], n_slots: int) -> dict[str, dict[str, int]]:
    table = {}
    for name, m in models.items():
        if isinstance(m, CapsuleConceptualField):
            macs = estimate_capsule_macs(m.config, n_slots)
        else:
            assert isinstance(m, MeanDecoderControl)
            macs = estimate_mean_control_macs(m, n_slots)
        table[name] = {"params": count_parameters(m), "estimated_macs": macs}
    return table


def _collapse_metrics(aux: dict[str, torch.Tensor]) -> dict[str, float]:
    field_flat = aux["field"].reshape(aux["field"].shape[0], -1)
    gram_eig = torch.linalg.eigvalsh(
        aux["gram_obs"].to(torch.float64)
        + 1e-2 * torch.eye(aux["gram_obs"].shape[-1], dtype=torch.float64)
    )
    cond = float((gram_eig.max(dim=-1).values / gram_eig.min(dim=-1).values.clamp_min(1e-12)).mean().item())
    return {
        "p_cap_eff_rank": _round_float(float(effective_rank(aux["p_cap"]).item())),
        "p_cap_offdiag_cos": _round_float(float(mean_offdiag_cosine(aux["p_cap"]).item())),
        "z_cap_eff_rank": _round_float(float(effective_rank(aux["z_cap"]).item())),
        "z_cap_offdiag_cos": _round_float(float(mean_offdiag_cosine(aux["z_cap"]).item())),
        "field_eff_rank": _round_float(float(effective_rank(aux["field"]).item())),
        "batch_field_offdiag_cos": _round_float(float(mean_offdiag_cosine(field_flat.unsqueeze(0)).item())),
        "gram_cond_mean": _round_float(cond),
        "routing_entropy_final": _round_float(aux["history"][-1]["routing_entropy_norm"]),
    }


def _evaluate_claim(
    cap_scores: list[float],
    ctrl_scores: list[float],
    *,
    higher_is_better: bool,
    min_margin: float = 0.05,
) -> dict[str, Any]:
    diff = np.asarray(cap_scores, dtype=np.float64) - np.asarray(ctrl_scores, dtype=np.float64)
    signed = diff if higher_is_better else -diff
    mean_gain = float(signed.mean())
    min_gain = float(signed.min())
    retained = mean_gain >= min_margin and min_gain > 0.0
    return {
        "mean_signed_advantage": _round_float(mean_gain),
        "min_signed_advantage": _round_float(min_gain),
        "metric_direction": "higher_is_better" if higher_is_better else "lower_is_better",
        "min_margin": min_margin,
        "role_identification_claim": "supported" if retained else "dropped_no_gain_vs_mean_control",
    }


def run_regime_a() -> dict[str, Any]:
    q_train = _fixed_orthogonal(22021001, 6)
    q_novel = _fixed_orthogonal(22021002, 6)
    arm_names = list(_regime_a_models(A02_SEEDS[0]).keys())
    budget = _model_budget_table(_regime_a_models(A02_SEEDS[0]), n_slots=5)

    split_metrics: dict[str, dict[str, dict[str, list[float]]]] = {
        sp: {a: {"acc": [], "masked_mse": [], "masked_cosine": [], "masked_r2": [], "obs_mse": []} for a in arm_names}
        for sp in ("id_test", "novel_rotation", "novel_content_scale")
    }
    interventions: dict[str, list[float]] = {
        "do_overwrite_delta_logits_l2": [],
        "do_overwrite_delta_decoded_l2": [],
        "do_overwrite_action_flip_rate": [],
        "swap_delta_logits_l2": [],
        "swap_delta_decoded_l2": [],
        "swap_action_flip_rate": [],
        "swap_tracks_swapped_label_acc": [],
        "swap_retains_orig_label_rate": [],
    }
    collapse_rows: list[dict[str, float]] = []
    routing_history_rows: list[list[dict[str, Any]]] = []
    ablation_scores: dict[str, dict[str, list[float]]] = {
        k: {"novel_acc": [], "novel_masked_mse": [], "novel_masked_r2": []}
        for k in ("iters_1", "iters_3_no_res", "adjoint_unbinding", "iters_3_full")
    }

    collapsed_ctrl_rows: list[dict[str, float]] = []
    for seed in A02_SEEDS:
        train_b = make_regime_a_batch(seed + 1000, 128, rot_matrix=q_train)
        tests = {
            "id_test": make_regime_a_batch(seed + 2000, 128, rot_matrix=q_train),
            "novel_rotation": make_regime_a_batch(seed + 3000, 128, rot_matrix=q_novel),
            "novel_content_scale": make_regime_a_batch(seed + 4000, 128, rot_matrix=q_novel, content_scale=1.5),
        }
        models = _regime_a_models(seed)
        for name, model in models.items():
            _train_model(model, train_b, steps=220, lr=1.2e-2, rec_weight=1.0, cls_weight=1.0)
            for sp, tb in tests.items():
                ev = _eval_model(model, tb)
                for mkey in ("acc", "masked_mse", "masked_cosine", "masked_r2", "obs_mse"):
                    split_metrics[sp][name][mkey].append(ev[mkey])
                if name == "capsule_gram" and sp == "novel_rotation":
                    collapse_rows.append(_collapse_metrics(ev["aux"]))
                    routing_history_rows.append(ev["aux"]["history"])

        # Causal role intervention on trained capsule_gram (SEPARATED from recovery error).
        cap = models["capsule_gram"]
        tb = tests["novel_rotation"]
        with torch.no_grad():
            y0, a0 = cap(tb["raw"], tb["roles"], tb["mask"], tb["query_roles"], details=True)
            p0 = y0.argmax(dim=-1)
            m = tb["mask"]
            d0 = a0["decoded"][m]
            b_idx = torch.arange(tb["raw"].shape[0])

            # Intervention 1: do(role_target <- role_alt) (overwrite).
            r_ow = tb["roles"].clone()
            r_ow[b_idx, tb["target_idx"]] = tb["roles"][b_idx, tb["alt_idx"]]
            y_ow, a_ow = cap(tb["raw"], r_ow, tb["mask"], tb["query_roles"], details=True)
            interventions["do_overwrite_delta_logits_l2"].append(float((y_ow - y0).norm(dim=-1).mean().item()))
            interventions["do_overwrite_delta_decoded_l2"].append(float((a_ow["decoded"][m] - d0).norm(dim=-1).mean().item()))
            interventions["do_overwrite_action_flip_rate"].append(float((y_ow.argmax(dim=-1) != p0).to(torch.float64).mean().item()))

            # Intervention 2: swap(role_target, role_alt).
            r_sw = tb["roles"].clone()
            r_sw[b_idx, tb["target_idx"]] = tb["roles"][b_idx, tb["alt_idx"]]
            r_sw[b_idx, tb["alt_idx"]] = tb["roles"][b_idx, tb["target_idx"]]
            y_sw, a_sw = cap(tb["raw"], r_sw, tb["mask"], tb["query_roles"], details=True)
            p_sw = y_sw.argmax(dim=-1)
            interventions["swap_delta_logits_l2"].append(float((y_sw - y0).norm(dim=-1).mean().item()))
            interventions["swap_delta_decoded_l2"].append(float((a_sw["decoded"][m] - d0).norm(dim=-1).mean().item()))
            interventions["swap_action_flip_rate"].append(float((p_sw != p0).to(torch.float64).mean().item()))
            interventions["swap_tracks_swapped_label_acc"].append(
                float((p_sw == tb["swapped_labels"]).to(torch.float64).mean().item())
            )
            interventions["swap_retains_orig_label_rate"].append(
                float((p_sw == tb["labels"]).to(torch.float64).mean().item())
            )

            # Deliberately collapsed control: identical constant role across all slots.
            r_const = tb["roles"][:, :1, :].expand_as(tb["roles"]).clone()
            _, a_col = cap(tb["raw"], r_const, tb["mask"], tb["query_roles"], details=True)
            collapsed_ctrl_rows.append(_collapse_metrics(a_col))

        # Routing & unbinding ablations.
        base_kw = dict(content_dim=8, role_dim=6, rank=5, capsules=4, outputs=2, n_queries=1, ridge=1e-2, seed=seed)
        ab_defs = {
            "iters_1": CapsuleConfig(**base_kw, routing_iters=1, residual_feedback=True, unbinding="gram"),
            "iters_3_no_res": CapsuleConfig(**base_kw, routing_iters=3, residual_feedback=False, unbinding="gram"),
            "adjoint_unbinding": CapsuleConfig(**base_kw, routing_iters=3, residual_feedback=True, unbinding="adjoint"),
            "iters_3_full": CapsuleConfig(**base_kw, routing_iters=3, residual_feedback=True, unbinding="gram"),
        }
        for ab_name, ab_cfg in ab_defs.items():
            ab_m = CapsuleConceptualField(ab_cfg)
            _train_model(ab_m, train_b, steps=220, lr=1.2e-2, rec_weight=1.0, cls_weight=1.0)
            ev = _eval_model(ab_m, tb)
            ablation_scores[ab_name]["novel_acc"].append(ev["acc"])
            ablation_scores[ab_name]["novel_masked_mse"].append(ev["masked_mse"])
            ablation_scores[ab_name]["novel_masked_r2"].append(ev["masked_r2"])

    # Aggregate routing history per iter.
    routing_summary = []
    for it in range(3):
        routing_summary.append(
            {
                "iter": it,
                "obs_mse": _stats([h[it]["obs_mse"] for h in routing_history_rows]),
                "routing_entropy_norm": _stats([h[it]["routing_entropy_norm"] for h in routing_history_rows]),
                "field_norm": _stats([h[it]["field_norm"] for h in routing_history_rows]),
            }
        )

    return {
        "budget": budget,
        "held_out_target_recovery": {
            sp: {
                name: {mk: _stats(vals[mk]) for mk in ("masked_mse", "masked_cosine", "masked_r2", "obs_mse")}
                for name, vals in sp_d.items()
            }
            for sp, sp_d in split_metrics.items()
        },
        "action_accuracy": {
            sp: {name: _stats(vals["acc"]) for name, vals in sp_d.items()}
            for sp, sp_d in split_metrics.items()
        },
        "causal_role_intervention": {k: _stats(v) for k, v in interventions.items()},
        "collapse_diagnostics_novel_rotation": {
            k: _stats([r[k] for r in collapse_rows]) for k in collapse_rows[0]
        },
        "collapse_negative_control_constant_roles": {
            k: _stats([r[k] for r in collapsed_ctrl_rows]) for k in collapsed_ctrl_rows[0]
        },
        "routing_iteration_history": routing_summary,
        "routing_and_unbinding_ablations": {
            k: {mk: _stats(mv) for mk, mv in d.items()} for k, d in ablation_scores.items()
        },
        "claims_novel_rotation": {
            "masked_r2_vs_mean_hr": _evaluate_claim(
                split_metrics["novel_rotation"]["capsule_gram"]["masked_r2"],
                split_metrics["novel_rotation"]["mean_hr_control"]["masked_r2"],
                higher_is_better=True,
                min_margin=0.10,
            ),
            "masked_r2_vs_mean_role": _evaluate_claim(
                split_metrics["novel_rotation"]["capsule_gram"]["masked_r2"],
                split_metrics["novel_rotation"]["mean_role_control"]["masked_r2"],
                higher_is_better=True,
                min_margin=0.10,
            ),
            "masked_r2_vs_mean_role_mac": _evaluate_claim(
                split_metrics["novel_rotation"]["capsule_gram"]["masked_r2"],
                split_metrics["novel_rotation"]["mean_role_mac_control"]["masked_r2"],
                higher_is_better=True,
                min_margin=0.10,
            ),
            "action_acc_vs_mean_role": _evaluate_claim(
                split_metrics["novel_rotation"]["capsule_gram"]["acc"],
                split_metrics["novel_rotation"]["mean_role_control"]["acc"],
                higher_is_better=True,
                min_margin=0.10,
            ),
        },
    }


def run_regime_b() -> dict[str, Any]:
    q_train = _fixed_orthogonal(22022001, 6)
    q_novel = _fixed_orthogonal(22022002, 6)
    arm_names = list(_regime_b_models(A02_SEEDS[0]).keys())
    budget = _model_budget_table(_regime_b_models(A02_SEEDS[0]), n_slots=4)
    split_acc = {sp: {a: [] for a in arm_names} for sp in ("id_test", "novel_rotation")}
    interventions = {
        "swap_u_v_delta_logits_l2": [],
        "swap_u_v_flip_rate_when_u_ne_v": [],
        "swap_u_v_tracks_swapped_label_acc": [],
        "swap_u_v_retains_orig_label_rate_when_u_ne_v": [],
    }

    for seed in A02_SEEDS:
        train_b = make_regime_b_batch(seed + 5000, 160, rot_matrix=q_train)
        tests = {
            "id_test": make_regime_b_batch(seed + 6000, 128, rot_matrix=q_train),
            "novel_rotation": make_regime_b_batch(seed + 7000, 128, rot_matrix=q_novel),
        }
        models = _regime_b_models(seed)
        for name, model in models.items():
            _train_model(model, train_b, steps=260, lr=1.2e-2, rec_weight=0.0, cls_weight=1.0)
            for sp, tb in tests.items():
                split_acc[sp][name].append(_eval_model(model, tb)["acc"])

        cap = models["capsule_gram"]
        tb = tests["novel_rotation"]
        with torch.no_grad():
            y0 = cap(tb["raw"], tb["roles"], tb["mask"], tb["query_roles"])
            p0 = y0.argmax(dim=-1)
            r_sw = tb["roles"].clone()
            r_sw[:, 1] = tb["roles"][:, 2]
            r_sw[:, 2] = tb["roles"][:, 1]
            y_sw = cap(tb["raw"], r_sw, tb["mask"], tb["query_roles"])
            p_sw = y_sw.argmax(dim=-1)
            u_ne_v = tb["u_ne_v"]
            interventions["swap_u_v_delta_logits_l2"].append(float((y_sw - y0).norm(dim=-1).mean().item()))
            interventions["swap_u_v_flip_rate_when_u_ne_v"].append(
                float((p_sw[u_ne_v] != p0[u_ne_v]).to(torch.float64).mean().item())
            )
            interventions["swap_u_v_tracks_swapped_label_acc"].append(
                float((p_sw == tb["swapped_labels"]).to(torch.float64).mean().item())
            )
            interventions["swap_u_v_retains_orig_label_rate_when_u_ne_v"].append(
                float((p_sw[u_ne_v] == tb["labels"][u_ne_v]).to(torch.float64).mean().item())
            )

    return {
        "budget": budget,
        "action_accuracy": {sp: {n: _stats(v) for n, v in d.items()} for sp, d in split_acc.items()},
        "causal_role_intervention": {k: _stats(v) for k, v in interventions.items()},
        "claims_novel_rotation": {
            "action_acc_vs_mean_hr": _evaluate_claim(
                split_acc["novel_rotation"]["capsule_gram"],
                split_acc["novel_rotation"]["mean_hr_control"],
                higher_is_better=True,
                min_margin=0.10,
            ),
            "action_acc_vs_mean_role": _evaluate_claim(
                split_acc["novel_rotation"]["capsule_gram"],
                split_acc["novel_rotation"]["mean_role_control"],
                higher_is_better=True,
                min_margin=0.10,
            ),
            "action_acc_vs_unbound": _evaluate_claim(
                split_acc["novel_rotation"]["capsule_gram"],
                split_acc["novel_rotation"]["capsule_unbound"],
                higher_is_better=True,
                min_margin=0.10,
            ),
        },
    }


def run_regime_c() -> dict[str, Any]:
    q_train = _fixed_orthogonal(22023001, 6)
    q_novel = _fixed_orthogonal(22023002, 6)
    arm_names = list(_regime_a_models(A02_SEEDS[0]).keys())
    budget = _model_budget_table(_regime_a_models(A02_SEEDS[0]), n_slots=5)
    split_metrics: dict[str, dict[str, dict[str, list[float]]]] = {
        sp: {a: {"acc": [], "masked_mse": [], "masked_cosine": [], "masked_r2": [], "obs_mse": []} for a in arm_names}
        for sp in ("id_test", "novel_rotation")
    }
    for seed in A02_SEEDS:
        train_b = make_regime_c_batch(seed + 8000, 128, rot_matrix=q_train)
        tests = {
            "id_test": make_regime_c_batch(seed + 9000, 128, rot_matrix=q_train),
            "novel_rotation": make_regime_c_batch(seed + 9500, 128, rot_matrix=q_novel),
        }
        models = _regime_a_models(seed)
        for name, model in models.items():
            _train_model(model, train_b, steps=220, lr=1.2e-2, rec_weight=1.0, cls_weight=1.0)
            for sp, tb in tests.items():
                ev = _eval_model(model, tb)
                for mkey in ("acc", "masked_mse", "masked_cosine", "masked_r2", "obs_mse"):
                    split_metrics[sp][name][mkey].append(ev[mkey])

    return {
        "budget": budget,
        "held_out_target_recovery": {
            sp: {
                name: {mk: _stats(vals[mk]) for mk in ("masked_mse", "masked_cosine", "masked_r2", "obs_mse")}
                for name, vals in sp_d.items()
            }
            for sp, sp_d in split_metrics.items()
        },
        "action_accuracy": {
            sp: {name: _stats(vals["acc"]) for name, vals in sp_d.items()}
            for sp, sp_d in split_metrics.items()
        },
        "claims_novel_rotation": {
            "masked_r2_vs_mean_hr": _evaluate_claim(
                split_metrics["novel_rotation"]["capsule_gram"]["masked_r2"],
                split_metrics["novel_rotation"]["mean_hr_control"]["masked_r2"],
                higher_is_better=True,
                min_margin=0.02,
            ),
            "action_acc_vs_mean_hr": _evaluate_claim(
                split_metrics["novel_rotation"]["capsule_gram"]["acc"],
                split_metrics["novel_rotation"]["mean_hr_control"]["acc"],
                higher_is_better=True,
                min_margin=0.02,
            ),
        },
    }


def build_intervention_report() -> dict[str, Any]:
    """Run all deterministic A02 checks and return a JSON-serializable report."""
    _configure_cpu_determinism()
    disjoint = verify_seed_disjointness()
    sym = evaluate_symmetries_and_leakage()
    reg_a = run_regime_a()
    reg_b = run_regime_b()
    reg_c = run_regime_c()
    return {
        "schema": "clipr-a02-intervention/1",
        "node": "A02",
        "default_policy": policies.DEFAULT,
        "default_style": policies.DEFAULT_STYLE,
        "research_only": True,
        "seed_audit": disjoint,
        "replaces_hr_shortcut_note": (
            "v1.0.0 board.held_out/model.held_out computes a linear map of the role-blind mean of "
            "other positions; clipr_net.capsule.CapsuleConceptualField decodes masked raw slots "
            "from the low-rank content x role Conceptual Field and feeds only unmasked observed "
            "residuals into subsequent routing iterations."
        ),
        "symmetries_and_leakage": sym,
        "regime_a_role_bound_retrieval": reg_a,
        "regime_b_mux_role_exchange": reg_b,
        "regime_c_mean_sufficient_control": reg_c,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    report = build_intervention_report()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    args.out.write_text(text, encoding="utf-8")
    print(f"wrote {args.out} ({len(text.encode('utf-8'))} bytes)")


if __name__ == "__main__":
    main()
