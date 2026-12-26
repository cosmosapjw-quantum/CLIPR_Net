"""A03 research study: decouple G_latent(x) and G_comp DAG with sparse-kernel audit.

Evaluates on deterministic single-threaded CPU seeds disjoint from v1.0.0,
J01-J08, and A02:
1. CompGraphSpec topology summaries for fixed_chain, fixed_resnet, randwire_ws,
   randwire_dag, and rewired_comp.
2. Kernel-hook execution audit recording
   (edges_executed, edges_possible, rows_executed, rows_possible, dense_mask_bypass)
   across sparse top-k, row pruning (50%, 25%, 0%), k=0, T=0, selective vs full
   Self-Attention, fixed ring, and a synthetic dense-compute-then-mask detector
   negative control.
3. Pruned-row forward perturbation and autograd gradient isolation (exact 0.0).
4. Three synthetic regimes testing both dynamic necessity and fixed-graph sufficiency:
   - cond_2hop_dynamic: 2-hop conditional pointer lookup (balanced values)
   - local_fixed_sufficient: circular adjacent product (fixed local graph suffices)
   - static_longrange_fixed: fixed antipodal pairs (fixed non-local graph suffices)
5. Trained-model causal ablations over weights, G_comp wiring, G_latent(x) edges,
   rewiring mode, and iteration count (0/1/2/3).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from clipr_net import policies
from clipr_net.alin import (
    ALINConfig,
    ALINModel,
    InterventionSpec,
    build_comp_graph,
    count_parameters,
    detect_dense_mask_bypass,
    verify_no_dense_mask_bypass,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRACE_OUT = ROOT / "production" / "evidence" / "A03" / "graph_trace.json"
DEFAULT_CSV_OUT = ROOT / "production" / "evidence" / "A03" / "ablation.csv"

# Disjoint 2203xxxx seed registry (never overlapping v1.0.0, J01-J08, or A02).
A03_AUDIT_SEED = 22030011
A03_SEEDS = (22030101, 22030102, 22030103)
A03_COMP_SEED = 22031001
A03_COMP_REWIRE_SEED = 22031009
A03_LATENT_SEED = 22032001

CSV_FIELDS = [
    "regime",
    "experiment_type",
    "variant",
    "comp_wiring",
    "local_encoder",
    "latent_mode",
    "rewire_each_step",
    "top_k",
    "latent_iters",
    "seed",
    "params",
    "accuracy",
    "loss",
    "edges_executed_eval",
    "edges_possible_eval",
    "rows_executed_eval",
    "rows_possible_eval",
    "edge_exec_ratio",
    "comp_edges_executed_eval",
    "router_scores_eval",
    "dense_mask_bypass",
    "notes",
]


def _configure_cpu_determinism() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def _r(val: float, digits: int = 6) -> float:
    return round(float(val), digits)


def _stats(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": _r(float(arr.mean())),
        "std": _r(float(arr.std(ddof=1)) if arr.size > 1 else 0.0),
        "min": _r(float(arr.min())),
        "max": _r(float(arr.max())),
    }


def verify_seed_disjointness() -> dict[str, Any]:
    """Check A03 seeds against J01-J06 stream seeds, A02 seeds, and v1.0.0 9001..9128."""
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

    a02_seeds: set[int] = set()
    a02_path = ROOT / "production" / "evidence" / "A02" / "intervention.json"
    if a02_path.is_file():
        checked.append("production/evidence/A02/intervention.json")
        a02_data = json.loads(a02_path.read_text(encoding="utf-8"))
        for s in a02_data.get("seed_audit", {}).get("a02_seeds", []):
            if isinstance(s, int):
                a02_seeds.add(s)

    a03_all = {A03_AUDIT_SEED, *A03_SEEDS, A03_COMP_SEED, A03_COMP_REWIRE_SEED, A03_LATENT_SEED}
    j_collisions = sorted(a03_all & prior_seeds)
    a02_collisions = sorted(a03_all & a02_seeds)
    v1_overlap = sorted(s for s in a03_all if 9001 <= s <= 9128)
    return {
        "a03_seeds": sorted(a03_all),
        "checked_files": checked,
        "prior_stream_seed_count": len(prior_seeds),
        "a02_seed_count": len(a02_seeds),
        "j_collisions": j_collisions,
        "a02_collisions": a02_collisions,
        "v1_overlap": v1_overlap,
        "ok": len(j_collisions) == 0 and len(a02_collisions) == 0 and len(v1_overlap) == 0,
    }


def make_cond2hop_data(n_samples: int, seed: int, n_sites: int = 6) -> tuple[torch.Tensor, torch.Tensor]:
    """2-hop conditional pointer lookup on N=6 sites with balanced values (mean=0)."""
    rng = np.random.default_rng(seed)
    codes = np.vstack([np.eye(3), -np.eye(3)]).astype(np.float32)
    x = np.zeros((n_samples, 12, 1, n_sites), dtype=np.float32)
    y = np.zeros(n_samples, dtype=np.int64)
    for i in range(n_samples):
        keys = codes[rng.permutation(n_sites)]
        slots = rng.permutation(n_sites)
        root, pa, ppos = int(slots[0]), int(slots[1]), int(slots[2])
        pos_key = keys[ppos]
        pneg = int(np.argmax(keys @ (-pos_key)))
        b = 1.0 if rng.random() < 0.5 else -1.0
        v_pos = 1.0 if rng.random() < 0.5 else -1.0
        others = [j for j in range(n_sites) if j not in (ppos, pneg)]
        ovals = np.array([1.0, 1.0, -1.0, -1.0], dtype=np.float32)
        rng.shuffle(ovals)
        vals = np.zeros(n_sites, dtype=np.float32)
        vals[ppos] = v_pos
        vals[pneg] = -v_pos
        for idx_o, slot in enumerate(others):
            vals[slot] = ovals[idx_o]
        x[i, 0:3, 0, :] = keys.T
        x[i, 3:6, 0, root] = keys[pa]
        x[i, 6:9, 0, root] = pos_key
        x[i, 9, 0, pa] = b
        x[i, 10, 0, :] = vals
        x[i, 11, 0, root] = 1.0
        target_val = v_pos if b > 0 else -v_pos
        y[i] = 1 if target_val > 0 else 0
    return torch.from_numpy(x), torch.from_numpy(y)


def make_local_fixed_data(n_samples: int, seed: int, n_sites: int = 6) -> tuple[torch.Tensor, torch.Tensor]:
    """Circular adjacent product task (continuous N(0,1)) where a fixed local graph suffices."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n_samples, 2, 1, n_sites)).astype(np.float32)
    score = (x[:, 0, 0, :] * np.roll(x[:, 1, 0, :], -1, axis=1)).sum(axis=1)
    y = (score > 0.0).astype(np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)


def make_static_longrange_data(n_samples: int, seed: int, n_sites: int = 6) -> tuple[torch.Tensor, torch.Tensor]:
    """Fixed antipodal pair product task (continuous N(0,1)) where a fixed non-local graph suffices."""
    rng = np.random.default_rng(seed)
    half = n_sites // 2
    x = rng.standard_normal((n_samples, 1, 1, n_sites)).astype(np.float32)
    score = (x[:, 0, 0, :half] * x[:, 0, 0, half:]).sum(axis=1)
    y = (score > 0.0).astype(np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)


def _train_model(
    cfg: ALINConfig,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    *,
    epochs: int,
    batch_size: int = 64,
    lr: float = 6e-3,
    train_seed: int,
) -> ALINModel:
    model = ALINModel(cfg)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    gen = torch.Generator(device="cpu").manual_seed(train_seed)
    n_tr = len(x_tr)
    for _ in range(epochs):
        perm = torch.randperm(n_tr, generator=gen)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad()
            logits = model(x_tr[idx])
            loss = F.cross_entropy(logits, y_tr[idx])
            loss.backward()
            opt.step()
    model.eval()
    return model


def _eval_model(
    model: ALINModel,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    *,
    intervention: InterventionSpec | None = None,
    record_trace: bool = False,
) -> tuple[float, float, dict[str, Any]]:
    with torch.no_grad():
        logits, stats = model(x_te, intervention=intervention, return_stats=True, record_trace=record_trace)
        verify_no_dense_mask_bypass(stats)
        loss = float(F.cross_entropy(logits, y_te).item())
        acc = float((logits.argmax(dim=-1) == y_te).float().mean().item())
    return acc, loss, stats.to_dict(include_trace=record_trace)


def _row_dict(
    *,
    regime: str,
    experiment_type: str,
    variant: str,
    cfg: ALINConfig,
    seed: int,
    params: int,
    acc: float,
    loss: float,
    st: dict[str, Any],
    rewire_override: bool | None = None,
    top_k_override: int | None = None,
    iters_override: int | None = None,
    notes: str = "",
) -> dict[str, Any]:
    return {
        "regime": regime,
        "experiment_type": experiment_type,
        "variant": variant,
        "comp_wiring": cfg.comp_wiring,
        "local_encoder": cfg.local_encoder,
        "latent_mode": cfg.latent_mode,
        "rewire_each_step": cfg.rewire_each_step if rewire_override is None else rewire_override,
        "top_k": cfg.top_k if top_k_override is None else top_k_override,
        "latent_iters": cfg.latent_iters if iters_override is None else iters_override,
        "seed": seed,
        "params": params,
        "accuracy": _r(acc),
        "loss": _r(loss),
        "edges_executed_eval": st["edges_executed"],
        "edges_possible_eval": st["edges_possible"],
        "rows_executed_eval": st["rows_executed"],
        "rows_possible_eval": st["rows_possible"],
        "edge_exec_ratio": st["edge_exec_ratio"],
        "comp_edges_executed_eval": st["comp_edges_executed"],
        "router_scores_eval": st["router_scores_computed"],
        "dense_mask_bypass": st["dense_mask_bypass"],
        "notes": notes,
    }


def _run_execution_audit() -> dict[str, Any]:
    """Verify sparse kernel hook counts, row pruning, trace, and leak isolation."""
    x_sample, _ = make_cond2hop_data(16, A03_AUDIT_SEED + 7, n_sites=6)
    base_cfg = ALINConfig(
        in_channels=12,
        height=1,
        width=6,
        outputs=2,
        hidden=16,
        msg_hidden=16,
        comp_wiring="randwire_ws",
        comp_nodes=6,
        latent_mode="dynamic_topk",
        top_k=2,
        latent_iters=3,
        rewire_each_step=True,
        seed=A03_AUDIT_SEED,
        comp_seed=A03_COMP_SEED,
        latent_seed=A03_LATENT_SEED,
    )
    model = ALINModel(base_cfg)
    model.eval()
    cases: dict[str, Any] = {}

    def _rec(name: str, m: ALINModel, iv: InterventionSpec | None = None, trace: bool = False) -> None:
        with torch.no_grad():
            _, st = m(x_sample, intervention=iv, return_stats=True, record_trace=trace)
            verify_no_dense_mask_bypass(st)
        cases[name] = st.to_dict(include_trace=trace)

    _rec("ws_dyn_k2_t3_full_rows", model, trace=True)
    _rec("ws_dyn_k2_t1_full_rows", model, InterventionSpec(latent_iters_override=1))
    _rec("ws_dyn_k2_t0_full_rows", model, InterventionSpec(latent_iters_override=0))
    _rec("ws_dyn_k0_t3_full_rows", model, InterventionSpec(top_k_override=0))
    mask_50 = torch.tensor([i % 2 == 0 for i in range(16)], dtype=torch.bool)
    mask_25 = torch.tensor([i % 4 == 0 for i in range(16)], dtype=torch.bool)
    mask_0 = torch.zeros(16, dtype=torch.bool)
    _rec("ws_dyn_k2_t3_rows_50pct", model, InterventionSpec(row_mask=mask_50))
    _rec("ws_dyn_k2_t3_rows_25pct", model, InterventionSpec(row_mask=mask_25))
    _rec("ws_dyn_k2_t3_rows_0pct", model, InterventionSpec(row_mask=mask_0))

    # Selective Self-Attention vs Full Self-Attention (allow_self=True).
    sel_cfg = base_cfg.with_(latent_mode="self_attention", top_k=2, allow_self=True)
    full_cfg = base_cfg.with_(latent_mode="self_attention", top_k=6, allow_self=True)
    _rec("sel_attn_k2_t3", ALINModel(sel_cfg).eval())
    _rec("full_attn_k6_t3", ALINModel(full_cfg).eval())

    # Fixed ring sparse control.
    ring_cfg = base_cfg.with_(latent_mode="fixed_ring", top_k=2, latent_iters=2)
    _rec("fixed_ring_k2_t2", ALINModel(ring_cfg).eval())

    # Negative control verifying detect_dense_mask_bypass catches dense compute-then-mask.
    neg_ctrl_edges = detect_dense_mask_bypass(
        hook_edges_executed=1440,
        expected_selected_edges=576,
        edges_possible=1440,
        hook_rows_executed=16,
        expected_active_rows=16,
        rows_possible=16,
    )
    neg_ctrl_rows = detect_dense_mask_bypass(
        hook_edges_executed=576,
        expected_selected_edges=576,
        edges_possible=1440,
        hook_rows_executed=16,
        expected_active_rows=8,
        rows_possible=16,
    )

    # Pruned-row perturbation and autograd gradient isolation checks.
    active = torch.tensor([0, 2, 4, 6, 8, 10, 12, 14], dtype=torch.long)
    pruned = torch.tensor([1, 3, 5, 7, 9, 11, 13, 15], dtype=torch.long)
    x_alt = x_sample.clone()
    x_alt[pruned] = x_alt[pruned] + 1e5
    with torch.no_grad():
        out_a, st_a = model(x_sample, intervention=InterventionSpec(row_mask=active), return_stats=True)
        out_b, st_b = model(x_alt, intervention=InterventionSpec(row_mask=active), return_stats=True)
    fwd_diff = float((out_a[active] - out_b[active]).abs().max().item())

    x_grad = x_sample.clone().detach().requires_grad_(True)
    out_g = model(x_grad, intervention=InterventionSpec(row_mask=active))
    out_g[active].sum().backward()
    assert x_grad.grad is not None
    grad_leak = float(x_grad.grad[pruned].abs().max().item())

    return {
        "cases": cases,
        "dense_mask_detector_negative_control": {
            "dense_edges_flagged": neg_ctrl_edges,
            "unpruned_rows_flagged": neg_ctrl_rows,
        },
        "pruned_row_isolation": {
            "active_rows": active.tolist(),
            "pruned_rows": pruned.tolist(),
            "active_out_max_abs_diff_under_1e5_pruned_shift": fwd_diff,
            "pruned_input_max_abs_grad_from_active_loss": grad_leak,
            "rows_executed": st_a.rows_executed,
            "rows_possible": st_a.rows_possible,
            "edges_executed": st_a.edges_executed,
            "edges_possible": st_a.edges_possible,
            "dense_mask_bypass": st_a.dense_mask_bypass or st_b.dense_mask_bypass,
        },
    }


def _regime_variants(regime: str, c_in: int, n_sites: int) -> list[tuple[str, ALINConfig]]:
    base = dict(
        in_channels=c_in,
        height=1,
        width=n_sites,
        outputs=2,
        hidden=24,
        msg_hidden=24,
        comp_nodes=6,
        comp_seed=A03_COMP_SEED,
        latent_seed=A03_LATENT_SEED,
    )
    if regime == "cond_2hop_dynamic":
        return [
            ("ws_lin_dyn_t3_rew", ALINConfig(**base, local_encoder="linear", comp_wiring="randwire_ws", latent_mode="dynamic_topk", top_k=2, latent_iters=3, rewire_each_step=True)),
            ("ws_lin_dyn_t3_norew", ALINConfig(**base, local_encoder="linear", comp_wiring="randwire_ws", latent_mode="dynamic_topk", top_k=2, latent_iters=3, rewire_each_step=False)),
            ("ws_lin_dyn_t2_rew", ALINConfig(**base, local_encoder="linear", comp_wiring="randwire_ws", latent_mode="dynamic_topk", top_k=2, latent_iters=2, rewire_each_step=True)),
            ("ws_lin_dyn_t1", ALINConfig(**base, local_encoder="linear", comp_wiring="randwire_ws", latent_mode="dynamic_topk", top_k=2, latent_iters=1, rewire_each_step=True)),
            ("ws_lin_dyn_t0", ALINConfig(**base, local_encoder="linear", comp_wiring="randwire_ws", latent_mode="none", top_k=0, latent_iters=0, rewire_each_step=True)),
            ("chain_lin_dyn_t3_rew", ALINConfig(**base, local_encoder="linear", comp_wiring="fixed_chain", latent_mode="dynamic_topk", top_k=2, latent_iters=3, rewire_each_step=True)),
            ("rescomp_lin_dyn_t3_rew", ALINConfig(**base, local_encoder="linear", comp_wiring="fixed_resnet", latent_mode="dynamic_topk", top_k=2, latent_iters=3, rewire_each_step=True)),
            ("ws_resnet_dyn_t3_rew", ALINConfig(**base, local_encoder="resnet", comp_wiring="randwire_ws", latent_mode="dynamic_topk", top_k=2, latent_iters=3, rewire_each_step=True)),
            ("ws_cnn_dyn_t3_rew", ALINConfig(**base, local_encoder="cnn", comp_wiring="randwire_ws", latent_mode="dynamic_topk", top_k=2, latent_iters=3, rewire_each_step=True)),
            ("ws_lin_fixed_ring_t3", ALINConfig(**base, local_encoder="linear", comp_wiring="randwire_ws", latent_mode="fixed_ring", top_k=2, latent_iters=3, rewire_each_step=False)),
            ("ws_lin_fixed_all_t1", ALINConfig(**base, local_encoder="linear", comp_wiring="randwire_ws", latent_mode="fixed_all", top_k=n_sites - 1, latent_iters=1, rewire_each_step=False)),
            ("ws_lin_sel_attn_k2_t3", ALINConfig(**base, local_encoder="linear", comp_wiring="randwire_ws", latent_mode="self_attention", top_k=2, latent_iters=3, rewire_each_step=True, allow_self=True)),
            ("ws_lin_full_attn_t3", ALINConfig(**base, local_encoder="linear", comp_wiring="randwire_ws", latent_mode="self_attention", top_k=n_sites, latent_iters=3, rewire_each_step=True, allow_self=True)),
        ]
    if regime == "local_fixed_sufficient":
        return [
            ("ws_resnet_none_t0", ALINConfig(**base, local_encoder="resnet", comp_wiring="randwire_ws", latent_mode="none", top_k=0, latent_iters=0, rewire_each_step=False)),
            ("ws_cnn_none_t0", ALINConfig(**base, local_encoder="cnn", comp_wiring="randwire_ws", latent_mode="none", top_k=0, latent_iters=0, rewire_each_step=False)),
            ("chain_resnet_none_t0", ALINConfig(**base, local_encoder="resnet", comp_wiring="fixed_chain", latent_mode="none", top_k=0, latent_iters=0, rewire_each_step=False)),
            ("ws_lin_fixed_ring_t1", ALINConfig(**base, local_encoder="linear", comp_wiring="randwire_ws", latent_mode="fixed_ring", top_k=2, latent_iters=1, rewire_each_step=False)),
            ("ws_lin_dyn_t2_rew", ALINConfig(**base, local_encoder="linear", comp_wiring="randwire_ws", latent_mode="dynamic_topk", top_k=2, latent_iters=2, rewire_each_step=True)),
            ("ws_lin_sel_attn_k2_t2", ALINConfig(**base, local_encoder="linear", comp_wiring="randwire_ws", latent_mode="self_attention", top_k=2, latent_iters=2, rewire_each_step=True, allow_self=True)),
        ]
    if regime == "static_longrange_fixed":
        return [
            ("ws_lin_fixed_pairs_t1", ALINConfig(**base, local_encoder="linear", comp_wiring="randwire_ws", latent_mode="fixed_pairs", top_k=1, latent_iters=1, rewire_each_step=False)),
            ("chain_lin_fixed_pairs_t1", ALINConfig(**base, local_encoder="linear", comp_wiring="fixed_chain", latent_mode="fixed_pairs", top_k=1, latent_iters=1, rewire_each_step=False)),
            ("ws_lin_fixed_ring_t2", ALINConfig(**base, local_encoder="linear", comp_wiring="randwire_ws", latent_mode="fixed_ring", top_k=2, latent_iters=2, rewire_each_step=False)),
            ("ws_resnet_none_t0", ALINConfig(**base, local_encoder="resnet", comp_wiring="randwire_ws", latent_mode="none", top_k=0, latent_iters=0, rewire_each_step=False)),
            ("ws_lin_dyn_t2_rew", ALINConfig(**base, local_encoder="linear", comp_wiring="randwire_ws", latent_mode="dynamic_topk", top_k=2, latent_iters=2, rewire_each_step=True)),
            ("ws_lin_sel_attn_k2_t2", ALINConfig(**base, local_encoder="linear", comp_wiring="randwire_ws", latent_mode="self_attention", top_k=2, latent_iters=2, rewire_each_step=True, allow_self=True)),
        ]
    raise ValueError(f"unknown regime {regime!r}")


def _run_interventions(
    regime: str,
    model: ALINModel,
    cfg: ALINConfig,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    seed: int,
    params: int,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run causal interventions on a single trained checkpoint."""
    rewired_spec = build_comp_graph("randwire_ws", cfg.comp_nodes, seed=A03_COMP_REWIRE_SEED, ws_k=2, ws_p=0.8)
    chain_spec = build_comp_graph("fixed_chain", cfg.comp_nodes, seed=A03_COMP_SEED)
    skip_edges = tuple((u, v) for u, v in model.comp_spec.edges if v - u > 1)
    mask_50 = torch.tensor([i % 2 == 0 for i in range(len(x_te))], dtype=torch.bool)
    mask_0 = torch.zeros(len(x_te), dtype=torch.bool)

    specs: list[tuple[str, InterventionSpec, bool | None, int | None, int | None, str]] = [
        ("intact", InterventionSpec(), None, None, None, "unperturbed baseline"),
        ("zero_comp_weights", InterventionSpec(zero_comp_weights=True), None, None, None, "G_comp bypassed"),
        ("rewire_comp_dag", InterventionSpec(comp_spec_override=rewired_spec), None, None, None, "do(G_comp <- rewired_ws)"),
        ("chain_comp_dag", InterventionSpec(comp_spec_override=chain_spec), None, None, None, "do(G_comp <- fixed_chain)"),
        ("drop_comp_skips", InterventionSpec(drop_comp_edges=skip_edges), None, None, None, "drop non-chain G_comp edges"),
        ("zero_local_encoder", InterventionSpec(zero_local_encoder=True), None, None, None, "zero local encoder output"),
        ("row_prune_50pct", InterventionSpec(row_mask=mask_50), None, None, None, "50% rows pruned from relational branch"),
        ("row_prune_0pct_active", InterventionSpec(row_mask=mask_0), None, None, None, "all rows pruned (direct path only)"),
    ]
    if cfg.latent_mode != "none" and cfg.latent_iters > 0:
        # Build edges from a shifted batch x' to execute do(G_latent <- G_latent(x')).
        x_shift = torch.roll(x_te, shifts=1, dims=0)
        with torch.no_grad():
            from clipr_net.alin import ExecutionStats
            h_s = model.encode_local(x_shift)
            z_s = model._run_comp_dag(h_s, model.comp_spec, ExecutionStats())
            forced_idx, forced_w = model._select_latent_edges(
                z_s, cfg.top_k, ExecutionStats(), intervention=InterventionSpec(), step_idx=0
            )
        specs.extend([
            ("zero_latent_weights", InterventionSpec(zero_latent_weights=True), None, None, None, "G_latent message weights zeroed"),
            ("permute_latent_edges", InterventionSpec(permute_latent_edges=True, permute_seed=seed + 77), None, None, None, "random degree-matched edges"),
            ("swap_latent_edges_xprime", InterventionSpec(forced_latent_edges=forced_idx, forced_latent_weights=forced_w), None, None, None, "do(G_latent <- G_latent(x_rolled))"),
            ("iters_0", InterventionSpec(latent_iters_override=0), None, 0, 0, "eval trained ckpt at T=0"),
            ("iters_1", InterventionSpec(latent_iters_override=1), None, None, 1, "eval trained ckpt at T=1"),
        ])
        if cfg.latent_iters >= 2:
            specs.append(("iters_2", InterventionSpec(latent_iters_override=2), None, None, 2, "eval trained ckpt at T=2"))
        if cfg.latent_iters >= 3:
            specs.append(("iters_3_norewire", InterventionSpec(latent_iters_override=3, rewire_each_step_override=False), False, None, 3, "T=3 cached step-0 edges"))

    summary: dict[str, Any] = {}
    for name, iv, rew_ov, k_ov, it_ov, note in specs:
        acc, loss, st = _eval_model(model, x_te, y_te, intervention=iv)
        rows.append(
            _row_dict(
                regime=regime,
                experiment_type="causal_intervention",
                variant=name,
                cfg=cfg,
                seed=seed,
                params=params,
                acc=acc,
                loss=loss,
                st=st,
                rewire_override=rew_ov,
                top_k_override=k_ov,
                iters_override=it_ov,
                notes=note,
            )
        )
        summary[name] = {
            "accuracy": _r(acc),
            "loss": _r(loss),
            "edges_executed": st["edges_executed"],
            "edges_possible": st["edges_possible"],
            "rows_executed": st["rows_executed"],
            "rows_possible": st["rows_possible"],
            "edge_exec_ratio": st["edge_exec_ratio"],
            "comp_edges_executed": st["comp_edges_executed"],
            "dense_mask_bypass": st["dense_mask_bypass"],
        }
    return summary


def run_study() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    _configure_cpu_determinism()
    seed_check = verify_seed_disjointness()
    if not seed_check["ok"]:
        raise RuntimeError(f"A03 seed collision detected: {seed_check}")

    comp_graphs = {
        "fixed_chain": build_comp_graph("fixed_chain", 6, seed=A03_COMP_SEED).to_dict(),
        "fixed_resnet": build_comp_graph("fixed_resnet", 6, seed=A03_COMP_SEED).to_dict(),
        "randwire_ws": build_comp_graph("randwire_ws", 6, seed=A03_COMP_SEED, ws_k=2, ws_p=0.5).to_dict(),
        "randwire_dag": build_comp_graph("randwire_dag", 6, seed=A03_COMP_SEED, extra_parents=1).to_dict(),
        "randwire_ws6_rewired": build_comp_graph("randwire_ws", 6, seed=A03_COMP_REWIRE_SEED, ws_k=2, ws_p=0.8).to_dict(),
    }

    execution_audit = _run_execution_audit()

    regimes_spec = [
        ("cond_2hop_dynamic", 12, make_cond2hop_data, 512, 256, 90, "ws_lin_dyn_t3_rew"),
        ("local_fixed_sufficient", 2, make_local_fixed_data, 384, 256, 55, "ws_resnet_none_t0"),
        ("static_longrange_fixed", 1, make_static_longrange_data, 384, 256, 55, "ws_lin_fixed_pairs_t1"),
    ]

    csv_rows: list[dict[str, Any]] = []
    regime_summaries: dict[str, Any] = {}
    causal_interventions: dict[str, Any] = {}

    for regime, c_in, gen_fn, n_tr, n_te, epochs, iv_target in regimes_spec:
        variants = _regime_variants(regime, c_in, 6)
        by_variant_acc: dict[str, list[float]] = {v: [] for v, _ in variants}
        by_variant_loss: dict[str, list[float]] = {v: [] for v, _ in variants}
        by_variant_meta: dict[str, dict[str, Any]] = {}
        iv_by_seed: dict[str, list[dict[str, Any]]] = {}

        for seed in A03_SEEDS:
            x_tr, y_tr = gen_fn(n_tr, seed + 5000)
            x_te, y_te = gen_fn(n_te, seed + 6000)
            for vname, cfg_tpl in variants:
                cfg = cfg_tpl.with_(seed=seed)
                model = _train_model(cfg, x_tr, y_tr, epochs=epochs, train_seed=seed)
                params = count_parameters(model)
                acc, loss, st = _eval_model(model, x_te, y_te)
                by_variant_acc[vname].append(acc)
                by_variant_loss[vname].append(loss)
                by_variant_meta[vname] = {
                    "params": params,
                    "comp_wiring": cfg.comp_wiring,
                    "local_encoder": cfg.local_encoder,
                    "latent_mode": cfg.latent_mode,
                    "top_k": cfg.top_k,
                    "latent_iters": cfg.latent_iters,
                    "rewire_each_step": cfg.rewire_each_step,
                    "edges_executed_eval": st["edges_executed"],
                    "edges_possible_eval": st["edges_possible"],
                    "rows_executed_eval": st["rows_executed"],
                    "rows_possible_eval": st["rows_possible"],
                    "edge_exec_ratio": st["edge_exec_ratio"],
                    "comp_edges_executed_eval": st["comp_edges_executed"],
                    "router_scores_eval": st["router_scores_computed"],
                    "dense_mask_bypass": st["dense_mask_bypass"],
                }
                csv_rows.append(
                    _row_dict(
                        regime=regime,
                        experiment_type="architecture",
                        variant=vname,
                        cfg=cfg,
                        seed=seed,
                        params=params,
                        acc=acc,
                        loss=loss,
                        st=st,
                        notes="trained_eval",
                    )
                )
                if vname == iv_target:
                    iv_res = _run_interventions(regime, model, cfg, x_te, y_te, seed, params, csv_rows)
                    for iv_name, iv_dict in iv_res.items():
                        iv_by_seed.setdefault(iv_name, []).append(iv_dict)

        # Aggregate causal interventions across seeds.
        iv_agg: dict[str, Any] = {}
        for iv_name, entries in iv_by_seed.items():
            iv_agg[iv_name] = {
                "accuracy": _stats([e["accuracy"] for e in entries]),
                "loss": _stats([e["loss"] for e in entries]),
                "edges_executed": entries[0]["edges_executed"],
                "edges_possible": entries[0]["edges_possible"],
                "rows_executed": entries[0]["rows_executed"],
                "rows_possible": entries[0]["rows_possible"],
                "edge_exec_ratio": entries[0]["edge_exec_ratio"],
                "comp_edges_executed": entries[0]["comp_edges_executed"],
                "dense_mask_bypass": any(e["dense_mask_bypass"] for e in entries),
            }
        causal_interventions[regime] = {
            "base_variant": iv_target,
            "n_seeds": len(A03_SEEDS),
            "interventions": iv_agg,
        }

        variant_summary: dict[str, Any] = {}
        for vname, _ in variants:
            variant_summary[vname] = {
                **by_variant_meta[vname],
                "accuracy": _stats(by_variant_acc[vname]),
                "loss": _stats(by_variant_loss[vname]),
            }

        # Honest fixed-graph sufficiency evaluation (separating sparse vs dense fixed controls).
        sparse_fixed_keys = [
            k for k, m in by_variant_meta.items()
            if m["latent_mode"] in ("none", "fixed_ring", "fixed_pairs", "fixed_random")
        ]
        dense_fixed_keys = [
            k for k, m in by_variant_meta.items()
            if m["latent_mode"] == "fixed_all"
        ]
        dyn_keys = [
            k for k, m in by_variant_meta.items()
            if m["latent_mode"] in ("dynamic_topk", "self_attention") and m["latent_iters"] > 0
        ]
        best_fixed = max(sparse_fixed_keys, key=lambda k: variant_summary[k]["accuracy"]["mean"]) if sparse_fixed_keys else None
        best_dense_fixed = max(dense_fixed_keys, key=lambda k: variant_summary[k]["accuracy"]["mean"]) if dense_fixed_keys else None
        best_dyn = max(dyn_keys, key=lambda k: variant_summary[k]["accuracy"]["mean"]) if dyn_keys else None
        fixed_acc = variant_summary[best_fixed]["accuracy"]["mean"] if best_fixed else 0.0
        dense_fixed_acc = variant_summary[best_dense_fixed]["accuracy"]["mean"] if best_dense_fixed else None
        dyn_acc = variant_summary[best_dyn]["accuracy"]["mean"] if best_dyn else 0.0
        fixed_sufficient = bool(best_fixed is not None and fixed_acc >= dyn_acc - 0.03)
        any_fixed_acc = max(fixed_acc, dense_fixed_acc) if dense_fixed_acc is not None else fixed_acc
        any_fixed_sufficient = bool(any_fixed_acc >= dyn_acc - 0.03)

        regime_summaries[regime] = {
            "n_train": n_tr,
            "n_test": n_te,
            "epochs": epochs,
            "n_seeds": len(A03_SEEDS),
            "variants": variant_summary,
            "best_fixed_graph": best_fixed,
            "best_fixed_acc_mean": _r(fixed_acc),
            "best_dense_fixed_graph": best_dense_fixed,
            "best_dense_fixed_acc_mean": _r(dense_fixed_acc) if dense_fixed_acc is not None else None,
            "best_dynamic_graph": best_dyn,
            "best_dynamic_acc_mean": _r(dyn_acc),
            "fixed_minus_dynamic_acc": _r(fixed_acc - dyn_acc),
            "fixed_graph_sufficient": fixed_sufficient,
            "any_fixed_including_dense_sufficient": any_fixed_sufficient,
        }

    trace = {
        "schema_version": 1,
        "node": "A03",
        "version": "1.2.0.dev0",
        "default_policy": f"{policies.DEFAULT}/{policies.DEFAULT_STYLE}",
        "seed_disjointness": seed_check,
        "comp_graphs": comp_graphs,
        "execution_audit": execution_audit,
        "regime_summaries": regime_summaries,
        "causal_interventions": causal_interventions,
        "limitations": [
            "Compact CPU synthetic benchmarks (N=6 sites, 3 disjoint seeds per regime); no CUDA timing speedup or large-scale vision/game claim is made.",
            "Dynamic top-k routing computes lightweight O(B * N * (N - 1)) dot-product scores (reported explicitly as router_scores_computed) prior to sparse physical gathering for the nonlinear edge MLP kernel (edges_executed).",
            "In cond_2hop_dynamic (small N=6), hard non-differentiable top-k=2 suffers training gradient starvation while dense uniform fixed_all (k=5, T=1, 100% edges executed) outperforms hard sparse dynamic_topk; no claim is made that sparse dynamic top-k beats dense graphs on small N=6.",
            "In cond_2hop_dynamic, discrete octahedron keys make linear kernel=1 site encoding substantially cleaner than spatial conv kernel=(1,3), which blurs adjacent site keys.",
            "Fixed graphs are reported honestly as sufficient on local_fixed_sufficient (ResNet/CNN T=0) and static_longrange_fixed (fixed_pairs k=1, T=1, 20% edges executed), and dense fixed_all suffices on cond_2hop_dynamic at N=6.",
        ],
    }
    return trace, csv_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-trace", type=Path, default=DEFAULT_TRACE_OUT)
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_CSV_OUT)
    args = parser.parse_args()

    trace, csv_rows = run_study()
    args.out_trace.parent.mkdir(parents=True, exist_ok=True)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    args.out_trace.write_text(json.dumps(trace, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with args.out_csv.open("w", encoding="utf-8", newline="\n") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(csv_rows)
    print(
        f"wrote {args.out_trace} ({args.out_trace.stat().st_size} B) and "
        f"{args.out_csv} ({args.out_csv.stat().st_size} B, {len(csv_rows)} rows)"
    )


if __name__ == "__main__":
    main()
