"""Unit and contract tests for research-only clipr_net.alin (A03)."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from clipr_net import policies
from clipr_net.alin import (
    ALINConfig,
    ALINModel,
    CompGraphSpec,
    ExecutionStats,
    InterventionSpec,
    build_comp_graph,
    build_fixed_latent_edges,
    detect_dense_mask_bypass,
    verify_no_dense_mask_bypass,
)
from clipr_net.contract import ContractError

ROOT = Path(__file__).resolve().parents[1]


def test_lazy_import_keeps_clipr_net_torch_free():
    code = (
        "import sys, clipr_net; "
        "assert 'torch' not in sys.modules; "
        "assert 'clipr_net.alin' not in sys.modules; "
        "from clipr_net import policies; "
        "assert 'clipr_net.alin' not in sys.modules; "
        "assert policies.DEFAULT == 'direct'; "
        "assert policies.DEFAULT_STYLE == 'mlp'"
    )
    proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert policies.DEFAULT == "direct"
    assert policies.DEFAULT_STYLE == "mlp"


def test_comp_graph_specs_and_topological_order():
    for wiring in ("fixed_chain", "fixed_resnet", "randwire_ws", "randwire_dag"):
        spec1 = build_comp_graph(wiring, 6, seed=22031001, ws_k=2, ws_p=0.5)
        spec2 = build_comp_graph(wiring, 6, seed=22031001, ws_k=2, ws_p=0.5)
        assert spec1 == spec2
        assert spec1.n_nodes == 6
        assert all(0 <= u < v < 6 for u, v in spec1.edges)
        assert len(set(spec1.edges)) == len(spec1.edges)
        # Source 0 has at least one outgoing edge and sink 5 has at least one incoming edge.
        assert any(u == 0 for u, _ in spec1.edges)
        assert any(v == 5 for _, v in spec1.edges)
    # RandWire seed changes topology.
    ws_a = build_comp_graph("randwire_ws", 8, seed=101, ws_k=2, ws_p=0.7)
    ws_b = build_comp_graph("randwire_ws", 8, seed=202, ws_k=2, ws_p=0.7)
    assert ws_a.edges != ws_b.edges


def test_sparse_kernel_hooks_and_no_dense_mask_bypass():
    torch.manual_seed(22030001)
    x = torch.randn(10, 6, 1, 6)
    cfg = ALINConfig(
        in_channels=6,
        height=1,
        width=6,
        outputs=2,
        hidden=12,
        msg_hidden=12,
        comp_wiring="randwire_ws",
        comp_nodes=5,
        latent_mode="dynamic_topk",
        top_k=2,
        latent_iters=3,
        rewire_each_step=True,
        seed=22030001,
    )
    model = ALINModel(cfg).eval()

    with torch.no_grad():
        _, st = model(x, return_stats=True, record_trace=True)
    verify_no_dense_mask_bypass(st)
    # B=10, N=6, allow_self=False -> possible = 3 * 10 * 6 * 5 = 900; executed = 3 * 10 * 6 * 2 = 360.
    assert st.as_summary_tuple() == (360, 900, 10, 10, False)
    assert st.edge_kernel_calls == 3
    assert st.node_kernel_calls == 3
    assert st.max_edge_batch_seen == 120
    assert st.node_mlp_rows_executed == 3 * 10 * 6

    # k=0 and T=0 invoke zero edge/node kernels.
    with torch.no_grad():
        _, st_k0 = model(x, intervention=InterventionSpec(top_k_override=0), return_stats=True)
        _, st_t0 = model(x, intervention=InterventionSpec(latent_iters_override=0), return_stats=True)
    assert st_k0.edges_executed == 0 and st_k0.edge_kernel_calls == 0 and not st_k0.dense_mask_bypass
    assert st_t0.edges_executed == 0 and st_t0.edges_possible == 0 and not st_t0.dense_mask_bypass

    # Edge active mask physically reduces edge count inside msg_mlp.
    edge_mask = torch.zeros((10, 6, 2), dtype=torch.bool)
    edge_mask[:, :, 0] = True  # only half of top-2 selected edges run
    with torch.no_grad():
        _, st_em = model(x, intervention=InterventionSpec(edge_active_mask=edge_mask), return_stats=True)
    assert st_em.edges_executed == 180 and st_em.max_edge_batch_seen == 60
    assert not st_em.dense_mask_bypass

    # Selective Self-Attention vs full Self-Attention.
    sel_m = ALINModel(cfg.with_(latent_mode="self_attention", top_k=2, allow_self=True, latent_iters=2)).eval()
    full_m = ALINModel(cfg.with_(latent_mode="self_attention", top_k=6, allow_self=True, latent_iters=2)).eval()
    with torch.no_grad():
        _, st_sel = sel_m(x, return_stats=True)
        _, st_full = full_m(x, return_stats=True)
    assert st_sel.as_summary_tuple() == (240, 720, 10, 10, False)
    assert st_full.as_summary_tuple() == (720, 720, 10, 10, False)

    # Zero latent weights skips edge/node kernels entirely.
    with torch.no_grad():
        _, st_zw = model(x, intervention=InterventionSpec(zero_latent_weights=True), return_stats=True)
    assert st_zw.edges_executed == 0 and st_zw.edge_kernel_calls == 0 and not st_zw.dense_mask_bypass


def test_dense_mask_bypass_detector_negative_control():
    assert detect_dense_mask_bypass(
        hook_edges_executed=900,
        expected_selected_edges=360,
        edges_possible=900,
        hook_rows_executed=10,
        expected_active_rows=10,
        rows_possible=10,
    ) is True
    assert detect_dense_mask_bypass(
        hook_edges_executed=180,
        expected_selected_edges=180,
        edges_possible=900,
        hook_rows_executed=10,
        expected_active_rows=5,
        rows_possible=10,
    ) is True
    assert detect_dense_mask_bypass(
        hook_edges_executed=180,
        expected_selected_edges=180,
        edges_possible=900,
        hook_rows_executed=5,
        expected_active_rows=5,
        rows_possible=10,
    ) is False
    with pytest.raises(ContractError):
        verify_no_dense_mask_bypass(ExecutionStats(edges_executed=900, edges_possible=900, dense_mask_bypass=True))


def test_pruned_row_zero_leakage_forward_and_autograd():
    torch.manual_seed(22030002)
    x = torch.randn(8, 4, 1, 6)
    cfg = ALINConfig(in_channels=4, height=1, width=6, outputs=2, hidden=12, msg_hidden=12, seed=22030002)
    model = ALINModel(cfg).eval()
    active = torch.tensor([0, 3, 5], dtype=torch.long)
    pruned = torch.tensor([1, 2, 4, 6, 7], dtype=torch.long)

    x_alt = x.clone()
    x_alt[pruned] = x_alt[pruned] + 1e5
    with torch.no_grad():
        y_a, st_a = model(x, intervention=InterventionSpec(row_mask=active), return_stats=True)
        y_b, st_b = model(x_alt, intervention=InterventionSpec(row_mask=active), return_stats=True)
    assert float((y_a[active] - y_b[active]).abs().max().item()) == 0.0
    assert st_a.rows_executed == 3 and st_a.rows_possible == 8
    assert st_a.edges_executed == 2 * 3 * 6 * 2  # iters=2, K=3, N=6, k=2
    assert st_a.edges_possible == 2 * 8 * 6 * 5
    assert st_a.node_mlp_rows_executed == 2 * 3 * 6
    assert not st_a.dense_mask_bypass and not st_b.dense_mask_bypass

    # All rows pruned -> zero relational kernel calls.
    with torch.no_grad():
        _, st_zero = model(x, intervention=InterventionSpec(row_mask=torch.zeros(8, dtype=torch.bool)), return_stats=True)
    assert st_zero.rows_executed == 0 and st_zero.edges_executed == 0
    assert st_zero.comp_kernel_calls == 0 and st_zero.edge_kernel_calls == 0 and st_zero.node_kernel_calls == 0

    # Autograd isolation: active-row loss sends exact 0.0 grad to pruned inputs.
    xg = x.clone().detach().requires_grad_(True)
    yg = model(xg, intervention=InterventionSpec(row_mask=active))
    yg[active].sum().backward()
    assert xg.grad is not None
    assert float(xg.grad[pruned].abs().max().item()) == 0.0


def test_decoupled_axes_independent_interventions():
    torch.manual_seed(22030003)
    x = torch.randn(6, 5, 1, 6)
    cfg = ALINConfig(
        in_channels=5,
        height=1,
        width=6,
        outputs=2,
        hidden=12,
        msg_hidden=12,
        comp_wiring="randwire_ws",
        comp_nodes=5,
        latent_mode="dynamic_topk",
        top_k=2,
        latent_iters=3,
        seed=22030003,
        comp_seed=22031001,
    )
    model = ALINModel(cfg).eval()
    rewired = build_comp_graph("fixed_chain", 5, seed=22031002)
    skip_edges = tuple((u, v) for u, v in model.comp_spec.edges if v - u > 1)

    with torch.no_grad():
        y_base, st_base = model(x, return_stats=True, record_trace=True)
        y_zcomp, st_zcomp = model(x, intervention=InterventionSpec(zero_comp_weights=True), return_stats=True)
        y_rew, st_rew = model(x, intervention=InterventionSpec(comp_spec_override=rewired), return_stats=True)
        y_drop, st_drop = model(x, intervention=InterventionSpec(drop_comp_edges=skip_edges), return_stats=True)
        y_zlat, st_zlat = model(x, intervention=InterventionSpec(zero_latent_weights=True), return_stats=True)
        y_perm, st_perm = model(x, intervention=InterventionSpec(permute_latent_edges=True), return_stats=True)

    # G_comp changes affect outputs and comp_edges_executed independently.
    assert float((y_base - y_zcomp).abs().max().item()) > 1e-4
    assert st_zcomp.comp_edges_executed == 0 and st_zcomp.edges_executed == st_base.edges_executed
    assert float((y_base - y_rew).abs().max().item()) > 1e-4
    assert st_rew.edges_executed == st_base.edges_executed
    if skip_edges:
        assert st_drop.comp_edges_executed < st_base.comp_edges_executed
    # G_latent changes affect outputs and latent edges independently of G_comp.
    assert float((y_base - y_zlat).abs().max().item()) > 1e-4
    assert st_zlat.comp_edges_executed == st_base.comp_edges_executed and st_zlat.edges_executed == 0
    assert float((y_base - y_perm).abs().max().item()) > 1e-4
    assert st_perm.edges_executed == st_base.edges_executed


def test_iterative_rewiring_vs_cached_topology():
    torch.manual_seed(22030004)
    x = torch.randn(4, 6, 1, 8) * 3.0
    cfg = ALINConfig(
        in_channels=6,
        height=1,
        width=8,
        outputs=2,
        hidden=16,
        msg_hidden=16,
        latent_mode="dynamic_topk",
        top_k=2,
        latent_iters=3,
        rewire_each_step=True,
        seed=22030004,
    )
    model = ALINModel(cfg).eval()
    with torch.no_grad():
        _, st_rew = model(x, return_stats=True, record_trace=True)
        _, st_fix = model(x, intervention=InterventionSpec(rewire_each_step_override=False), return_stats=True, record_trace=True)
    # Cached topology runs router once instead of 3 times and reuses exact step-0 edges.
    assert st_fix.router_scores_computed == 4 * 8 * 7
    assert st_rew.router_scores_computed == 3 * 4 * 8 * 7
    assert st_fix.edge_trace_per_iter[0] == st_fix.edge_trace_per_iter[1] == st_fix.edge_trace_per_iter[2]
    assert st_rew.edge_trace_per_iter[0] != st_rew.edge_trace_per_iter[1] or st_rew.edge_trace_per_iter[1] != st_rew.edge_trace_per_iter[2]


def test_contract_validation_and_fixed_graphs():
    with pytest.raises(ContractError):
        CompGraphSpec("bad", 4, ((2, 1),), seed=1)
    with pytest.raises(ContractError):
        CompGraphSpec("bad", 4, ((1, 1),), seed=1)
    with pytest.raises(ContractError):
        CompGraphSpec("bad", 4, ((0, 1), (0, 1)), seed=1)

    for mode, expected_k in (("fixed_ring", 2), ("fixed_pairs", 2), ("fixed_random", 2), ("fixed_all", 5)):
        nbrs = build_fixed_latent_edges(mode, 6, 2, seed=22032001)
        assert len(nbrs) == 6
        assert all(len(row) == expected_k and i not in row and len(set(row)) == expected_k for i, row in enumerate(nbrs))

    cfg = ALINConfig(in_channels=3, height=1, width=6, outputs=2, hidden=8, msg_hidden=8)
    model = ALINModel(cfg).eval()
    x_bad = torch.randn(2, 3, 1, 6)
    x_bad[0, 0, 0, 0] = float("nan")
    with pytest.raises(ContractError):
        model(x_bad)
    with pytest.raises(ContractError):
        model(torch.randn(2, 4, 1, 6))
    with pytest.raises(ContractError):
        model(torch.randn(2, 3, 1, 6), intervention=InterventionSpec(row_mask=torch.tensor([0, 0])))
    with pytest.raises(ContractError):
        model(torch.randn(2, 3, 1, 6), intervention=InterventionSpec(row_mask=torch.tensor([2])))

    for enc in ("resnet", "cnn", "linear"):
        m = ALINModel(cfg.with_(local_encoder=enc, latent_mode="none", latent_iters=0)).eval()
        with torch.no_grad():
            y, st = m(torch.randn(3, 3, 1, 6), return_stats=True)
        assert y.shape == (3, 2) and torch.isfinite(y).all() and not st.dense_mask_bypass


def test_evidence_artifacts_when_present():
    trace_path = ROOT / "production" / "evidence" / "A03" / "graph_trace.json"
    csv_path = ROOT / "production" / "evidence" / "A03" / "ablation.csv"
    if not (trace_path.is_file() and csv_path.is_file()):
        pytest.skip("A03 evidence artifacts not generated yet")
    assert trace_path.stat().st_size < 500 * 1024
    assert csv_path.stat().st_size < 500 * 1024
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    assert trace["node"] == "A03"
    assert trace["default_policy"] == "direct/mlp"
    assert trace["seed_disjointness"]["ok"] is True
    neg = trace["execution_audit"]["dense_mask_detector_negative_control"]
    assert neg["dense_edges_flagged"] is True and neg["unpruned_rows_flagged"] is True
    iso = trace["execution_audit"]["pruned_row_isolation"]
    assert iso["active_out_max_abs_diff_under_1e5_pruned_shift"] == 0.0
    assert iso["pruned_input_max_abs_grad_from_active_loss"] == 0.0
    assert all(not c["dense_mask_bypass"] for c in trace["execution_audit"]["cases"].values())
    assert trace["regime_summaries"]["local_fixed_sufficient"]["fixed_graph_sufficient"] is True
    assert trace["regime_summaries"]["static_longrange_fixed"]["fixed_graph_sufficient"] is True

    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) > 0
    assert all(r["dense_mask_bypass"] == "False" for r in rows)
