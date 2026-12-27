"""Unit and artifact tests for RC2 R5 full contrasts and lineage ablations."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from clipr_net import policies
from studies.rc2.budget_meter import INVALID_SUPERIORITY_STATUS, SECTION5_PHASES
from studies.rc2.full_contrasts import (
    ABLATIONS_7,
    ALL_ARMS,
    BASELINES_10,
    DEFAULT_JSONL_PATH,
    DEFAULT_SUMMARY_PATH,
    EXTRA_CONTROLS_3,
    LINEAGE_CONFIGS,
    NODE_ID,
    REGIMES,
    SCHEMA_VERSION,
    SIMPLE_BASELINES,
    UNESTIMATED_ZERO_EXPOSURE,
    CLIPRLineageNet,
    LineageConfig,
    _build_arm_model,
    _derive_uint31,
    _role_swap_scenes,
    _witness_pairs,
    balanced_latin_order,
    check_gauge_equivalence,
    compute_cluster_bootstrap_holm,
    holm_bonferroni,
    load_r5_lock,
    make_regime_eval,
    make_regime_stream,
)

_FORBIDDEN_PARTS = (
    "/" + "home",
    "cosmo" + "sapjw",
    "cosmo" + "_debian",
    "stats" + "claw",
    r"\." + "saves",
    "gho" + "_",
    r"\b" + "tok" + "en" + r"\b",
    "DA" + "G-",
    "w" + "f_",
    r"\b" + "age" + "nt" + r"\b",
    r"\b" + "work" + "flow" + r"\b",
)
HYGIENE_RE = re.compile("(" + "|".join(_FORBIDDEN_PARTS) + ")")


def _hygiene_hits(text: str) -> list[str]:
    cleaned = text.replace("cosmosapjw-quantum/CLIPR_Net", "REPO_PUBLIC_REF")
    return HYGIENE_RE.findall(cleaned)


def test_lock_and_balanced_latin_order():
    lock = load_r5_lock()
    assert len(lock["seeds"]) == 24
    assert len(set(lock["seeds"])) == 24
    lo, hi = lock["reserved_range"]
    assert all(lo <= s <= hi for s in lock["seeds"])
    assert lock["short_budget_ms"] == 350.0
    assert lock["long_budget_ms"] == 700.0
    assert lock["bootstrap_resamples"] == 4000
    assert lock["delta_min"] == 0.01
    assert lock["median_max"] == 1.05
    assert lock["p90_max"] == 1.10

    for s in lock["seeds"]:
        d = _derive_uint31("axes", "overlap_0.7_quadratic", s)
        assert not (44_000_000 <= d <= 44_999_999)

    orders = balanced_latin_order(ALL_ARMS, 24, lock["short_budget_order_seed"])
    assert len(orders) == 24
    assert all(len(row) == len(ALL_ARMS) and set(row) == set(ALL_ARMS) for row in orders)
    # Every arm appears at least once and at most twice in each position across 24 rows, 20 arms.
    for pos in range(len(ALL_ARMS)):
        counts: dict[str, int] = {}
        for row in orders:
            counts[row[pos]] = counts.get(row[pos], 0) + 1
        assert max(counts.values()) - min(counts.values()) <= 1


def test_fourth_moment_witness_exact_covariance_match():
    rng = torch.Generator().manual_seed(77)
    c, latent, x = _witness_pairs(512, rng, noise_std=0.0)
    y = x - x.mean(dim=1, keepdim=True)
    # Mean is identically 0 and S = Y^T Y / 3 is identically (4/3) I across both A and B.
    cov = y.transpose(1, 2) @ y / 3.0
    eye_target = (4.0 / 3.0) * torch.eye(2).unsqueeze(0).expand_as(cov)
    assert torch.allclose(y.mean(dim=1), torch.zeros(512, 2), atol=1e-5)
    assert torch.allclose(cov, eye_target, atol=1e-5)
    # On c=0, fourth-moment sum is 8 for witness A (latent=-1) and 16 for witness B (latent=+1).
    m4_sum = y.pow(4).sum(dim=(1, 2))
    m0_a = (c == 0) & (latent < 0)
    m0_b = (c == 0) & (latent > 0)
    m1_a = (c == 1) & (latent < 0)
    m1_b = (c == 1) & (latent > 0)
    assert torch.allclose(m4_sum[m0_a], torch.full((int(m0_a.sum()),), 8.0), atol=1e-4)
    assert torch.allclose(m4_sum[m0_b], torch.full((int(m0_b.sum()),), 16.0), atol=1e-4)
    # On c=1 (rotated pi/4), roles swap: A -> 16, B -> 8.
    assert torch.allclose(m4_sum[m1_a], torch.full((int(m1_a.sum()),), 16.0), atol=1e-4)
    assert torch.allclose(m4_sum[m1_b], torch.full((int(m1_b.sum()),), 8.0), atol=1e-4)


def test_role_swap_and_null_regime_properties():
    rng = torch.Generator().manual_seed(91)
    c, latent, x = _role_swap_scenes(4096, rng, noise_std=0.0)
    assert abs(float(latent.mean().item())) < 0.05
    # Single-coordinate marginal correlation with latent target vanishes.
    x_mean = x.mean(dim=1)
    for k in range(2):
        corr = float((x_mean[:, k] * latent).mean().item())
        assert abs(corr) < 0.05

    # Null regime produces identical marginal distribution near 0.50.
    _, _, s_null, u_draw = make_regime_eval("null", 44050001, 4096)
    p = torch.sigmoid(4.0 * s_null)
    assert abs(float((u_draw < p).float().mean().item()) - 0.50) < 0.03

    # Sign reversal regime flips sign across blocks 0, 1, 2.
    st, _ = make_regime_stream("sign_reversal_reentry", 44050001, 9, 16, delay=2)
    assert len(st) == 9
    assert st[0][0] == st[0][1] + 2


def test_gauge_equivalence_and_arm_inventory():
    assert len(BASELINES_10) == 10
    assert len(ABLATIONS_7) == 7
    assert len(EXTRA_CONTROLS_3) == 3
    assert len(ALL_ARMS) == 20
    assert len(set(ALL_ARMS)) == 20
    eq = check_gauge_equivalence(12345)
    assert eq["passed"] is True
    assert eq["max_abs_logit_diff"] <= 1e-12


def test_lineage_ablation_execution_semantics():
    x = torch.randn(8, 4, 2)
    c = torch.randint(2, (8,))

    m_full = _build_arm_model("clipr_selective_reentry", 44050001)
    assert isinstance(m_full, CLIPRLineageNet)
    m_full(x, c)
    cf = m_full.counters_dict()
    assert cf["edges_executed"] == 8 * 4 * 1
    assert cf["edges_possible"] == 8 * 4 * 3
    assert cf["dense_mask_bypass"] is False
    assert cf["reconstruct_activations"] == 8
    assert cf["routing_activations"] == 16
    assert cf["binding_activations"] == 16

    m_dense = _build_arm_model("attn_dense_mask_only", 44050001)
    m_dense(x, c)
    cd = m_dense.counters_dict()
    assert cd["edges_executed"] == cd["edges_possible"] == 8 * 4 * 3
    assert cd["dense_mask_bypass"] is True

    m_unif = _build_arm_model("ablate_attention_skip", 44050001)
    m_unif(x, c)
    cu = m_unif.counters_dict()
    assert cu["edges_executed"] == cu["edges_possible"] == 8 * 4 * 3

    m_no_alin = _build_arm_model("ablate_alin_graph", 44050001)
    m_no_alin(x, c)
    assert m_no_alin.counters_dict()["edges_executed"] == 0

    m_ring = _build_arm_model("alin_fixed_ring", 44050001)
    m_rand = _build_arm_model("alin_random_graph", 44050001)
    m_ring(x, c)
    m_rand(x, c)
    assert m_ring.counters_dict()["edges_executed"] == cf["edges_executed"]
    assert m_rand.counters_dict()["edges_executed"] == cf["edges_executed"]

    m_no_rec = _build_arm_model("ablate_iterative_reconstruct", 44050001)
    m_no_rec(x, c)
    assert m_no_rec.counters_dict()["reconstruct_activations"] == 0

    m_no_cap = _build_arm_model("ablate_capsnet_routing", 44050001)
    m_no_cap(x, c)
    assert m_no_cap.counters_dict()["routing_activations"] == 0

    m_no_cf = _build_arm_model("ablate_cf_binding", 44050001)
    m_no_cf(x, c)
    assert m_no_cf.counters_dict()["binding_activations"] == 0

    m_no_msg = _build_arm_model("ablate_gnn_msg", 44050001)
    m_no_msg(x, c)
    assert m_no_msg.counters_dict()["gnn_msg_activations"] == 0

    m_chain = _build_arm_model("ablate_randwire_gcomp", 44050001)
    assert m_chain.comp_spec.wiring == "fixed_chain"
    assert m_full.comp_spec.wiring == "randwire_ws"
    assert m_chain.comp_spec.edges != m_full.comp_spec.edges


def test_holm_and_reduction_logic():
    adj = holm_bonferroni([0.04, 0.01, 0.03])
    assert adj == [0.06, 0.03, 0.06]

    # Synthetic 12-seed table where full net ties direct_quadratic -> reduction declared.
    rows = []
    for s in range(12):
        for arm in ALL_ARMS:
            per_r = {r: {"hits": 128, "n_eval": 256} for r in REGIMES}
            rows.append({"budget_label": "short", "seed": s, "arm": arm, "per_regime": per_r})
    res = compute_cluster_bootstrap_holm(
        rows, budget_label="short", bootstrap_seed=777, bootstrap_resamples=200
    )
    assert res["n_clusters"] == 12
    for reg in REGIMES:
        v = res["reduction_verdicts"][reg]
        assert v["reduction_declared"] is True
        assert v["reduced_to"] in ("direct_quadratic", "direct_fourth_moment")


def test_runtime_defaults_and_hygiene_sources():
    assert policies.DEFAULT == "direct"
    assert policies.DEFAULT_STYLE == "mlp"
    for p in (Path(__file__), Path(__file__).parents[1] / "full_contrasts.py"):
        assert _hygiene_hits(p.read_text(encoding="utf-8")) == [], f"hygiene hit in {p}"


def test_r5_artifacts_schema_and_hygiene():
    if not DEFAULT_JSONL_PATH.is_file() or not DEFAULT_SUMMARY_PATH.is_file():
        pytest.skip("R5 validation artifacts not generated yet")

    raw_jsonl = DEFAULT_JSONL_PATH.read_text(encoding="utf-8")
    raw_summary = DEFAULT_SUMMARY_PATH.read_text(encoding="utf-8")
    assert _hygiene_hits(raw_jsonl) == []
    assert _hygiene_hits(raw_summary) == []
    assert DEFAULT_JSONL_PATH.stat().st_size < 5 * 1024 * 1024

    summary = json.loads(raw_summary)
    assert summary["schema"] == SCHEMA_VERSION
    assert summary["node"] == NODE_ID
    assert summary["default_promotion_allowed"] is False
    assert summary["total_runs"] == 24 * 2 * len(ALL_ARMS)
    assert summary["gauge_equivalence_check"]["passed"] is True
    assert summary["attention_skip_vs_dense_mask"]["actual_skip_dense_mask_bypass"] is False
    assert summary["attention_skip_vs_dense_mask"]["dense_mask_only_dense_mask_bypass"] is True
    assert summary["versions"]["runtime_defaults"]["policies_default"] == "direct"
    assert summary["versions"]["runtime_defaults"]["default_style"] == "mlp"
    assert summary["versions"]["runtime_defaults"]["quartz_cpu_mode"] == "observe_only"
    assert summary["versions"]["runtime_defaults"]["quartz_active"] is False
    assert summary["versions"]["runtime_defaults"]["quartz_cpu_plus_gpu"] is False

    lines = [ln for ln in raw_jsonl.splitlines() if ln.strip()]
    assert len(lines) == 1 + summary["total_runs"]
    meta = json.loads(lines[0])
    assert meta["record_type"] == "meta"
    assert "input_sha256" in meta and "config_sha256" in meta and "code_sha256" in meta

    seen_keys = set()
    for ln in lines[1:]:
        rec = json.loads(ln)
        key = (rec["budget_label"], rec["seed"], rec["arm"])
        assert key not in seen_keys
        seen_keys.add(key)
        assert rec["budget_ms"] in (350.0, 700.0)
        assert rec["meter"]["phase_count_seen"] == 14
        assert set(rec["meter"]["phases"].keys()) == set(SECTION5_PHASES)
        if rec["arm"] == "ablate_iterative_reconstruct":
            assert rec["lineage_totals"]["reconstruct_activations"] == 0
            assert rec["activated_reconstruct_effect"] == UNESTIMATED_ZERO_EXPOSURE
        if not rec["meter"]["eligible_for_superiority"]:
            assert rec["meter"]["status"] == INVALID_SUPERIORITY_STATUS
