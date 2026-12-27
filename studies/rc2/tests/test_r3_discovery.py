"""Tests for RC2 R3 candidate-free role discovery, firewall, and contamination audits."""

from __future__ import annotations

import json
from pathlib import Path
import re

import pytest
import torch

from clipr_net import policies
from studies.rc2.roles_discovery import (
    ALLOWED_K_MAX,
    ALLOWED_TRUE_RANKS,
    LEGACY_OPERATOR_NAMES,
    REPO_ROOT,
    AutonomousFieldNet,
    ConditionalResponse,
    ConstraintRelaxation,
    HeldOutPredictor,
    OracleSceneProcess,
    PublicReceipt,
    SharedCostEstimator,
    check_entity_permutation_equivariance,
    check_no_legacy_operator_names,
    load_r3_lock,
    receipt_loss,
    run_contamination_suite,
    run_single_training_trial,
    sha256_file,
    verify_object_graph_isolation,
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


def test_r3_lock_seed_isolation_from_r4_r5():
    info = load_r3_lock()
    lo, hi = info["reserved_range"]
    r4_lo, r4_hi = info["r4_reserved_range"]
    r5_lo, r5_hi = info["r5_reserved_range"]
    all_seeds = [
        info["warmup_seed"],
        *info["train_seeds"],
        *info["hidden_context_seeds"],
        *info["order_permutation_seeds"],
    ]
    assert len(all_seeds) == 73
    assert len(set(all_seeds)) == 73
    assert all(lo <= s <= hi for s in all_seeds)
    assert all(not (r4_lo <= s <= r4_hi) for s in all_seeds)
    assert all(not (r5_lo <= s <= r5_hi) for s in all_seeds)


def test_four_operators_and_no_legacy_names():
    model = AutonomousFieldNet(ambient_dim=4, k_max=6)
    assert isinstance(model.shared_cost_estimator, SharedCostEstimator)
    assert isinstance(model.conditional_response, ConditionalResponse)
    assert isinstance(model.constraint_relaxation, ConstraintRelaxation)
    assert isinstance(model.held_out_predictor, HeldOutPredictor)
    assert model.graph_kind == "candidate_free_G_latent"
    assert model.uses_static_comp_graph is False
    assert model.constraint_relaxation.latent_graph.uses_static_comp_graph is False
    assert model.constraint_relaxation.latent_graph.candidate_edge_list is None
    res = check_no_legacy_operator_names(model)
    assert res["ok"] is True, res["hits"]
    # Confirm checker rejects a dummy module using a legacy name.
    dummy_cls = type(LEGACY_OPERATOR_NAMES[0] + "_Block", (torch.nn.Module,), {})
    assert check_no_legacy_operator_names(dummy_cls())["ok"] is False


def test_public_receipt_contract_and_kmax_validation():
    info = load_r3_lock()
    oracle = OracleSceneProcess(
        seed=info["train_seeds"][0],
        true_rank=2,
        regime_family="weak_complementary",
        delay=2,
        missing_rate=0.1,
        stream_offset=info["role_stream_offset"],
    )
    assert oracle.step_uniform_and_drain(0, 8) == []
    assert oracle.step_uniform_and_drain(1, 8) == []
    arrived = oracle.step_uniform_and_drain(2, 8)
    assert len(arrived) == 1
    rec = arrived[0]
    assert isinstance(rec, PublicReceipt)
    tup = rec.as_tuple()
    assert len(tup) == 8
    assert rec.issue_tick == 0
    assert rec.arrival_tick == 2
    assert rec.x_obs.shape == (8, 6, 4)
    assert rec.chosen_action.shape == (8,)
    assert rec.delayed_bit_on_arrival.shape == (8,)
    assert rec.propensity.shape == (8,)
    assert rec.missing_bit.dtype == torch.bool

    with pytest.raises(ValueError, match="k_max"):
        AutonomousFieldNet(ambient_dim=4, k_max=5)
    with pytest.raises(ValueError, match="true_rank"):
        OracleSceneProcess(seed=info["train_seeds"][0], true_rank=4)


def test_contamination_1_unselected_outcome_flip_exact_zero():
    info = load_r3_lock()
    s = info["train_seeds"][1]
    base = run_single_training_trial(
        seed=s, seed_pool="train_seeds", true_rank=2, regime_family="weak_complementary",
        k_max=6, expose_context=True, permute_entities=False, rounds=12, batch_size=16,
        delay=2, missing_rate=0.1, n_eval=48, stream_offset=info["role_stream_offset"],
        eval_offset=info["role_eval_offset"], init_offset=info["role_init_offset"],
        flip_unselected=False,
    )
    flip = run_single_training_trial(
        seed=s, seed_pool="train_seeds", true_rank=2, regime_family="weak_complementary",
        k_max=6, expose_context=True, permute_entities=False, rounds=12, batch_size=16,
        delay=2, missing_rate=0.1, n_eval=48, stream_offset=info["role_stream_offset"],
        eval_offset=info["role_eval_offset"], init_offset=info["role_init_offset"],
        flip_unselected=True,
    )
    for pa, pb in zip(base["model"].parameters(), flip["model"].parameters()):
        assert float((pa - pb).abs().max().item()) == 0.0
    assert float((base["eval_logits"] - flip["eval_logits"]).abs().max().item()) == 0.0


def test_contamination_2_oracle_axis_perm_relabel_exact_zero():
    info = load_r3_lock()
    s = info["train_seeds"][2]
    a = run_single_training_trial(
        seed=s, seed_pool="train_seeds", true_rank=3, regime_family="cubic_quartic_bundle",
        k_max=6, expose_context=True, permute_entities=False, rounds=12, batch_size=16,
        delay=2, missing_rate=0.05, n_eval=48, stream_offset=info["role_stream_offset"],
        eval_offset=info["role_eval_offset"], init_offset=info["role_init_offset"],
        axis_perm=(0, 1, 2), axis_names=("u", "v", "w"),
    )
    b = run_single_training_trial(
        seed=s, seed_pool="train_seeds", true_rank=3, regime_family="cubic_quartic_bundle",
        k_max=6, expose_context=True, permute_entities=False, rounds=12, batch_size=16,
        delay=2, missing_rate=0.05, n_eval=48, stream_offset=info["role_stream_offset"],
        eval_offset=info["role_eval_offset"], init_offset=info["role_init_offset"],
        axis_perm=(1, 2, 0), axis_names=("role_q", "role_r", "role_p"),
    )
    assert a["oracle"]._axis_names != b["oracle"]._axis_names
    assert float((a["oracle"]._axes - b["oracle"]._axes).abs().max().item()) > 1e-2
    for pa, pb in zip(a["model"].parameters(), b["model"].parameters()):
        assert float((pa - pb).abs().max().item()) == 0.0
    assert float((a["eval_logits"] - b["eval_logits"]).abs().max().item()) == 0.0


def test_contamination_3_entity_perm_equivariance_and_zero_target_leak():
    info = load_r3_lock()
    gen = torch.Generator().manual_seed(info["order_permutation_seeds"][0] + info["role_init_offset"])
    x = torch.randn(6, 6, 4, generator=gen)
    ctx = torch.randint(2, (6,), generator=gen)
    perm = (5, 2, 0, 4, 1, 3)

    for k_max in ALLOWED_K_MAX:
        torch.manual_seed(info["order_permutation_seeds"][0] + k_max)
        model = AutonomousFieldNet(ambient_dim=4, k_max=k_max)
        eq_obs = check_entity_permutation_equivariance(model, x, ctx, perm=perm)
        eq_hid = check_entity_permutation_equivariance(model, x, None, perm=perm)
        assert eq_obs["max_diff"] < 1e-6
        assert eq_hid["max_diff"] < 1e-6

        x_pert = x.clone()
        x_pert[:, 3, :] = 12345.0
        model.eval()
        with torch.no_grad():
            orig = model.reconstruct_held_out(x, ctx, target_idx=3)
            pert = model.reconstruct_held_out(x_pert, ctx, target_idx=3)
            assert float((orig - pert).abs().max().item()) == 0.0
            orig_hid = model.reconstruct_held_out(x, None, target_idx=3)
            pert_hid = model.reconstruct_held_out(x_pert, None, target_idx=3)
            assert float((orig_hid - pert_hid).abs().max().item()) == 0.0


def test_contamination_4_delayed_arrival_and_missing_exclusion():
    info = load_r3_lock()
    s = info["hidden_context_seeds"][1]
    delay = 3
    oracle = OracleSceneProcess(
        seed=s, true_rank=2, regime_family="weak_complementary",
        delay=delay, missing_rate=0.5, expose_context=False,
        stream_offset=info["role_stream_offset"],
    )
    torch.manual_seed(s + info["role_init_offset"])
    model = AutonomousFieldNet(ambient_dim=4, k_max=4)
    init_state = [p.detach().clone() for p in model.parameters()]
    for tick in range(delay):
        assert oracle.step_uniform_and_drain(tick, 12) == []
    for p0, p1 in zip(init_state, model.parameters()):
        assert float((p0 - p1).abs().max().item()) == 0.0

    arrived = oracle.drain_arrived(delay)
    assert len(arrived) == 1
    assert arrived[0].arrival_tick - arrived[0].issue_tick == delay
    assert arrived[0].public_ctx_or_none is None

    # All-missing batch must yield zero BCE loss and exact NaN/flip invariance.
    rec_all_miss_nan = PublicReceipt(
        x_obs=arrived[0].x_obs,
        public_ctx_or_none=None,
        chosen_action=arrived[0].chosen_action,
        delayed_bit_on_arrival=torch.full_like(arrived[0].delayed_bit_on_arrival, float("nan")),
        propensity=arrived[0].propensity,
        issue_tick=arrived[0].issue_tick,
        arrival_tick=arrived[0].arrival_tick,
        missing_bit=torch.ones_like(arrived[0].missing_bit),
    )
    loss, metrics = receipt_loss(model, rec_all_miss_nan, target_idx=0)
    assert torch.isfinite(loss)
    assert metrics["n_valid"] == 0
    assert metrics["loss_bce"] == 0.0


def test_contamination_5_object_graph_isolation_and_negative_control():
    info = load_r3_lock()
    suite = run_contamination_suite(info)
    assert suite["all_passed"] is True, suite

    # Negative control: direct ref and closure ref MUST be caught by traversal.
    oracle = OracleSceneProcess(
        seed=info["train_seeds"][3], true_rank=1, regime_family="weak_complementary",
        stream_offset=info["role_stream_offset"],
    )
    m_bad_attr = AutonomousFieldNet(ambient_dim=4, k_max=2)
    m_bad_attr._leaked_ref = oracle  # type: ignore[attr-defined]
    res_attr = verify_object_graph_isolation([m_bad_attr], oracle)
    assert res_attr["ok"] is False
    assert len(res_attr["oracle_ref_hits"]) >= 1

    m_bad_closure = AutonomousFieldNet(ambient_dim=4, k_max=2)
    m_bad_closure._leaked_fn = lambda: oracle._sign  # type: ignore[attr-defined]
    res_cl = verify_object_graph_isolation([m_bad_closure], oracle)
    assert res_cl["ok"] is False
    assert len(res_cl["closure_hits"]) >= 1


def test_runtime_defaults_and_evidence_schema_and_hygiene():
    assert policies.DEFAULT == "direct"
    assert policies.DEFAULT_STYLE == "mlp"

    # Check source files for public-safe hygiene.
    for rel in ("studies/rc2/roles_discovery.py", "studies/rc2/tests/test_r3_discovery.py"):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        hit = HYGIENE_RE.search(text)
        assert hit is None, f"hygiene match in {rel}: {hit.group(0)}"

    val_dir = REPO_ROOT / "production/rc2/validation/R3"
    jsonl_path = val_dir / "roles_train.jsonl"
    summary_path = val_dir / "audit_summary.json"
    if not jsonl_path.is_file() or not summary_path.is_file():
        pytest.skip("R3 validation evidence not yet generated")

    assert jsonl_path.stat().st_size > 0
    assert jsonl_path.stat().st_size < 5 * 1024 * 1024
    for p in (jsonl_path, summary_path):
        txt = p.read_text(encoding="utf-8")
        hit = HYGIENE_RE.search(txt)
        assert hit is None, f"hygiene match in {p.name}: {hit.group(0)}"

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["node"] == "R3"
    assert summary["all_acceptance_gates_passed"] is True
    assert summary["contamination_tests"]["all_passed"] is True
    assert summary["evidence_sha256"]["roles_train.jsonl"] == sha256_file(jsonl_path)
    assert summary["seed_audit"]["overlap_with_r4"] == []
    assert summary["seed_audit"]["overlap_with_r5"] == []
    assert summary["seed_audit"]["all_in_r3_reserved_range"] is True
    assert summary["seed_audit"]["warmup_seed_excluded_from_jsonl"] is True
    assert summary["architecture"]["uses_static_comp_graph"] is False
    assert summary["architecture"]["legacy_operator_names_used"] is False

    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == summary["aggregates"]["n_runs"]
    required_keys = {
        "schema", "node", "seed", "seed_pool", "init_seed", "stream_seed", "eval_seed",
        "regime_family", "true_rank_oracle_only", "k_max", "expose_context", "permute_entities",
        "graph_kind", "uses_static_comp_graph", "arrived_batches", "first_arrival_tick",
        "min_arrival_lag", "valid_reads", "missing_excluded_reads", "eval_accuracy",
        "eval_held_out_mse", "effective_rank_sum", "active_gate_mean", "shared_cost_mean",
        "perm_equiv_max_diff", "train_ms", "eval_ms", "wall_ms", "rss_peak_mib",
        "config_sha256", "lock_sha256", "plan_sha256", "code_sha256",
        "python", "torch", "numpy", "scipy", "cuda_runtime", "quartz_bin_sha256", "gpu_occupancy",
    }
    ranks_seen, kmax_seen, fam_seen, pools_seen = set(), set(), set(), set()
    for row in rows:
        assert required_keys <= set(row.keys())
        assert row["node"] == "R3"
        assert row["uses_static_comp_graph"] is False
        assert row["min_arrival_lag"] >= row["delay"]
        assert row["perm_equiv_max_diff"] < 1e-6
        ranks_seen.add(row["true_rank_oracle_only"])
        kmax_seen.add(row["k_max"])
        fam_seen.add(row["regime_family"])
        pools_seen.add(row["seed_pool"])
    assert ranks_seen == set(ALLOWED_TRUE_RANKS)
    assert kmax_seen == set(ALLOWED_K_MAX)
    assert fam_seen == {"weak_complementary", "cubic_quartic_bundle"}
    assert pools_seen == {"train_seeds", "hidden_context_seeds", "order_permutation_seeds"}
