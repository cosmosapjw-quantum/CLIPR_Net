"""Unit, invariant, leakage, and evidence tests for A04 operators study."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from clipr_net import policies
from clipr_net.board import BoardConfig, RelationalBoard, sfl_loss
from studies.arch.operators import (
    DEFAULT_CSV_OUT,
    DEFAULT_JSON_OUT,
    OperatorConfig,
    RoleFieldOperatorNet,
    _audit_zero_leakage,
    make_legacy_data,
    make_role_field_data,
    make_streaming_history_episode,
    verify_seed_disjointness,
)

ROOT = Path(__file__).resolve().parents[1]


def test_defaults_and_torch_free_import():
    code = (
        "import sys, clipr_net; "
        "assert 'torch' not in sys.modules; "
        "from clipr_net import policies; "
        "assert policies.DEFAULT == 'direct'; "
        "assert policies.DEFAULT_STYLE == 'mlp'"
    )
    proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert policies.DEFAULT == "direct"
    assert policies.DEFAULT_STYLE == "mlp"


def test_seed_disjointness():
    audit = verify_seed_disjointness()
    assert audit["ok"], audit
    assert audit["j_collisions"] == []
    assert audit["a02_collisions"] == []
    assert audit["a03_collisions"] == []
    assert audit["v1_overlap"] == []


def test_legacy_hr_is_exact_affine_loo_mean_and_leakage_difference():
    torch.set_num_threads(1)
    torch.manual_seed(22040001)
    x, idx, lbl = make_legacy_data(16, 22040002)
    cfg = BoardConfig(4, 1, 6, 4, seed=22040003)
    model = RelationalBoard(cfg)
    model.eval()

    # Exact algebraic equality between held_out(x) and affine map of leave-one-out mean.
    with torch.no_grad():
        target = x.flatten(2).transpose(1, 2)
        loo_mean = (target.sum(1, keepdim=True) - target) / (model.n - 1)
        hr_pred = model.held_out(x)
        affine = loo_mean @ model.hr.weight.T + model.hr.bias
        torch.testing.assert_close(hr_pred, affine, rtol=0.0, atol=1e-6)

    # held_out(x)[:, j] excludes site j algebraically (grad==0, exact 0.0 in float64),
    # whereas float32 (sum - a) suffers catastrophic cancellation at +1e5.
    # Full forward DOES read site j directly (non-zero diff and non-zero grad).
    site_j = 3
    x_req = x[:8].clone().detach().requires_grad_(True)
    x_bump = x_req.detach().clone()
    x_bump[:, :, 0, site_j] += 1e5
    with torch.no_grad():
        f32_diff = float((model.held_out(x_bump)[:, site_j, :] - model.held_out(x_req)[:, site_j, :]).abs().max())
        assert f32_diff < 1e-2  # cancellation residual, not true signal leakage
        assert float((model(x_bump) - model(x_req)).abs().max()) > 0.0
    model.held_out(x_req)[:, site_j, :].sum().backward()
    assert float(x_req.grad[:, :, 0, site_j].abs().max()) == 0.0

    m64 = RelationalBoard(cfg).double()
    m64.eval()
    x64 = x[:8].double()
    xb64 = x64.clone()
    xb64[:, :, 0, site_j] += 1e5
    with torch.no_grad():
        assert float((m64.held_out(xb64)[:, site_j, :] - m64.held_out(x64)[:, site_j, :]).abs().max()) == 0.0

    # Verify sfl_loss switches cleanly drop base_weight and hr_weight terms.
    logits, aux = model(x, details=True)
    loss_full = sfl_loss(logits, aux, idx, lbl, grid=x, base_weight=0.25, hr_weight=0.10)
    loss_no_sfl = sfl_loss(logits, aux, idx, lbl, grid=x, base_weight=0.0, hr_weight=0.10)
    loss_no_hr = sfl_loss(logits, aux, idx, lbl, grid=x, base_weight=0.25, hr_weight=0.0)
    expected_base = F.binary_cross_entropy_with_logits(aux["base"].T.gather(1, idx), lbl)
    expected_hr = F.mse_loss(aux["prediction"], x.flatten(2).transpose(1, 2))
    torch.testing.assert_close(loss_full - loss_no_sfl, 0.25 * expected_base, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(loss_full - loss_no_hr, 0.10 * expected_hr, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("use_hr,use_crs,use_lc,use_alin,binding", [
    (True, True, True, True, True),
    (False, True, True, True, True),
    (True, False, True, True, True),
    (True, True, False, True, True),
    (True, True, True, False, True),
    (True, True, True, True, False),
])
def test_role_field_zero_heldout_leakage_and_no_dense_bypass(
    use_hr: bool, use_crs: bool, use_lc: bool, use_alin: bool, binding: bool
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    raw, roles, mask, q_roles, _ = make_role_field_data(16, 22040021, mode="rotated")
    cfg = OperatorConfig(
        use_hr=use_hr, use_crs=use_crs, use_lc=use_lc, use_alin=use_alin, binding=binding,
        seed=22040022, comp_seed=22040023,
    )
    model = RoleFieldOperatorNet(cfg)
    leak = _audit_zero_leakage(model, raw, roles, mask, q_roles)
    assert leak["zero_heldout_leakage"], leak
    assert leak["autograd_grad_leak_masked"] == 0.0
    assert all(v == 0.0 for v in leak["fwd_diff_on_1e5_masked_bump"].values())
    with torch.no_grad():
        _, aux = model(raw, roles, mask, q_roles)
        assert aux["alin_stats"]["dense_mask_bypass"] is False
        if use_alin:
            assert aux["alin_stats"]["edges_executed"] < aux["alin_stats"]["edges_possible"]


def test_role_field_sign_inversion_lc_and_binding_destruction():
    torch.set_num_threads(1)
    raw, roles, mask, q_roles, _ = make_role_field_data(16, 22040031, mode="rotated")
    model = RoleFieldOperatorNet(OperatorConfig(seed=22040032, comp_seed=22040033))
    model.eval()
    with torch.no_grad():
        _, aux_pos = model(raw, roles, mask, q_roles, crs_sign=1.0)
        _, aux_zero = model(raw, roles, mask, q_roles, crs_sign=0.0)
        _, aux_neg = model(raw, roles, mask, q_roles, crs_sign=-1.0)
        torch.testing.assert_close(aux_neg["signed_q"], -aux_pos["signed_q"], rtol=1e-5, atol=1e-6)
        assert float(aux_zero["signed_q"].abs().max().item()) == 0.0

        _, aux_lc1 = model(raw, roles, mask, q_roles, lc_mode="unit_ungated")
        _, aux_lc0 = model(raw, roles, mask, q_roles, lc_mode="zero_dropped")
        assert float((aux_lc1["gate"] - 1.0).abs().max().item()) == 0.0
        assert float(aux_lc0["gate"].abs().max().item()) == 0.0

        _, aux_intact = model(raw, roles, mask, q_roles)
        _, aux_shuf = model(raw, roles, mask, q_roles, role_shuffle=True, role_shuffle_seed=22040034)
        _, aux_zrole = model(raw, roles, mask, q_roles, zero_roles=True)
        assert float((aux_intact["decoded"] - aux_shuf["decoded"]).abs().max().item()) > 1e-3
        assert float((aux_intact["field"] - aux_zrole["field"]).abs().max().item()) > 1e-3


def test_history_reuse_and_guarded_reset_on_role_reversal():
    torch.set_num_threads(1)
    ep = make_streaming_history_episode(22040041, n_episodes=32, n_turns=10, switch_turn=5)
    model = RoleFieldOperatorNet(OperatorConfig(seed=22040042, comp_seed=22040043))
    model.eval()
    with torch.no_grad():
        # Warm-up on turns 0..4 (consistent world).
        hf = None
        hg = None
        for t in range(5):
            _, aux = model(
                ep["raw"][t], ep["roles"][t], ep["mask"][t], ep["q_roles"][t],
                history_field=hf, history_gram=hg, history_rho=0.85, guarded_reset=True, reset_thresh=0.45,
            )
            hf = aux["field"]
            hg = aux["gram_tot"]
        # Cold reset ignores history (reset_mask all False, field == field_curr).
        _, aux_cold = model(
            ep["raw"][5], ep["roles"][5], ep["mask"][5], ep["q_roles"][5],
            history_field=hf, history_gram=hg, history_rho=0.0,
        )
        torch.testing.assert_close(aux_cold["field"], aux_cold["field_curr"], rtol=0.0, atol=0.0)
        # Guarded reset checks observed mismatch only (zero leakage from masked entries at t=5).
        r_bump = ep["raw"][5].clone()
        r_bump[ep["mask"][5]] += 1e5
        l0, a0 = model(
            ep["raw"][5], ep["roles"][5], ep["mask"][5], ep["q_roles"][5],
            history_field=hf, history_gram=hg, history_rho=0.85, guarded_reset=True, reset_thresh=0.45,
        )
        l1, a1 = model(
            r_bump, ep["roles"][5], ep["mask"][5], ep["q_roles"][5],
            history_field=hf, history_gram=hg, history_rho=0.85, guarded_reset=True, reset_thresh=0.45,
        )
        assert float((l1 - l0).abs().max().item()) == 0.0
        assert torch.equal(a0["reset_mask"], a1["reset_mask"])
        assert float((a1["obs_mismatch"] - a0["obs_mismatch"]).abs().max().item()) == 0.0


@pytest.mark.skipif(not (DEFAULT_JSON_OUT.is_file() and DEFAULT_CSV_OUT.is_file()), reason="evidence not generated")
def test_evidence_artifacts_schema_and_limits():
    assert DEFAULT_JSON_OUT.stat().st_size + DEFAULT_CSV_OUT.stat().st_size < 500 * 1024
    data = json.loads(DEFAULT_JSON_OUT.read_text(encoding="utf-8"))
    assert data["node"] == "A04"
    assert data["default_policy"] == "direct/mlp"
    assert data["checks"]["seed_disjoint_ok"] is True
    assert data["checks"]["role_field_zero_heldout_leakage"] is True
    assert data["legacy_board"]["leakage_audit"]["held_out_fn_grad_leak_max"] == 0.0
    assert data["checks"]["legacy_held_out_fn_zero_leakage"] is False  # f32 sum-minus-self cancellation disclosed
    assert data["checks"]["legacy_full_forward_zero_leakage"] is False
    assert data["checks"]["legacy_hr_reduces_to_static_summary"] is True
    assert data["checks"]["alin_dense_mask_bypass_any"] is False
    assert data["checks"]["default_unchanged"] is True
    assert data["operator_verdicts"]["legacy_hr"]["status"] == "demoted_static"
    assert data["operator_verdicts"]["legacy_hr"]["reduces_to_static"] is True
    assert data["operator_verdicts"]["active_history_reuse_unguarded"]["status"] == "demoted_static"
    assert data["operator_verdicts"]["rf_hr"]["status"] == "retained_recon_only"
    assert data["operator_verdicts"]["rf_binding"]["status"] == "retained"
    assert data["operator_verdicts"]["active_history_reuse_guarded"]["status"] == "retained"
    # Principle 8 separation: no combined score key blending task utility and reconstruction.
    rf_full = data["role_field_path"]["variants"]["rf_full"]
    assert "task_utility" in rf_full and "reconstruction" in rf_full
    assert set(rf_full["task_utility"]).isdisjoint(set(rf_full["reconstruction"]))
    # Role reversal separates binding from static controls.
    rr = data["role_reversal_vs_static"]
    assert rr["role_reversal_swap"]["rf_full"]["task_acc"]["mean"] > rr["role_reversal_swap"]["mean_ctrl_with_role"]["task_acc"]["mean"] + 0.30

    with DEFAULT_CSV_OUT.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == data["csv_row_count"]
    assert all(row["dense_mask_bypass"] == "False" for row in rows)
