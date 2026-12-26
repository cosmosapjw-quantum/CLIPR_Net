"""A02. Tests for clipr_net.capsule and studies/arch/binding.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from clipr_net import policies
from clipr_net.capsule import (
    CapsuleConfig,
    CapsuleConceptualField,
    MeanDecoderControl,
    count_parameters,
    effective_rank,
    match_mean_control_hidden,
    mean_offdiag_cosine,
)
from clipr_net.contract import ContractError
from studies.arch import binding

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "production" / "evidence" / "A02" / "intervention.json"

torch.set_num_threads(1)


def _orth(seed: int, dim: int, det: int = 1) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    return torch.tensor(binding._random_orthogonal(rng, dim, det=det), dtype=torch.float64)


def test_import_hygiene_and_defaults_unchanged():
    assert policies.DEFAULT == "direct"
    assert policies.DEFAULT_STYLE == "mlp"
    cmd = [
        sys.executable,
        "-c",
        "import sys, clipr_net; print('torch' in sys.modules, 'clipr_net.capsule' in sys.modules)",
    ]
    done = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "False False", done.stderr


def test_config_and_input_validation():
    with pytest.raises(ContractError):
        CapsuleConfig(content_dim=1, role_dim=4, rank=2)
    with pytest.raises(ContractError):
        CapsuleConfig(content_dim=4, role_dim=4, rank=2, unbinding="invalid")
    with pytest.raises(ContractError):
        CapsuleConfig(content_dim=4, role_dim=4, rank=2, ridge=0.0)
    with pytest.raises(ContractError):
        CapsuleConfig(content_dim=4, role_dim=4, rank=2, n_queries=0)

    cfg = CapsuleConfig(content_dim=6, role_dim=4, rank=3, n_queries=1, seed=22029901)
    model = CapsuleConceptualField(cfg)
    raw = torch.randn(2, 4, 6)
    roles = torch.randn(2, 4, 4)
    qr = torch.randn(2, 1, 4)
    # All-masked row rejected.
    all_masked = torch.zeros(2, 4, dtype=torch.bool)
    all_masked[1, :] = True
    with pytest.raises(ContractError):
        model(raw, roles, all_masked, qr)
    # Non-bool mask rejected.
    with pytest.raises(ContractError):
        model(raw, roles, torch.zeros(2, 4, dtype=torch.long), qr)
    # Missing query_roles rejected.
    with pytest.raises(ContractError):
        model(raw, roles, None, None)
    # Unexpected query_roles rejected when n_queries=None.
    m_noq = CapsuleConceptualField(CapsuleConfig(content_dim=6, role_dim=4, rank=3, n_queries=None))
    with pytest.raises(ContractError):
        m_noq(raw, roles, None, qr)


@pytest.mark.parametrize("n_queries", [1, None])
def test_joint_slot_permutation_invariance_and_equivariance(n_queries):
    cfg = CapsuleConfig(
        content_dim=8, role_dim=6, rank=5, capsules=4, routing_iters=3,
        outputs=2, n_queries=n_queries, seed=22029902,
    )
    model = CapsuleConceptualField(cfg).double().eval()
    batch = binding.make_regime_a_batch(22029903, 8, content_dim=8, role_dim=6, dtype=torch.float64)
    raw, roles, mask = batch["raw"], batch["roles"], batch["mask"]
    qr = batch["query_roles"] if n_queries is not None else None
    with torch.no_grad():
        y0, a0 = model(raw, roles, mask, qr, details=True)
    rng = np.random.default_rng(22029904)
    for _ in range(6):
        pi = torch.tensor(rng.permutation(raw.shape[1]), dtype=torch.long)
        with torch.no_grad():
            yp, ap = model(raw[:, pi], roles[:, pi], mask[:, pi], qr, details=True)
        torch.testing.assert_close(yp, y0, rtol=1e-11, atol=1e-12)
        torch.testing.assert_close(ap["field"], a0["field"], rtol=1e-11, atol=1e-12)
        torch.testing.assert_close(ap["field_unbound"], a0["field_unbound"], rtol=1e-11, atol=1e-12)
        torch.testing.assert_close(ap["z_cap"], a0["z_cap"], rtol=1e-11, atol=1e-12)
        torch.testing.assert_close(ap["decoded"], a0["decoded"][:, pi], rtol=1e-11, atol=1e-12)
        torch.testing.assert_close(ap["gamma"], a0["gamma"][:, pi], rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("n_queries", [1, None])
def test_role_rotation_equivariance_and_negative_control(n_queries):
    cfg = CapsuleConfig(
        content_dim=8, role_dim=6, rank=5, capsules=4, routing_iters=3,
        outputs=2, n_queries=n_queries, seed=22029905,
    )
    model = CapsuleConceptualField(cfg).double().eval()
    batch = binding.make_regime_a_batch(22029906, 8, content_dim=8, role_dim=6, dtype=torch.float64)
    raw, roles, mask = batch["raw"], batch["roles"], batch["mask"]
    qr = batch["query_roles"] if n_queries is not None else None
    with torch.no_grad():
        y0, a0 = model(raw, roles, mask, qr, details=True)
    for k_idx, det in enumerate((1, 1, -1, -1)):
        q = _orth(22029910 + k_idx, 6, det=det)
        qr_rot = qr @ q.T if qr is not None else None
        with torch.no_grad():
            yr, ar = model(raw, roles @ q.T, mask, qr_rot, details=True)
        torch.testing.assert_close(yr, y0, rtol=1e-11, atol=1e-12)
        torch.testing.assert_close(ar["decoded"], a0["decoded"], rtol=1e-11, atol=1e-12)
        torch.testing.assert_close(ar["gamma"], a0["gamma"], rtol=1e-11, atol=1e-12)
        torch.testing.assert_close(ar["field"], a0["field"] @ q.T, rtol=1e-11, atol=1e-12)
        torch.testing.assert_close(ar["field_unbound"], a0["field_unbound"] @ q.T, rtol=1e-11, atol=1e-12)
        torch.testing.assert_close(ar["p_cap"], a0["p_cap"] @ q.T, rtol=1e-11, atol=1e-12)
    if qr is not None:
        q = _orth(22029920, 6, det=1)
        with torch.no_grad():
            yn, an = model(raw, roles @ q.T, mask, qr, details=True)
        assert float((yn - y0).abs().max().item()) > 1e-3
        # decoded queries `roles` (not `query_roles`), so rotating only observed slots breaks it.
        r_obs_rot = roles.clone()
        r_obs_rot[:, :-1] = r_obs_rot[:, :-1] @ q.T
        with torch.no_grad():
            _, an_obs = model(raw, r_obs_rot, mask, qr, details=True)
        assert float((an_obs["decoded"][mask] - a0["decoded"][mask]).abs().max().item()) > 1e-3


def test_zero_held_out_target_leakage_forward_and_autograd():
    cfg = CapsuleConfig(content_dim=8, role_dim=6, rank=5, capsules=4, routing_iters=3, n_queries=1, seed=22029930)
    model = CapsuleConceptualField(cfg).double().eval()
    h = match_mean_control_hidden(count_parameters(model), 8, 6, 2, n_queries=1, use_role_query=True)
    ctrl = MeanDecoderControl(8, 6, 2, h, n_queries=1, use_role_query=True, seed=22029931).double().eval()
    batch = binding.make_regime_a_batch(22029932, 8, content_dim=8, role_dim=6, dtype=torch.float64)
    raw, roles, mask, qr = batch["raw"], batch["roles"], batch["mask"], batch["query_roles"]

    for net in (model, ctrl):
        with torch.no_grad():
            y0, a0 = net(raw, roles, mask, qr, details=True)
        for fill in (0.0, 1e6, -1e6, float("nan")):
            raw_p = raw.clone()
            raw_p[mask] = fill
            with torch.no_grad():
                yl, al = net(raw_p, roles, mask, qr, details=True)
            assert torch.isfinite(yl).all() and torch.isfinite(al["decoded"]).all()
            assert float((yl - y0).abs().max().item()) == 0.0
            assert float((al["decoded"][mask] - a0["decoded"][mask]).abs().max().item()) == 0.0
            assert float((al["res_obs"] - a0["res_obs"]).abs().max().item()) == 0.0
            if isinstance(net, CapsuleConceptualField):
                assert float((al["field"] - a0["field"]).abs().max().item()) == 0.0
                assert float((al["field_unbound"] - a0["field_unbound"]).abs().max().item()) == 0.0
                assert float((al["gamma"] - a0["gamma"]).abs().max().item()) == 0.0

        # Autograd zero-gradient wrt masked raw targets.
        raw_g = raw.clone().detach().requires_grad_(True)
        yg, ag = net(raw_g, roles, mask, qr, details=True)
        (ag["decoded"][mask].square().sum() + yg.square().sum()).backward()
        assert raw_g.grad is not None
        assert float(raw_g.grad[mask].abs().max().item()) == 0.0


def test_trained_model_preserves_symmetries_and_zero_leakage():
    torch.use_deterministic_algorithms(True)
    cfg = CapsuleConfig(content_dim=8, role_dim=6, rank=5, capsules=4, routing_iters=3, n_queries=1, seed=22029940)
    model = CapsuleConceptualField(cfg)
    train_b = binding.make_regime_a_batch(22029941, 64, content_dim=8, role_dim=6)
    binding._train_model(model, train_b, steps=40, lr=1e-2)
    test_b = binding.make_regime_a_batch(22029942, 8, content_dim=8, role_dim=6)
    raw, roles, mask, qr = test_b["raw"], test_b["roles"], test_b["mask"], test_b["query_roles"]
    with torch.no_grad():
        y0, a0 = model(raw, roles, mask, qr, details=True)
        pi = torch.tensor([3, 1, 4, 0, 2], dtype=torch.long)
        yp, ap = model(raw[:, pi], roles[:, pi], mask[:, pi], qr, details=True)
        torch.testing.assert_close(yp, y0, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(ap["decoded"], a0["decoded"][:, pi], rtol=1e-4, atol=1e-5)
        q = _orth(22029943, 6, det=1).float()
        yr, ar = model(raw, roles @ q.T, mask, qr @ q.T, details=True)
        torch.testing.assert_close(yr, y0, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(ar["decoded"], a0["decoded"], rtol=1e-4, atol=1e-5)
        raw_p = raw.clone()
        raw_p[mask] = 1e6
        yl, al = model(raw_p, roles, mask, qr, details=True)
        assert float((yl - y0).abs().max().item()) == 0.0
        assert float((al["decoded"][mask] - a0["decoded"][mask]).abs().max().item()) == 0.0


def test_collapse_metric_fires_on_constant_roles():
    cfg = CapsuleConfig(content_dim=8, role_dim=6, rank=5, capsules=4, routing_iters=3, n_queries=1, seed=22029950)
    model = CapsuleConceptualField(cfg).eval()
    batch = binding.make_regime_a_batch(22029951, 16, content_dim=8, role_dim=6)
    with torch.no_grad():
        _, a_div = model(batch["raw"], batch["roles"], batch["mask"], batch["query_roles"], details=True)
        r_const = batch["roles"][:, :1, :].expand_as(batch["roles"]).clone()
        _, a_col = model(batch["raw"], r_const, batch["mask"], batch["query_roles"], details=True)
    assert float(effective_rank(a_div["p_cap"]).item()) > float(effective_rank(a_col["p_cap"]).item()) + 0.5
    assert float(effective_rank(a_div["field"]).item()) > float(effective_rank(a_col["field"]).item()) + 1.0
    assert float(mean_offdiag_cosine(a_col["p_cap"]).item()) > 0.999
    assert float(mean_offdiag_cosine(a_col["p_cap"]).item()) > float(mean_offdiag_cosine(a_div["p_cap"]).item()) + 0.02


def test_seed_disjointness():
    audit = binding.verify_seed_disjointness()
    assert audit["ok"] is True, audit
    assert audit["collisions"] == []
    assert audit["v1_overlap"] == []


@pytest.mark.skipif(not EVIDENCE.is_file(), reason="requires generated A02 intervention.json")
def test_intervention_evidence_contract_and_claims():
    raw_bytes = EVIDENCE.read_bytes()
    assert len(raw_bytes) < 500 * 1024
    text = raw_bytes.decode("utf-8")
    def _walk_strings(obj):
        if isinstance(obj, str):
            assert not obj.startswith("/"), obj
        elif isinstance(obj, dict):
            for v in obj.values():
                _walk_strings(v)
        elif isinstance(obj, list):
            for v in obj:
                _walk_strings(v)

    data = json.loads(text)
    _walk_strings(data)
    assert data["schema"] == "clipr-a02-intervention/1"
    assert data["node"] == "A02"
    assert data["default_policy"] == "direct" and data["default_style"] == "mlp"
    assert data["seed_audit"]["ok"] is True

    # Symmetries and zero leakage strictly met in float64.
    for mode in ("queried", "gram_readout"):
        s64 = data["symmetries_and_leakage"][mode]["float64"]
        assert max(s64["slot_permutation_max_abs_diff"].values()) < 1e-11
        assert max(s64["role_rotation_max_abs_diff"].values()) < 1e-11
        assert max(s64["zero_leakage_forward_max_abs_diff"].values()) == 0.0
        assert max(s64["zero_leakage_autograd_max_abs_grad"].values()) == 0.0

    # Equal-parameter-budget verification for mean controls.
    for reg_key in ("regime_a_role_bound_retrieval", "regime_b_mux_role_exchange"):
        budget = data[reg_key]["budget"]
        cap_p = budget["capsule_gram"]["params"]
        for ctrl_name in ("mean_hr_control", "mean_role_control"):
            ratio = budget[ctrl_name]["params"] / cap_p
            assert 0.85 <= ratio <= 1.15, (reg_key, ctrl_name, ratio)

    # Separated reporting of causal intervention and unobserved target recovery in Regime A.
    ra = data["regime_a_role_bound_retrieval"]
    assert "causal_role_intervention" in ra and "held_out_target_recovery" in ra
    assert ra["causal_role_intervention"]["swap_action_flip_rate"]["mean"] > 0.2
    assert ra["causal_role_intervention"]["swap_tracks_swapped_label_acc"]["mean"] > 0.7

    # Regime C mean-sufficient control honestly drops role-identification claim if no gain.
    rc = data["regime_c_mean_sufficient_control"]
    c_r2 = rc["claims_novel_rotation"]["masked_r2_vs_mean_hr"]
    if c_r2["mean_signed_advantage"] < c_r2["min_margin"]:
        assert c_r2["role_identification_claim"] == "dropped_no_gain_vs_mean_control"
