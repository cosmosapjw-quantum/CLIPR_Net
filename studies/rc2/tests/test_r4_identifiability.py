"""Tests for RC2 R4 identifiability protocol, 2-split freeze, and evidence integrity."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re

import numpy as np
import pytest
import torch

from clipr_net import policies
from studies.arch.autonomous_roles import Roles
from studies.rc2.identifiability import (
    DEFAULT_OUT_PATH,
    ID_LEVELS,
    R4_SEED_POOLS,
    REPO_ROOT,
    SCHEMA_VERSION,
    SubspaceRolesNet,
    _align_response_sign_on_alignment_split,
    _make_subspace_axes,
    _sample_same_s_witness,
    _sample_subspace_scenes,
    _train_subspace_roles,
    configure_cpu_determinism,
    freeze_module,
    load_r4_lock,
    run_condition_a_gauge_glr,
    state_dict_sha256,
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


def test_r4_lock_seed_disjointness_and_thresholds():
    info = load_r4_lock()
    lo, hi = info["reserved_range"]
    all_base = []
    for name in R4_SEED_POOLS:
        seeds = info["pools"][name]
        assert len(seeds) == 24
        all_base.extend(seeds)
    assert len(all_base) == 168
    assert len(set(all_base)) == 168
    assert all(lo <= s <= hi for s in all_base)

    lock = json.loads((REPO_ROOT / "production/rc2/validation/L1/lock.json").read_text(encoding="utf-8"))
    pools = lock["seed_pools"]
    for other in ("B1", "R3", "J2", "R5", "A1", "Q1"):
        olo, ohi = int(pools[other]["reserved_range"][0]), int(pools[other]["reserved_range"][1])
        assert all(not (olo <= s <= ohi) for s in all_base)

    th = info["thresholds"]
    assert th["null_fdr_max"] == 0.05
    assert th["subspace_frobenius_max"] == 0.25
    assert th["intervention_sign_acc_min"] == 0.90
    assert th["jacobian_cond_max"] == 10.0
    assert th["quad_equiv_tol_max"] == 1e-12


def test_two_split_freeze_eval_poison_invariance():
    info = load_r4_lock()
    c_seed = info["pools"]["cluster_seeds"][0]
    a_seed = info["pools"]["alignment_split_seeds"][0]
    e_seed = info["pools"]["unseen_rotation_seeds"][0]
    env_rng = torch.Generator().manual_seed(c_seed)
    axes, _, _ = _make_subspace_axes(env_rng, ambient_dim=4, overlap=0.0, n_contexts=2)

    configure_cpu_determinism(c_seed + info["role_init_offset"])
    model = SubspaceRolesNet(ambient_dim=4, rank_cap=4, n_contexts=2)
    _train_subspace_roles(
        model=model,
        axes=axes,
        sign=1.0,
        stream_seed=c_seed + info["role_stream_offset"],
        rounds=20,
        batch_size=32,
    )
    sha_before = freeze_module(model)
    align_before = _align_response_sign_on_alignment_split(model, axes, 1.0, a_seed, n_align=64)

    # Poison evaluation split with wild scaling, rotation, and inverted labels.
    ev_rng = torch.Generator().manual_seed(e_seed + info["role_eval_offset"])
    x_ev, c_ev, _, _ = _sample_subspace_scenes(ev_rng, 64, axes, sign=1.0)
    x_poison = (x_ev + 1e5) * -17.0
    with torch.no_grad():
        _ = model(x_ev, c_ev)
        _ = model(x_poison, c_ev)
        _ = model(x_ev.flip(1), 1 - c_ev)

    align_after = _align_response_sign_on_alignment_split(model, axes, 1.0, a_seed, n_align=64)
    assert state_dict_sha256(model) == sha_before
    assert align_after["sha256"] == align_before["sha256"]
    assert all(not p.requires_grad for p in model.parameters())


def test_condition_a_glr_gauge_and_quadratic_reduction():
    info = load_r4_lock()
    res = run_condition_a_gauge_glr(info, n_eval=64)
    assert res["n_seeds"] == 24
    assert res["identification_level"] == "response_or_subspace_only"
    assert res["threshold_passed"] is True
    assert res["summary"]["max_glr_diff"] <= 1e-12
    assert res["summary"]["max_quad_diff"] <= 1e-12
    assert res["summary"]["min_axis_shift"] > 0.1


def test_same_s_witness_algebraic_identity():
    wa = torch.tensor([-1.0, -1.0, 1.0, 1.0], dtype=torch.float64)
    wb = torch.tensor([-math.sqrt(2.0), 0.0, 0.0, math.sqrt(2.0)], dtype=torch.float64)
    assert abs(float(wa.mean() - wb.mean())) <= 1e-14
    assert abs(float((wa**2).sum() / 3.0 - (wb**2).sum() / 3.0)) <= 1e-14
    assert abs(float((wa**4).sum()) - 4.0) <= 1e-12
    assert abs(float((wb**4).sum()) - 8.0) <= 1e-12
    rng = torch.Generator().manual_seed(42)
    x, m4, sc = _sample_same_s_witness(rng, 128, 1.0)
    assert torch.allclose(x.mean(dim=1), torch.zeros(128, 1, dtype=torch.float64), atol=1e-14)
    assert torch.allclose((x**2).sum(dim=1) / 3.0, torch.full((128, 1), 4.0 / 3.0, dtype=torch.float64), atol=1e-14)
    assert set(round(float(v), 6) for v in m4.tolist()) == {4.0, 8.0}
    assert set(round(float(v), 6) for v in sc.tolist()) == {-1.0, 1.0}


def test_runtime_defaults_unchanged():
    assert policies.DEFAULT == "direct"
    # Verify Roles class remains callable and unchanged in default style assumptions.
    roles = Roles().double()
    assert roles.axes.shape == (2, 4, 2)


def test_identification_json_artifact_and_hygiene():
    assert DEFAULT_OUT_PATH.is_file(), "run python -B -m studies.rc2.identifiability first"
    raw_bytes = DEFAULT_OUT_PATH.read_bytes()
    assert 0 < len(raw_bytes) < 5 * 1024 * 1024
    text = raw_bytes.decode("utf-8")
    data = json.loads(text)

    assert data["schema"] == SCHEMA_VERSION
    assert data["node"] == "R4"
    assert data["default_promotion_allowed"] is False
    assert data["condition_count"] == 10
    assert data["protocol"]["strict_two_split"] is True
    assert data["protocol"]["refit_on_eval"] is False
    assert data["protocol"]["rotate_on_eval"] is False
    assert data["meter"]["status"] == "valid"
    assert data["meter"]["missing_phases"] == []
    assert data["meter"]["detection_flags"]["fake_wait"] is False
    assert data["meter"]["detection_flags"]["missing_phase"] is False
    assert data["environment"]["torch_cuda_available"] is False
    assert data["environment"]["runtime_defaults"] == {
        "policies_default": "direct",
        "default_style": "mlp",
        "quartz_cpu_mode": "observe_only",
        "quartz_active": False,
        "quartz_cpu_plus_gpu": False,
    }

    expected_conditions = {
        "a_gauge_glr_quadratic_reduction",
        "b1_unseen_rotation_overlap_sweep",
        "b2_degenerate_coincident_rho1",
        "c_observed_vs_hidden_context",
        "d_role_swap_and_axis_intervention",
        "e_same_S_fourth_moment_counterexample",
        "f_zero_marginal_complementary_product",
        "g_cubic_quartic_nonlinear_interaction",
        "h_disappearance_reversal_reappearance",
        "i_pure_fair_coin_null",
    }
    assert set(data["conditions"].keys()) == expected_conditions
    for cid, cobj in data["conditions"].items():
        assert cobj["n_seeds"] == 24, cid
        assert cobj["identification_level"] in ID_LEVELS, cid

    assert data["conditions"]["a_gauge_glr_quadratic_reduction"]["identification_level"] == "response_or_subspace_only"
    assert data["conditions"]["b2_degenerate_coincident_rho1"]["identification_level"] == "none"
    assert data["conditions"]["e_same_S_fourth_moment_counterexample"]["necessity_scope"] == "strictly_relative_to_quadratic_statistic_S_only"
    assert data["conditions"]["e_same_S_fourth_moment_counterexample"]["beats_direct_fourth_moment_stat"] is False
    assert data["conditions"]["i_pure_fair_coin_null"]["identification_level"] == "none"

    # Hygiene scan across new tracked files and evidence JSON.
    for path in (
        REPO_ROOT / "studies/rc2/identifiability.py",
        REPO_ROOT / "studies/rc2/tests/test_r4_identifiability.py",
        DEFAULT_OUT_PATH,
    ):
        hits = _hygiene_hits(path.read_text(encoding="utf-8"))
        assert hits == [], f"hygiene hit in {path.name}: {hits}"
