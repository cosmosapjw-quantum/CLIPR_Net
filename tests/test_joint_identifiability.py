"""Tests for J03 delayed-feedback identification, commitments, and null error control."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from clipr_net import joint, policies
from clipr_net.contract import ContractError
from studies.joint import generators as gen
from studies.joint import identifiability as j03

ROOT = Path(__file__).resolve().parents[1]


def _make_probe(
    *,
    scope: str = "test-scope",
    generation: int = 1,
    t: int = 0,
    context: int = 3,
    action: str = "c",
    propensity: dict[str, float] | None = None,
    policy_hash: str | None = None,
    rng_state_id: str = "rng-0",
    due: int = 1,
    expiry: int = 10,
    proposal_id: str | None = "p0",
    require_fixed_pi: bool = True,
) -> tuple[joint.DelayedProbeEvent, str]:
    prop = {"c": 0.5, "d": 0.5} if propensity is None else dict(propensity)
    ph = hashlib.sha256(f"pol:{scope}:{generation}:{t}".encode()).hexdigest() if policy_hash is None else policy_hash
    comm = joint.compute_probe_event_commit(
        scope,
        generation,
        t,
        context,
        prop,
        ph,
        rng_state_id,
        require_fixed_pi=require_fixed_pi,
    )
    ev = joint.DelayedProbeEvent(
        scope=scope,
        generation=generation,
        t=t,
        context=context,
        action=action,
        propensity=prop,
        propensity_commit=comm,
        policy_hash=ph,
        proposal_id=proposal_id,
        due=due,
        expiry=expiry,
    )
    return ev, rng_state_id


def test_default_policy_and_style_unchanged():
    assert policies.DEFAULT == "direct"
    assert policies.DEFAULT_STYLE == "mlp"


def test_score_commitment_before_readout_and_tamper_rejection():
    scores = [0.25, -0.5, 0.0, 1.25]
    comm = joint.commit_frozen_scores("s", 2, 7, scores, model_tag="m1", tie_break_seed_id="t1")
    joint.verify_frozen_scores(comm, "s", 2, 7, scores, model_tag="m1", tie_break_seed_id="t1")

    for bad_scores in ([0.2500001, -0.5, 0.0, 1.25], [0.25, -0.5, 0.0], [float("nan"), 0.0]):
        with pytest.raises(ContractError):
            joint.verify_frozen_scores(comm, "s", 2, 7, bad_scores, model_tag="m1", tie_break_seed_id="t1")

    with pytest.raises(ContractError):
        joint.verify_frozen_scores(comm, "s", 2, 8, scores, model_tag="m1", tie_break_seed_id="t1")
    with pytest.raises(ContractError):
        joint.verify_frozen_scores(comm, "s", 3, 7, scores, model_tag="m1", tie_break_seed_id="t1")
    with pytest.raises(ContractError):
        joint.verify_frozen_scores(comm, "other", 2, 7, scores, model_tag="m1", tie_break_seed_id="t1")
    with pytest.raises(ContractError):
        joint.verify_frozen_scores(comm, "s", 2, 7, scores, model_tag="m2", tie_break_seed_id="t1")
    with pytest.raises(ContractError):
        joint.verify_frozen_scores(comm, "s", 2, 7, scores, model_tag="m1", tie_break_seed_id="t2")

    dec = joint.FrozenScoreDecision(
        commitment=comm,
        selected_index=3,
        selected_sign=1,
        policy_hash=hashlib.sha256(b"p").hexdigest(),
    )
    assert dec.selected_index == 3
    with pytest.raises(ContractError):
        joint.FrozenScoreDecision(
            commitment=comm,
            selected_index=3,
            selected_sign=0,
            policy_hash=hashlib.sha256(b"p").hexdigest(),
        )


def test_propensity_positivity_missing_extreme_mismatch_rejected():
    # Valid fixed pi=1/2
    assert joint.validate_logged_propensity_pair({"c": 0.5, "d": 0.5}) == {"c": 0.5, "d": 0.5}
    assert joint.classify_propensity_support({"c": 0.0, "d": 1.0}) == "UNIDENTIFIED"
    assert joint.classify_propensity_support({"c": 1e-9, "d": 1.0 - 1e-9}, min_propensity=1e-6) == "WEAK_SUPPORT"

    bad_inputs = [
        None,
        {},
        {"c": 0.5},
        {"c": None, "d": 0.5},
        {"c": float("nan"), "d": 0.5},
        {"c": float("inf"), "d": -float("inf")},
        {"c": 0.4, "d": 0.5},
        {"c": 0.0, "d": 1.0},
        {"c": 1.0, "d": 0.0},
        {"c": 1e-9, "d": 1.0 - 1e-9},
        {"c": 0.6, "d": 0.4},  # violates require_fixed_pi=True
    ]
    for bad in bad_inputs:
        with pytest.raises(ContractError):
            joint.validate_logged_propensity_pair(bad, min_propensity=1e-6, require_fixed_pi=True)

    # Estimators never substitute 1/2 or clip bad propensities.
    arms = np.array([1, 0, 1, 0], dtype=np.int8)
    rew = np.array([1, 0, 1, 1], dtype=np.int8)
    with pytest.raises(ContractError):
        joint.estimate_ipw_d3(arms, rew, None)
    with pytest.raises(ContractError):
        joint.estimate_ipw_d3(arms, rew, [0.5, 0.5, 0.0, 0.5], require_fixed_pi=False)
    with pytest.raises(ContractError):
        joint.estimate_ipw_d3(arms, rew, [0.5, 0.5, 1e-9, 0.5], min_propensity=1e-6, require_fixed_pi=False)
    with pytest.raises(ContractError):
        joint.estimate_snipw_d3(arms, rew, {"c": [0.5, 0.5, 0.5, 0.5], "d": [0.5, 0.5, 0.4, 0.5]}, require_fixed_pi=False)

    # Valid non-0.5 propensity when explicitly allowed (require_fixed_pi=False)
    ipw = joint.estimate_ipw_d3(
        arms,
        rew,
        {"c": [0.25] * 4, "d": [0.75] * 4},
        min_propensity=0.1,
        require_fixed_pi=False,
    )
    snipw = joint.estimate_snipw_d3(
        arms,
        rew,
        {"c": [0.25] * 4, "d": [0.75] * 4},
        min_propensity=0.1,
        require_fixed_pi=False,
    )
    assert math.isfinite(ipw["sum_inv_pi"]) and math.isfinite(ipw["sum_inv_pi_sq"])
    assert snipw["defined"] is True and snipw["auxiliary_only"] is True
    assert snipw["exact_law_available"] is False


def test_probe_commitment_mismatch_and_forbidden_event_fields():
    ev, rid = _make_probe(t=0, context=5)
    joint.verify_probe_event_commit(ev, rid)
    with pytest.raises(ContractError):
        joint.verify_probe_event_commit(ev, "wrong-rng-id")

    base_map = {
        "scope": ev.scope,
        "generation": ev.generation,
        "t": ev.t,
        "context": ev.context,
        "action": ev.action,
        "propensity": dict(ev.propensity),
        "propensity_commit": ev.propensity_commit,
        "policy_hash": ev.policy_hash,
        "proposal_id": ev.proposal_id,
        "due": ev.due,
        "expiry": ev.expiry,
    }
    assert joint.DelayedProbeEvent.from_mapping(base_map) == ev
    for forbidden in ("unselected_reward", "p_c", "walsh_mask", "change_point", "delay_mean", "seed", "b"):
        bad = dict(base_map)
        bad[forbidden] = 1
        with pytest.raises(ContractError):
            joint.DelayedProbeEvent.from_mapping(bad)
    with pytest.raises(ContractError):
        joint.FeedbackEvent.from_mapping({"scope": "s", "generation": 1, "t": 0, "bit": 1, "other_arm_reward": 0})


def test_zero_self_sample_and_future_fold_leakage_planted_flip():
    rng = np.random.default_rng(np.random.SeedSequence([117430417, 1103, 99, 1, 1]))
    n = 160
    ticks = np.arange(n, dtype=np.int64)
    feats = rng.choice([-1.0, 1.0], size=(n, 6))
    arms = rng.integers(0, 2, size=n, dtype=np.int8)
    rew = rng.integers(0, 2, size=n, dtype=np.int8)
    pis = np.full(n, 0.5, dtype=np.float64)

    seen_train_max: list[int] = []

    def fit_fn(xf, af, yf, pf):
        seen_train_max.append(int(xf.shape[0]))
        gam = ((2.0 * yf - 1.0) * (2.0 * af - 1.0)) / (2.0 * pf)
        return (xf.T @ gam) / xf.shape[0]

    def score_fn(model, xe):
        return xe @ model

    base = joint.prequential_cross_predict(
        "leak-test", 0, ticks, feats, arms, rew, pis, block_size=20, fit_fn=fit_fn, score_fn=score_fn
    )
    assert base["self_sample_overlap"] == 0
    assert base["future_fold_overlap"] == 0
    assert seen_train_max == [20, 40, 60, 80, 100, 120, 140]

    # Flip all future rewards and features at t >= cutoff.
    cutoff = 80
    rew_flip = rew.copy()
    rew_flip[cutoff:] ^= 1
    feats_flip = feats.copy()
    feats_flip[cutoff + 20 :] *= -1.0
    flipped = joint.prequential_cross_predict(
        "leak-test", 0, ticks, feats_flip, arms, rew_flip, pis, block_size=20, fit_fn=fit_fn, score_fn=score_fn
    )
    for b_base, b_flip in zip(base["blocks"], flipped["blocks"]):
        if b_base["eval_end_exclusive"] <= cutoff + 20 and b_base["train_end_exclusive"] <= cutoff:
            assert b_base["commitment_digest"] == b_flip["commitment_digest"]

    # Adaptive propensity forbids non-prefix two-fold split (U1-C1).
    with pytest.raises(ContractError):
        joint.chronological_two_fold_split(100, adaptive_propensity=True, mode="two_fold_fixed_pi")
    f_a, f_b = joint.chronological_two_fold_split(100, adaptive_propensity=True, mode="prefix_only")
    assert int(f_a.max()) < int(f_b.min())


def test_ledger_all_eight_rejection_states_and_worst_only_interim():
    ledger = joint.DelayedFeedbackLedger("s", generation=2, require_fixed_pi=True)
    for t in range(4):
        ev, rid = _make_probe(scope="s", generation=2, t=t, due=10 + t, expiry=20 + t)
        ledger.issue(ev, rid)

    assert ledger.receive({"scope": "x", "generation": 2, "t": 0, "bit": 1}, arrival_tick=10) == "foreign"
    assert ledger.receive({"scope": "s", "generation": 1, "t": 0, "bit": 1}, arrival_tick=10) == "stale"
    assert ledger.receive({"scope": "s", "generation": 2, "t": 99, "bit": 1}, arrival_tick=10) == "unknown"
    assert ledger.receive({"scope": "s", "generation": 2, "t": 0, "bit": 1}, arrival_tick=5) == "early"
    assert ledger.receive({"scope": "s", "generation": 2, "t": 0, "bit": 1}, arrival_tick=25) == "late"
    assert ledger.receive({"scope": "s", "generation": 2, "t": 0, "bit": 1}, arrival_tick=12) == "applied"
    assert ledger.receive({"scope": "s", "generation": 2, "t": 0, "bit": 0}, arrival_tick=13) == "duplicate"
    assert ledger.cancel(1) == "withdrawn"
    assert ledger.receive({"scope": "s", "generation": 2, "t": 1, "bit": 1}, arrival_tick=12) == "cancelled"
    censored = ledger.sweep(30)
    assert [c.t for c in censored] == [2, 3]
    assert ledger.receive({"scope": "s", "generation": 2, "t": 2, "bit": 1}, arrival_tick=30) == "closed"

    stats = ledger.censoring_stats()
    assert stats["complete_prefix_len"] == 1
    for state in joint.REJECTED_EVENT_STATES:
        assert stats["rejected"][state] == 1

    # Interim forbids 'avail' mode fail-closed (U1-C29).
    with pytest.raises(ContractError):
        ledger.interim_worst_case_stats(mode="avail")
    worst = ledger.interim_worst_case_stats(mode="worst")
    assert worst["n_imputed_minus_one"] == 3 and worst["rejected"] is False

    # OPE censoring interval exact formula (U3-C39).
    iv = joint.ope_censoring_interval(-0.2, 0.4, 200, min_propensity=0.5, delta=0.05)
    expected_r = 2.0 * math.sqrt(math.log(40.0) / 400.0)
    assert math.isclose(iv["radius"], expected_r, rel_tol=1e-12)
    assert math.isclose(iv["lo"], -0.2 - expected_r, rel_tol=1e-12)
    assert math.isclose(iv["hi"], 0.4 + expected_r, rel_tol=1e-12)

    # Support lower-tail check (U3-C38): small n*pi_min falls back to deterministic audit.
    small = joint.support_lower_tail_check([1, 0, 1, 0], min_propensity=0.01, alpha=0.05)
    assert small["mode"] == "deterministic_propensity_audit_only" and small["k_c"] is None
    large = joint.support_lower_tail_check([1] * 100 + [0] * 100, min_propensity=0.5, alpha=0.05)
    assert large["mode"] == "binomial_lower_tail" and large["flagged"] is False


def test_outcome_dependent_completion_order_flagged():
    rng = np.random.default_rng(np.random.SeedSequence([117430417, 1103, 98, 1, 1]))
    n = 400
    issue = np.arange(n, dtype=np.int64)
    arms = rng.integers(0, 2, size=n, dtype=np.int8)
    rew = (rng.random(n) < 0.5).astype(np.int8)
    lag_bias = np.where(rew == 1, 1, rng.geometric(1.0 / 25.0, size=n))
    res_bias = joint.flag_completion_order_dependence(issue, issue + lag_bias, rew, chosen_arm=arms)
    assert res_bias["flagged"] is True
    assert res_bias["delay_diff_y1_minus_y0"] < -5.0

    lag_ind = rng.geometric(1.0 / 8.0, size=n)
    res_ind = joint.flag_completion_order_dependence(issue, issue + lag_ind, rew, chosen_arm=arms)
    assert res_ind["flagged"] is False


def test_no_feedback_twin_and_partial_confounding_mde():
    evs, rids, fbs = [], [], []
    for t in range(8):
        ev, rid = _make_probe(scope="twin", generation=0, t=t, due=t + 1, expiry=t + 5)
        evs.append(ev)
        rids.append(rid)
        fbs.append((joint.FeedbackEvent(scope="twin", generation=0, t=t, bit=t % 2), t + 2))
    cmp = joint.compare_with_no_feedback_twin(evs, rids, fbs, sweep_tick=20)
    assert cmp["identical_pre_readout_commits"] is True
    assert cmp["real"]["applied"] == 8
    assert cmp["no_feedback_twin"]["applied"] == 0
    assert cmp["no_feedback_twin"]["censored"] == 8
    assert cmp["no_feedback_twin"]["complete_prefix_len"] == 0
    assert cmp["no_feedback_twin"]["worst_case_rejected"] is False
    assert cmp["no_feedback_twin"]["status"] == "NO_FEEDBACK_UNIDENTIFIED"

    # Partial confounding MDE > MEI -> UNIDENTIFIED (RQ-05)
    assert joint.check_partial_confounding_mde(0.0, 0.2442, H=4096)["status"] == "UNIDENTIFIED"
    assert joint.check_partial_confounding_mde(0.36, 0.2442, H=4096)["status"] == "UNIDENTIFIED"
    assert joint.check_partial_confounding_mde(1.0, 0.2442, H=4096)["status"] == "IDENTIFIABLE"


def test_u1_c22_r1_vs_r2_strict_lower_bound_and_s1res_unit():
    ref_tau_half = [0.018050, 0.007113, 0.016224, 0.010090, 0.015596, 0.011207]
    for k, expected in zip(range(1, 7), ref_tau_half):
        row = j03.exact_r1_r2_same_sign_null((0.4, 0.02), k)
        assert abs(row["r1_tau_half"] - expected) <= 1e-6
        assert row["r1_positive_bias"] is True
        assert row["r2_strict_lb"] <= 0.0
        assert row["r2_conservative"] is True

    # Verify cross_fitted_bayes_value_r1_r2 enforces prefix-only tick ordering & returns R1+R2
    res = joint.cross_fitted_bayes_value_r1_r2(
        [0, 1, 2, 3],
        [1, 0, 1, 0],
        [1, 0, 1, 0],
        [0.5] * 4,
        [0, 1, 2, 3],
        [1, 0, 1, 0],
        [1, 0, 1, 0],
        [0.5] * 4,
        coarse_key_fn=lambda x: x & 1,
        fine_key_fn=lambda x: x & 3,
        fold_a_ticks=[0, 1, 2, 3],
        fold_b_ticks=[4, 5, 6, 7],
    )
    assert res["R2_defined"] is True and res["V_hat_R2_lb"] < res["V_hat_R1"]
    with pytest.raises(ContractError):
        joint.cross_fitted_bayes_value_r1_r2(
            [0, 1], [1, 0], [1, 0], [0.5, 0.5],
            [0, 1], [1, 0], [1, 0], [0.5, 0.5],
            coarse_key_fn=lambda x: 0,
            fine_key_fn=lambda x: x,
            fold_a_ticks=[0, 5],
            fold_b_ticks=[4, 6],
        )

    # S1phi flags G11b deficient support as UNIDENTIFIED while S1res stays testable.
    rng = np.random.default_rng(np.random.SeedSequence([117430417, 1103, 97, 1, 1]))
    w = gen.build_sixbit_world("G11b")
    law = np.array([float(v) for v in w.context_law])
    p1 = np.array([float(v) for v in w.p1])
    p0 = np.array([float(v) for v in w.p0])
    xf = rng.choice(64, size=256, p=law)
    xh = rng.choice(64, size=256, p=law)
    af = rng.integers(0, 2, size=256)
    ah = rng.integers(0, 2, size=256)
    yf = (rng.random(256) < np.where(af == 1, p1[xf], p0[xf])).astype(np.int8)
    yh = (rng.random(256) < np.where(ah == 1, p1[xh], p0[xh])).astype(np.int8)
    phi_res = joint.s1phi_test(xf, af, yf, xh, ah, yh)
    assert phi_res["unident"] is True and phi_res["status"] == "UNIDENTIFIED"
    res_s1 = joint.s1res_test(xf, af, yf, xh, ah, yh, rng=rng)
    assert res_s1["test"] == "S1res"


def test_j03_evidence_artifacts_and_null_error_control():
    al_path = ROOT / "production" / "evidence" / "J03" / "action_log.json"
    nc_path = ROOT / "production" / "evidence" / "J03" / "null_coverage.json"
    assert al_path.is_file() and nc_path.is_file()
    assert al_path.stat().st_size + nc_path.stat().st_size < 5 * 1024 * 1024

    al = json.loads(al_path.read_text())
    nc = json.loads(nc_path.read_text())
    assert al["default_policy"] == "direct/mlp"
    assert al["prequential_cross_predict"]["self_sample_overlap"] == 0
    assert al["prequential_cross_predict"]["future_fold_overlap"] == 0
    assert al["prequential_cross_predict"]["pre_cutoff_commitments_identical"] is True
    assert al["no_feedback_twin_comparison"]["identical_pre_readout_commits"] is True
    assert al["no_feedback_twin_comparison"]["no_feedback_twin"]["complete_prefix_len"] == 0
    assert al["completion_order_audit"]["outcome_dependent_biased"]["flagged"] is True
    assert al["seed_registry_check"]["ok"] is True
    assert nc["seed_registry_check"]["ok"] is True
    for state in joint.REJECTED_EVENT_STATES:
        assert al["censoring_stats"]["rejected"][state] >= 1

    checks = nc["pre_registered_checks"]
    assert checks["S1two_exact_uniform_pass"] is True
    assert checks["S1two_hoeff_uniform_pass"] is True
    assert checks["S1res_all_pass"] is True
    assert checks["S1phi_all_pass"] is True
    assert checks["delay_worst_pass"] is True
    assert checks["r1_primary_all_positive_bias_u1c22"] is True
    assert checks["r2_strict_lb_all_nonpositive"] is True
