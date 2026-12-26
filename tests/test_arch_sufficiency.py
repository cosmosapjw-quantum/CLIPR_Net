"""A01. Exhaustive exact-enumeration tests for relational statistic sufficiency."""

from __future__ import annotations

import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from clipr_net import policies
from clipr_net.contract import ContractError
from studies.arch import witness
from studies.joint.generators import _matched_member_table

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "production" / "evidence" / "A01" / "witness.json"


@pytest.fixture(scope="module")
def report() -> dict:
    return witness.build_witness_report()


def test_import_hygiene_and_defaults_unchanged():
    assert policies.DEFAULT == "direct"
    assert policies.DEFAULT_STYLE == "mlp"
    cmd = [
        sys.executable,
        "-c",
        (
            "import sys, clipr_net, studies.arch.witness; "
            "print('torch' in sys.modules)"
        ),
    ]
    done = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "False", done.stderr


def test_w1_insufficient_role_exchange_6bit_and_4bit(report):
    w6 = report["insufficient_family"]["W1_mux_role_exchange_6bit"]
    se6 = w6["stat_equality"]
    assert se6["marginals_equal"] is True
    assert se6["pairwise_P_XX_equal"] is True
    assert se6["pairwise_P_XY_equal"] is True
    assert se6["labeled_deg2_P_XXY_equal"] is True
    assert se6["labeled_deg2_diffs"] == []
    assert se6["all_individual_masks_rho2_equal"] is True
    assert se6["diff_rho2_mask_count"] == 0
    assert se6["rho2_cardinality_spectrum_equal"] is True

    reg35 = w6["regret_base_3_5"]
    assert Fraction(reg35["bayes_regret_exact"]) == Fraction(1, 16)
    assert reg35["minimax_tight_at_uniform_prior"] is True
    assert Fraction(reg35["bayes_error_exact"]) == Fraction(1, 4)
    assert Fraction(reg35["disagree_fraction"]) == Fraction(1, 2)
    assert Fraction(w6["regret_base_1_2"]["bayes_regret_exact"]) == Fraction(7, 80)

    for key in ("decision_api_check_plus", "decision_api_check_minus"):
        chk = w6[key]
        assert chk["masks_checked"] == 64
        assert chk["max_recover_abs_error"] <= 1e-14
        assert chk["max_rho2_abs_error"] <= 1e-14
        assert chk["action_mismatches_across_all_masks"] == 0
        assert Fraction(chk["one_char_min_regret"]) == Fraction(1, 8)
        assert Fraction(chk["one_char_min_regret"]) >= Fraction(reg35["bayes_regret_exact"])
        assert Fraction(chk["one_char_rho2"]) == Fraction(49, 400)

    # Confirm role exchange u <-> v maps Q+ to Q- exactly and Q+ != Q-.
    q6_p, q6_m = witness.make_mux_pair(witness.D6)
    assert q6_p != q6_m
    assert witness.role_exchange_bits(q6_p, witness.D6, witness.U6, witness.V6) == q6_m

    # Verify randomized policies on disagreeing contexts cannot beat 1/16.
    a_p = witness.bayes_optimal_actions(q6_p)
    a_m = witness.bayes_optimal_actions(q6_m)
    for q_val in (Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(1)):
        pol = [q_val if a_p[x] != a_m[x] else a_p[x] for x in range(witness.N6)]
        avg = (
            witness.policy_regret_exact(q6_p, pol)
            + witness.policy_regret_exact(q6_m, pol)
        ) / 2
        if q_val == 0:
            assert avg == Fraction(1, 16)
        else:
            assert avg > Fraction(1, 16)

    # Exhaustive 4-bit Boolean fiber and full 2^16 deterministic policy sweep.
    w4 = report["insufficient_family"]["W1_mux_role_exchange_4bit"]
    assert w4["exhaustive_boolean_fiber_deg_le2"]["fiber_size"] == 2
    fib = w4["exhaustive_boolean_fiber_deg_le2_and_all_rho2"]
    assert fib["universe_size"] == 65536
    assert fib["fiber_size"] == 2
    assert Fraction(fib["bayes_regret_exact"]) == Fraction(1, 16)
    assert fib["minimax_tight_at_uniform_prior"] is True

    pe35 = w4["exhaustive_policy_enum_base_3_5"]
    assert pe35["policies_enumerated"] == 65536
    assert pe35["min_avg_regret"] == pytest.approx(1 / 16, abs=1e-15)
    assert pe35["min_max_regret"] == pytest.approx(1 / 16, abs=1e-15)
    assert pe35["n_avg_minimizers"] == 1
    assert pe35["n_max_minimizers"] == 1

    pe12 = w4["exhaustive_policy_enum_base_1_2"]
    assert pe12["min_avg_regret"] == pytest.approx(7 / 80, abs=1e-15)
    assert pe12["n_avg_minimizers"] == 256


def test_w2_parity_and_w3_repo_p4_scope_disclosures(report):
    w2 = report["insufficient_family"]["W2_parity_role_exchange_6bit"]
    se2 = w2["stat_equality"]
    assert se2["marginals_equal"] is True
    assert se2["pairwise_P_XX_equal"] is True
    assert se2["pairwise_P_XY_equal"] is True
    assert se2["labeled_deg2_P_XXY_equal"] is True
    assert se2["deg2_nonzero_plus"] == {}
    assert se2["deg2_nonzero_minus"] == {}
    # Honest disclosure: asymmetric masks isolating u vs v differ in rho2.
    assert se2["all_individual_masks_rho2_equal"] is False
    assert se2["diff_rho2_mask_count"] == 8
    assert se2["rho2_cardinality_spectrum_equal"] is True
    assert Fraction(w2["regret_base_3_5"]["bayes_regret_exact"]) == Fraction(1, 16)
    assert w2["d4_exhaustive_fiber_deg_le2"]["fiber_size"] == 10
    assert w2["d4_exhaustive_fiber_deg_le2_and_rho_spectrum"]["fiber_size"] == 8
    assert Fraction(w2["d4_exhaustive_fiber_deg_le2_and_rho_spectrum"]["bayes_regret_exact"]) == Fraction(1, 8)

    w3 = report["insufficient_family"]["W3_repo_p4_mux_6bit"]
    se3 = w3["stat_equality"]
    assert se3["marginals_equal"] is True
    assert se3["pairwise_P_XX_equal"] is True
    assert se3["pairwise_P_XY_equal"] is True
    # Honest disclosure: repo P4=(E,G) differs on labeled deg-2 pairs {u,a} and {v,a}.
    assert se3["labeled_deg2_P_XXY_equal"] is False
    assert se3["labeled_deg2_diffs"] == ["u,a", "v,a"]
    assert se3["unlabeled_deg2_spectrum_equal"] is True
    assert se3["all_individual_masks_rho2_equal"] is True
    assert Fraction(w3["regret_base_3_5"]["bayes_regret_exact"]) == Fraction(1, 16)
    e_tbl = _matched_member_table("E")
    g_tbl = _matched_member_table("G")
    assert witness.role_exchange_bits(e_tbl, witness.D6, witness.U6, witness.V6) == g_tbl


def test_sufficient_control_family_zero_regret(report):
    sf = report["sufficient_family"]

    c1 = sf["C1_role_bound_triple_4bit"]
    assert c1["stat_separates_pair"] is True
    assert c1["fiber_Q_plus"]["fiber_size"] == 1
    assert c1["fiber_Q_minus"]["fiber_size"] == 1
    assert Fraction(c1["fiber_Q_plus"]["bayes_regret_exact"]) == Fraction(0)
    assert Fraction(c1["fiber_Q_minus"]["bayes_regret_exact"]) == Fraction(0)

    c2 = sf["C2_linear_relational_span_4bit"]
    assert c2["family_size"] == 41
    assert c2["contains_Q_plus"] is True
    assert c2["contains_Q_minus"] is True
    assert c2["max_fiber_size"] == 1
    assert Fraction(c2["max_bayes_regret_exact"]) == Fraction(0)

    c3 = sf["C3_role_bound_recover_6bit"]
    assert c3["relational_mask"] == "ruva"
    assert c3["stat_separates_pair"] is True
    assert Fraction(c3["rho2_plus"]) == Fraction(0)
    assert Fraction(c3["rho2_minus"]) == Fraction(0)
    assert Fraction(c3["bayes_regret_plus"]) == Fraction(0)
    assert Fraction(c3["bayes_regret_minus"]) == Fraction(0)
    assert c3["numpy_recover_max_abs_diff"] == 0.0
    assert c3["numpy_action_exact_match"] is True

    c4 = sf["C4_decision_sufficient_noninjective_6bit"]
    assert c4["distributions_distinct"] is True
    assert c4["relational_recover_equal"] is True
    assert c4["marginals_equal"] is True
    assert c4["pairwise_equal"] is True
    assert c4["labeled_deg2_equal"] is True
    assert Fraction(c4["rho2_hi"]) == Fraction(1, 400)
    assert Fraction(c4["rho2_lo"]) == Fraction(1, 400)
    assert c4["actions_identical"] is True
    assert Fraction(c4["bayes_regret_exact"]) == Fraction(0)
    assert Fraction(c4["bayes_error_exact"]) == Fraction(0)

    c5 = sf["C5_pairwise_sufficient_control_6bit"]
    assert c5["family_size"] == 42
    assert c5["max_fiber_size"] == 1
    assert Fraction(c5["max_bayes_regret_exact"]) == Fraction(0)


def test_boundary_collapse_and_validation_guards(report):
    bc = report["boundary_check"]["amplitude_below_margin_6bit"]
    assert bc["disagree_count"] == 0
    assert Fraction(bc["bayes_regret_exact"]) == Fraction(0)

    with pytest.raises(ContractError):
        witness.make_mux_pair(5)
    with pytest.raises(ContractError):
        witness.make_mux_pair(witness.D6, c=Fraction(3, 5))
    with pytest.raises(ContractError):
        witness.policy_regret_exact(witness.make_mux_pair(witness.D4)[0], [0, 1])


def test_evidence_json_deterministic_compact_and_scoped(report):
    assert EVIDENCE.is_file()
    raw = EVIDENCE.read_bytes()
    assert len(raw) < 200 * 1024
    assert raw == witness.render_report_json(report)
    assert report["universal_gnn_mlp_lower_bound_claimed"] is False
    assert "No universal lower bound" in report["scope"]
    assert all(report["summary_checks"].values())
