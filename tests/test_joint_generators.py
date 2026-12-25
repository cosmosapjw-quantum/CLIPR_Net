"""J01 tests: DTO purity, commitments, MEI design, 9 generator families, RC-0..RC-4, and seeds."""

from __future__ import annotations

import copy
import json
import math
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import pytest

from clipr_net import decision, joint, policies
from clipr_net.contract import ContractError

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / "studies" / "joint" / "generators.py").is_file():
    sys.path.insert(0, str(ROOT))
    try:
        from studies.joint import generators as gen
    finally:
        sys.path.pop(0)
else:
    gen = None


def test_defaults_remain_unchanged():
    assert policies.DEFAULT == "direct"
    assert policies.DEFAULT_STYLE == "mlp"


def test_dto_purity_and_strict_validators():
    probe = joint.TwoArmProbeDTO(tick=0, context_bits=(0, 1, 0, 1, 1, 0), chosen_arm=1, propensity=0.5)
    assert joint.PROBE_FIELDS == frozenset(("tick", "context_bits", "chosen_arm", "propensity"))
    assert joint.validate_probe_dto(probe, require_fixed_pi=True) == probe

    rel = joint.TwoArmReleaseDTO(tick=0, reward_bit=1)
    assert joint.RELEASE_FIELDS == frozenset(("tick", "reward_bit"))
    assert joint.validate_release_dto(rel) == rel

    # Reject any forbidden truth, metadata, or unread-outcome keys.
    base_probe = {"tick": 0, "context_bits": (0, 1), "chosen_arm": 0, "propensity": 0.5}
    for extra in ("sign", "mask", "change_point", "regime", "label", "unread_outcome", "p0", "p1", "delta", "truth", "reward_bit"):
        bad = {**base_probe, extra: 1}
        with pytest.raises(ContractError):
            joint.validate_probe_dto(bad)
    with pytest.raises(ContractError):
        joint.validate_probe_dto({"tick": 0, "context_bits": (0, 1), "chosen_arm": 0})

    class SmuggledProbe(joint.TwoArmProbeDTO):
        pass

    smuggled = SmuggledProbe(tick=0, context_bits=(0, 1), chosen_arm=0, propensity=0.5)
    with pytest.raises(ContractError):
        joint.validate_probe_dto(smuggled)

    for bad_rel in (
        {"tick": 0, "reward_bit": 1, "counterfactual": 0},
        {"tick": 0, "reward_bit": 1, "propensity": 0.5},
        {"tick": 0},
        {"tick": True, "reward_bit": 1},
        {"tick": 0, "reward_bit": True},
        {"tick": 0, "reward_bit": 2},
    ):
        with pytest.raises(ContractError):
            joint.validate_release_dto(bad_rel)

    # Reject extreme, missing, or non-fixed propensities and invalid context bits.
    for bad_p in (0.0, 1.0, -0.5, 1.5, 1e-9, 1.0 - 1e-9, float("nan"), float("inf"), None, True, 0):
        with pytest.raises(ContractError):
            joint.validate_propensity(bad_p)
    with pytest.raises(ContractError):
        joint.validate_propensity(0.4, require_fixed_pi=True)
    with pytest.raises(ContractError):
        joint.TwoArmProbeDTO(tick=0, context_bits=(0, 2), chosen_arm=0, propensity=0.5)
    with pytest.raises(ContractError):
        joint.TwoArmProbeDTO(tick=0, context_bits=(True, 0), chosen_arm=0, propensity=0.5)

    # Centered HT pseudo-outcome reduces to {-1, +1} at pi = 0.5.
    assert joint.centered_ht_pseudo_outcome(probe, rel) == 1.0
    p0 = joint.TwoArmProbeDTO(tick=1, context_bits=(0, 1), chosen_arm=0, propensity=0.5)
    r0 = joint.TwoArmReleaseDTO(tick=1, reward_bit=0)
    assert joint.centered_ht_pseudo_outcome(p0, r0) == 1.0
    assert joint.centered_ht_pseudo_outcome(p0, joint.TwoArmReleaseDTO(tick=1, reward_bit=1)) == -1.0


def test_propensity_commitment_and_fifo_release_order():
    comm = joint.compute_propensity_commitment("j01", 2, 7, 0.5, require_fixed_pi=True)
    joint.verify_propensity_commitment(comm, "j01", 2, 7, 0.5, require_fixed_pi=True)
    for args in (("other", 2, 7, 0.5), ("j01", 3, 7, 0.5), ("j01", 2, 8, 0.5), ("j01", 2, 7, 0.25)):
        with pytest.raises(ContractError):
            joint.verify_propensity_commitment(comm, *args)
    tampered = joint.PropensityCommitment("j01", 2, 7, "0" * 64)
    with pytest.raises(ContractError):
        joint.verify_propensity_commitment(tampered, "j01", 2, 7, 0.5)
    with pytest.raises(ContractError):
        joint.compute_propensity_commitment("bad\x1fscope", 0, 0, 0.5)

    guard = joint.TwoArmStreamGuard(scope="j01", generation=1, require_fixed_pi=True)
    p0 = joint.TwoArmProbeDTO(tick=0, context_bits=(0, 0, 1), chosen_arm=0, propensity=0.5)
    p1 = joint.TwoArmProbeDTO(tick=1, context_bits=(1, 0, 1), chosen_arm=1, propensity=0.5)
    c0 = guard.issue(p0)
    c1 = guard.issue(p1)
    # Wrong commitment or non-increasing ticks fail closed.
    with pytest.raises(ContractError):
        guard.issue(joint.TwoArmProbeDTO(tick=1, context_bits=(1, 0, 1), chosen_arm=1, propensity=0.5))
    with pytest.raises(ContractError):
        guard.issue(joint.TwoArmProbeDTO(tick=2, context_bits=(1, 0, 1), chosen_arm=1, propensity=0.5), c0)
    # Out-of-order release fails closed.
    with pytest.raises(ContractError):
        guard.release(joint.TwoArmReleaseDTO(tick=1, reward_bit=0))
    assert guard.release(joint.TwoArmReleaseDTO(tick=0, reward_bit=1))[0] == p0
    # Duplicate release fails closed.
    with pytest.raises(ContractError):
        guard.release(joint.TwoArmReleaseDTO(tick=0, reward_bit=1))
    assert guard.release(joint.TwoArmReleaseDTO(tick=1, reward_bit=0))[0] == p1
    # Unissued release fails closed.
    with pytest.raises(ContractError):
        guard.release(joint.TwoArmReleaseDTO(tick=2, reward_bit=0))
    joint.validate_release_sequence(
        [p0, p1],
        [joint.TwoArmReleaseDTO(tick=0, reward_bit=1)],
        commitments=[c0, c1],
        scope="j01",
        generation=1,
        require_fixed_pi=True,
    )


def test_mei_design_and_resource_limits():
    base = {"d": 6, "M": 57, "delta_fa": 0.05, "delta_miss": 0.05, "H": 4096, "r_bar": 0.5, "lam_tau": 0.0, "C0": 0.0}
    with pytest.raises(ContractError):
        joint.validate_design_protocol({**base, "c": 0.175})
    with pytest.raises(ContractError):
        joint.validate_design_protocol({**base, "mask": 34})
    r_4096 = joint.compute_mei(base)
    assert r_4096["c_exact"] == 0.2442
    assert (r_4096["n_disc_exact"], r_4096["n_ver_exact"]) == (753, 197)
    r_net = joint.compute_mei(base, net_horizon=True)
    assert r_net["c_exact"] == 0.2622
    assert (r_net["n_disc_exact"], r_net["n_ver_exact"], r_net["H_effective"]) == (648, 167, 3281)
    r_65536 = joint.compute_mei({**base, "H": 65536})
    assert r_65536["c_exact"] == 0.0964
    assert (r_65536["n_disc_exact"], r_65536["n_ver_exact"]) == (4792, 1203)

    # Cross-check exact binomial tails against scipy when available.
    scipy_stats = pytest.importorskip("scipy.stats")
    n, c = 753, 0.2442
    k = math.ceil(n * (1.0 + c / 2.0) / 2.0 - 1e-12)
    assert joint._binom_sf(k - 1, n, 0.5) == pytest.approx(float(scipy_stats.binom.sf(k - 1, n, 0.5)), rel=0, abs=1e-12)
    assert joint._binom_cdf(k - 1, n, 0.5 * (1.0 + c)) == pytest.approx(float(scipy_stats.binom.cdf(k - 1, n, 0.5 * (1.0 + c))), rel=0, abs=1e-12)

    # Resource caps fail closed.
    joint.check_resource_limits(64, 3, estimated_bytes=2 * 1024 * 1024, elapsed_seconds=1.0)
    joint.check_resource_limits(128, 2, estimated_bytes=235 * 1024 * 1024, elapsed_seconds=10.0)
    with pytest.raises(ContractError):
        joint.check_resource_limits(128, 3)
    with pytest.raises(ContractError):
        joint.check_resource_limits(129, 2)
    with pytest.raises(ContractError):
        joint.check_resource_limits(16, 2, estimated_bytes=256 * 1024 * 1024 + 1)
    with pytest.raises(ContractError):
        joint.check_resource_limits(16, 2, elapsed_seconds=120.1)


@pytest.mark.skipif(gen is None, reason="needs source checkout")
def test_all_nine_generator_families_and_fwl():
    assert len(gen.FAMILIES) == 9
    # 6-bit worlds across families 1-8.
    static_ids = [
        "G01", "G10a", "G10b",
        "G02a", "G02b", "N2d", "N3", "N3c",
        "G03", "G03h",
        "G04", "G09a",
        "G05", "G09b",
        "G06",
        "G11a", "G11b", "N4a",
    ]
    for gid in static_ids:
        w = gen.build_sixbit_world(gid)
        p0, p1, law = w.float_tables()
        assert np.all((p0 >= 0.0) & (p0 <= 1.0)) and np.all((p1 >= 0.0) & (p1 <= 1.0))
        assert math.isclose(law.sum(), 1.0, abs_tol=1e-12)

    # Pure XOR G04 has zero unary marginals.
    g04 = gen.build_sixbit_world("G04")
    _, p1_04, _ = g04.float_tables()
    for i in range(6):
        assert abs(np.mean((p1_04 - 0.5) * gen.SIGNS6[:, i])) < 1e-12

    # G03 / G03h cancel common nuisance m in Delta = p1 - p0.
    for gid in ("G03", "G03h"):
        w = gen.build_sixbit_world(gid)
        d_vec = np.array([float(q) for q in w.delta_exact()])
        expected = 0.15 * gen.SIGNS6[:, gen.U_] * gen.SIGNS6[:, gen.V_]
        assert np.allclose(d_vec, expected, atol=1e-12)

    # G05 matches f = (u + v + au - av) / 2.
    _, p1_05, _ = gen.build_sixbit_world("G05").float_tables()
    r, u, _, v, _, a = (gen.SIGNS6[:, i] for i in range(6))
    assert np.allclose(p1_05, 0.5 + 0.35 * 0.5 * (u + v + a * u - a * v), atol=1e-12)

    # G06 exchanges selector/data roles across r = +/-1.
    _, p1_06, _ = gen.build_sixbit_world("G06").float_tables()
    exp_06 = np.where(r > 0, 0.5 * (u + v + a * u - a * v), 0.5 * (a + v + u * a - u * v))
    assert np.allclose(p1_06, 0.5 + 0.35 * exp_06, atol=1e-12)

    # G07/G08 emit validated DTO streams without exposing regime labels or change points.
    rng = np.random.default_rng(np.random.SeedSequence([117430211, 1101, 7, 1, 1]))
    for gid in ("G07", "G08"):
        ns = gen.NonstationaryTwoArmGenerator(gid, horizon=64, taus=(20, 45))
        probes, commits, rels = ns.emit_stream(rng, delay=4, scope=gid, generation=0)
        assert len(probes) == 64 and len(commits) == 64 and len(rels) == 60
        joint.validate_release_sequence(probes, rels, commitments=commits, scope=gid, generation=0, require_fixed_pi=True)

    # G11b complete confounding -> unidentified under FWL; partial confounding MDE > MEI -> unidentified.
    g11b = gen.build_sixbit_world("G11b")
    p0, p1, law = g11b.float_tables()
    cells = rng.choice(64, size=256, p=law)
    arms = rng.integers(0, 2, size=256)
    y = rng.random(256) < np.where(arms == 1, p1[cells], p0[cells])
    gamma = (2.0 * y - 1.0) * (2.0 * arms - 1.0)
    res_cc = gen.fwl_screen_pair(gen.SIGNS6[cells], gamma, (gen.U_, gen.A_), M=15, mei=0.2442)
    assert res_cc["status"] == "unidentified" and res_cc["reason"] == "complete_confounding"

    g11a = gen.build_sixbit_world("G11a")
    p0a, p1a, lawa = g11a.float_tables()
    cells_a = rng.choice(64, size=64, p=lawa)
    arms_a = rng.integers(0, 2, size=64)
    ya = rng.random(64) < np.where(arms_a == 1, p1a[cells_a], p0a[cells_a])
    gamma_a = (2.0 * ya - 1.0) * (2.0 * arms_a - 1.0)
    res_pc = gen.fwl_screen_pair(gen.SIGNS6[cells_a], gamma_a, (gen.U_, gen.A_), M=57, mei=0.2442)
    assert res_pc["status"] == "unidentified" and res_pc["reason"] == "mde_exceeds_mei"

    # Family 9: Large-d correlated sparse interactions + d=16 separation tables.
    for d in (16, 32, 64, 128):
        for law_name in ("iid", "markov_sym", "markov_bias", "latent"):
            ld = gen.LargeDGenerator(law_name, d, "sep4", [117430211, 1101, 9, d, 1])
            ideal, mean_d = ld.exact_ideal_and_mean()
            assert 0.0 <= ideal <= 0.5 and -0.5 <= mean_d <= 0.5
    ld128 = gen.LargeDGenerator("markov_bias", 128, "mux2", [117430211, 1101, 9, 128, 2])
    probes, commits, rels = ld128.emit_stream(16, rng, delay=4, scope="ld128", generation=0)
    assert len(probes[0].context_bits) == 128 and len(rels) == 12
    joint.validate_release_sequence(probes, rels, commitments=commits, scope="ld128", generation=0, require_fixed_pi=True)

    assert float(np.mean(np.maximum(gen.separation_delta_table("SEP4"), 0.0))) == pytest.approx(0.075, abs=1e-12)
    assert float(np.mean(np.maximum(gen.separation_delta_table("SEP6"), 0.0))) == pytest.approx(0.0625, abs=1e-12)


@pytest.mark.skipif(gen is None, reason="needs source checkout")
def test_matched_control_pairs_and_random_tie_break():
    table = gen.matched_pair_table()
    assert table["P1"]["rho2_equal"] and table["P1"]["loss_equal"] and table["P1"]["err_equal"]
    assert (table["P1"]["A"]["rho2"], table["P1"]["A"]["loss"], table["P1"]["A"]["err"]) == ("9/400", "1/80", "1/4")
    assert table["P2"]["rho2_equal"] and table["P2"]["loss_equal"] and table["P2"]["err_equal"]
    assert (table["P2"]["C"]["rho2"], table["P2"]["C"]["loss"], table["P2"]["C"]["err"]) == ("9/400", "1/80", "1/4")
    assert table["P3"]["rho2_equal"] and table["P3"]["loss_equal"] and table["P3"]["err_equal"]
    assert (table["P3"]["E"]["rho2"], table["P3"]["E"]["loss"], table["P3"]["E"]["err"]) == ("147/1600", "7/80", "1/4")
    assert table["P4"]["rho2_equal"] and table["P4"]["loss_equal"] and table["P4"]["err_equal"]
    assert table["P4"]["pipeline_automorphism_pair"] is True
    assert table["P4"]["E"]["tied_masks"] == [2, 8, 34, 40]
    assert table["P5"]["rho2_equal"] and not table["P5"]["loss_equal"]
    assert (table["P5"]["H"]["rho2"], table["P5"]["H"]["loss"], table["P5"]["K"]["loss"]) == ("1/100", "0", "1/40")

    # Cross-check exact rational evaluator against clipr_net.decision.recover/action.
    e_tbl = gen._matched_member_table("E")
    exact_e = gen.evaluate_code_aligned_exact(e_tbl, 2)
    e_f = np.array([float(q) for q in e_tbl], dtype=np.float64)
    rec = decision.recover(np.tile(e_f, (decision.ARMS, 1)), np.full(decision.ARMS, 2))[0]
    g = decision.action(np.tile(rec, (decision.ARMS, 1))) != 0
    val = float(np.mean(np.where(g, e_f, decision.BASE)))
    ideal = float(np.mean(np.maximum(e_f, decision.BASE)))
    assert float(exact_e["rho2"]) == pytest.approx(float(np.mean((e_f - rec) ** 2)), abs=1e-12)
    assert float(exact_e["loss"]) == pytest.approx(ideal - val, abs=1e-12)

    # Learner-seeded random tie-breaking visits every tied mask.
    scores = np.zeros(63, dtype=np.float64)
    for m in (2, 8, 34, 40):
        scores[m - 1] = 0.175
    rng_tie = np.random.default_rng(np.random.SeedSequence([117430211, 1101, 5, 1, 1]))
    picks = [gen.select_mask_random_tie(scores, rng_tie) for _ in range(400)]
    assert set(picks) == {2, 8, 34, 40}


@pytest.mark.skipif(gen is None, reason="needs source checkout")
def test_leak_detectors_rc0_to_rc4():
    proto = {"d": 6, "M": 57, "delta_fa": 0.05, "delta_miss": 0.05, "H": 4096, "r_bar": 0.5, "lam_tau": 0.0, "C0": 0.0}
    rc0 = gen.check_rc0_invariance(proto)
    assert rc0["identical"] is True and len(rc0["sha256"]) == 64

    clean = gen.run_leak_audit("none", 0.0, [117430237, 1101, 3, 3, 1], replicates=64, steps=1024, rc4_cp_count=24)
    assert clean["fixed_steps_no_wall_clock"] is True and clean["audit_only_twins"] is True
    assert clean["rc1_decoy"] == 0.0
    assert clean["rc2_unread"] == 0.0
    assert clean["rc3_delay_twin"] == 0.0
    assert clean["rc4_multicp_twin"] == 0.0

    leak_mask = gen.run_leak_audit("mask", 0.03, [117430237, 1101, 3, 3, 2], replicates=200, steps=2048, rc4_cp_count=24)
    assert leak_mask["rc1_decoy"] >= 0.90

    leak_unread = gen.run_leak_audit("unread", 0.01, [117430237, 1101, 3, 3, 3], replicates=200, steps=2048, rc4_cp_count=24)
    assert leak_unread["rc2_unread"] >= 0.90

    leak_label = gen.run_leak_audit("label", 0.1, [117430237, 1101, 3, 3, 4], replicates=200, steps=2048, rc3_delay=64, rc4_cp_count=24)
    assert leak_label["rc3_delay_twin"] >= 0.90

    leak_cp24 = gen.run_leak_audit("cp", 0.1, [117430237, 1101, 3, 3, 5], replicates=400, steps=2048, rc4_cp_count=24)
    assert leak_cp24["rc4_multicp_twin"] >= 0.90

    leak_cp7 = gen.run_leak_audit("cp", 0.3, [117430237, 1101, 3, 3, 6], replicates=400, steps=2048, rc4_cp_count=7)
    assert leak_cp7["rc4_multicp_twin"] >= 0.90


@pytest.mark.skipif(gen is None, reason="needs source checkout")
def test_protocol_json_and_disjoint_seed_registry():
    proto_path = ROOT / "production" / "evidence" / "J01" / "protocol.json"
    assert proto_path.is_file()
    raw = proto_path.read_text(encoding="utf-8")
    forbidden_terms = (
        "".join(("/ho", "me")),
        "".join(("cosmo", "sapjw")),
        "".join(("cosmo", "_debian")),
        "".join(("stats", "claw")),
        "".join(("DA", "G-")),
        "".join(("wf", "_")),
    )
    for forbidden in forbidden_terms:
        assert forbidden not in raw, "protocol.json contains disallowed host-local text"
    proto = json.loads(raw)
    reg = proto["seed_registry"]
    prior_roots = (
        set(range(9001, 9129))
        | {8611, 1700, 8150}
        | set(range(8201, 8509))
        | set(range(8601, 8633))
        | {8701, 8702}
        | set(range(901, 905))
        | set(range(1250, 1258))
        | set(range(1700, 1712))
        | set(range(86250, 86258))
        | set(range(731250, 731258))
        | {20261222, 2026122201, 2026122203, 2026122204, 2026122205, 4806117, 88334477, 88334499, 99441122, 778899}
    )
    check = gen.verify_seed_registration(reg, excluded_roots=prior_roots, repo_root=ROOT)
    assert check["ok"], check["failures"]

    # Negative controls: C1 (<5 words), C4 (excluded v1.0.0 seed), C5 (duplicate pool), C6 (confirm/dev root overlap).
    bad_c1 = copy.deepcopy(reg)
    bad_c1["entries"][0]["entropy"] = [117430211, 1, 2]
    assert not gen.verify_seed_registration(bad_c1)["ok"]

    bad_c4 = copy.deepcopy(reg)
    bad_c4["entries"][0]["entropy"][0] = 9001
    assert any("C4" in f for f in gen.verify_seed_registration(bad_c4, excluded_roots=prior_roots)["failures"])

    bad_c4b = copy.deepcopy(reg)
    bad_c4b["entries"][0]["entropy"][0] = 8611
    assert any("C4" in f for f in gen.verify_seed_registration(bad_c4b, excluded_roots=prior_roots)["failures"])

    bad_c5 = copy.deepcopy(reg)
    bad_c5["entries"][1]["entropy"] = list(bad_c5["entries"][0]["entropy"])
    res_c5 = gen.verify_seed_registration(bad_c5)
    assert not res_c5["ok"] and any("C5" in f for f in res_c5["failures"])

    bad_c6 = copy.deepcopy(reg)
    confirm_entry = next(e for e in bad_c6["entries"] if e["split"] == "confirm")
    confirm_entry["entropy"][0] = 117430211
    assert any("C6" in f for f in gen.verify_seed_registration(bad_c6)["failures"])
