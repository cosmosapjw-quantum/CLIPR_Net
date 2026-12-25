"""Unit and evidence integrity tests for J06 pilot, power analysis, and J07 lock."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest

from clipr_net import policies
from studies.joint import pilot as j06

REPO_ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_DIR = REPO_ROOT / "production" / "evidence" / "J06"
PRIOR_PATHS = tuple(
    REPO_ROOT / rel
    for rel in (
        "production/evidence/J01/protocol.json",
        "production/evidence/J02/scaling.json",
        "production/evidence/J03/null_coverage.json",
        "production/evidence/J04/transitions.json",
        "production/evidence/J05/trace.json",
    )
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_seed_registries_disjoint_and_j07_guard():
    p_reg = j06.build_j06_pilot_registry()
    c_pool = j06.build_j07_unopened_confirm_pool(confirm_spec_sha="0" * 64)

    audit = j06.verify_j06_j07_disjoint(p_reg, c_pool, prior_json_paths=PRIOR_PATHS)
    assert audit["ok"] is True
    assert audit["pilot_vs_confirm_root_overlap"] == 0
    assert audit["pilot_vs_confirm_entropy_overlap"] == 0
    assert audit["pilot_vs_confirm_seed_overlap"] == 0
    assert audit["prior_root_overlap"] == 0
    assert audit["prior_entropy_overlap"] == 0
    assert audit["excluded_seed_collision"] == 0
    assert audit["all_j07_unopened"] is True
    assert c_pool["status"] == "unopened"
    assert c_pool["opened_in_j06"] is False
    assert c_pool["executed_in_j06"] == 0

    for entry in p_reg["entries"]:
        j06.assert_not_j07_seed(int(entry["stream_seed"]))

    for bad_seed in (
        j06.J07_MAIN_SEED_START,
        j06.J07_MAIN_SEED_START + j06.J07_CONFIRM_MAIN_COUNT - 1,
        j06.J07_CUDA_SEED_START,
        j06.J07_CONFIRM_ROOTS["confirm"],
        j06.J07_CONFIRM_ROOTS["confirm_cuda"],
    ):
        with pytest.raises(ValueError, match="forbidden J07"):
            j06.assert_not_j07_seed(bad_seed)

    # Collision injection must fail closed.
    bad_pilot = json.loads(json.dumps(p_reg))
    bad_pilot["entries"][0]["stream_seed"] = j06.J07_MAIN_SEED_START
    with pytest.raises(ValueError, match="collision"):
        j06.verify_j06_j07_disjoint(bad_pilot, c_pool, prior_json_paths=PRIOR_PATHS)

    bad_pool = json.loads(json.dumps(c_pool))
    bad_pool["entries"][0]["opened_in_j06"] = True
    with pytest.raises(ValueError, match="opened entry"):
        j06.verify_j06_j07_disjoint(p_reg, bad_pool, prior_json_paths=PRIOR_PATHS)


def test_deterministic_power_and_icc():
    assert j06.paired_nct_power(1, 0.5, 1.0, 0.05) == 0.0
    assert math.isclose(j06.paired_nct_power(20, 0.0, 1.0, 0.05), 0.05, abs_tol=1e-12)

    p1 = j06.paired_nct_power(20, 0.5, 1.0, 0.05 / 3.0)
    p2 = j06.paired_nct_power(40, 0.5, 1.0, 0.05 / 3.0)
    p3 = j06.paired_nct_power(40, 1.0, 1.0, 0.05 / 3.0)
    assert 0.0 < p1 < p2 < p3 < 1.0

    # Minimal integer n satisfies power(n) >= target > power(n-1).
    n_holm, pw_holm = j06.required_n_paired(0.6, 1.5, 0.05 / 3.0, target_power=0.80)
    n_raw, pw_raw = j06.required_n_paired(0.6, 1.5, 0.05, target_power=0.80)
    assert n_holm is not None and n_raw is not None
    assert n_holm > n_raw
    assert pw_holm >= 0.80
    assert j06.paired_nct_power(n_holm - 1, 0.6, 1.5, 0.05 / 3.0) < 0.80
    assert pw_raw >= 0.80

    # Determinism across repeated calls.
    assert j06.required_n_paired(0.6, 1.5, 0.05 / 3.0) == (n_holm, pw_holm)

    # ICC sanity: identical group means -> 0, separated groups -> near 1.
    flat = j06.one_way_icc1([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
    assert flat["icc_clamped"] == 0.0
    assert flat["deff"] == 1.0
    high = j06.one_way_icc1([[0.0, 0.1, -0.1], [10.0, 10.1, 9.9], [20.0, 20.1, 19.9]])
    assert high["icc_clamped"] > 0.99
    assert high["deff"] > 2.5

    # Honest underpowered exploratory fail rule vs powered confirmatory.
    j01_mei = json.loads((REPO_ROOT / "production/evidence/J01/protocol.json").read_text())["mei_regimes"]

    def _mk_contrasts(sd_primary: float, sd_safety: float):
        rows = [
            {
                "name": sp["name"],
                "family": "primary",
                "arm_a": sp["arm_a"],
                "arm_b": sp["arm_b"],
                "mean_net_gain_diff_pct": 0.0,
                "sd_net_gain_diff_pct": sd_primary,
                "stratum_cluster_icc": {"deff": 1.0},
            }
            for sp in j06.PRIMARY_CONTRASTS
        ]
        rows.append(
            {
                "name": j06.SAFETY_CONTRASTS[0]["name"],
                "family": "safety_non_inferiority",
                "arm_a": "joint_discovery_reentry",
                "arm_b": "direct_mlp",
                "mean_net_gain_diff_pct": 0.0,
                "sd_net_gain_diff_pct": sd_safety,
                "stratum_cluster_icc": {"deff": 1.0},
            }
        )
        return rows

    under = j06.compute_power_report(j01_mei, _mk_contrasts(5.0, 1.0), budget_cap_main=128)
    assert under["design_status"] == "underpowered_exploratory"
    assert under["promotion_allowed"] is False
    assert under["n_confirm_required_primary_paired_max"] > 128

    powered = j06.compute_power_report(j01_mei, _mk_contrasts(0.8, 0.4), budget_cap_main=128)
    assert powered["design_status"] == "powered_confirmatory"
    assert powered["promotion_allowed"] is True
    assert powered["n_confirm_planned_j07"] <= 128


def test_evidence_schema_hashes_and_lock_integrity():
    pilot_p = EVIDENCE_DIR / "pilot.json"
    power_p = EVIDENCE_DIR / "power.json"
    lock_p = EVIDENCE_DIR / "lock.json"
    assert pilot_p.is_file() and power_p.is_file() and lock_p.is_file()

    total_bytes = pilot_p.stat().st_size + power_p.stat().st_size + lock_p.stat().st_size
    assert total_bytes < 1024 * 1024, f"evidence exceeds 1 MiB: {total_bytes}"

    pilot_doc = json.loads(pilot_p.read_text(encoding="utf-8"))
    power_doc = json.loads(power_p.read_text(encoding="utf-8"))
    lock_doc = json.loads(lock_p.read_text(encoding="utf-8"))

    # Default package surface remains untouched.
    assert policies.DEFAULT == "direct"
    assert policies.DEFAULT_STYLE == "mlp"
    assert pilot_doc["default_policy"] == "direct/mlp"
    assert power_doc["default_policy"] == "direct/mlp"
    assert lock_doc["default_policy"] == "direct/mlp"

    # Pilot invariants.
    assert pilot_doc["j07_seeds_executed"] == 0
    assert pilot_doc["total_fallbacks"] == 0
    assert pilot_doc["total_ordinary_paid_while_withdrawn"] == 0
    assert pilot_doc["tuning_sweeps"]["locked_pi"] == 0.5
    assert len(pilot_doc["arm_summaries"]) == 15
    assert len(pilot_doc["paired_contrasts"]) == 13
    assert pilot_doc["disjoint_seed_audit"]["ok"] is True

    # Recompute exact power values from stored SDs and verify consistency.
    assert power_doc["holm_alpha"] == 0.05
    assert power_doc["k_primary"] == 3
    assert power_doc["target_power"] == 0.80
    assert power_doc["promotion_allowed"] is (power_doc["design_status"] == "powered_confirmatory")
    alpha_step1 = power_doc["holm_alpha"] / power_doc["k_primary"]
    for pc in power_doc["primary_contrasts"]:
        n_exp, pw_exp = j06.required_n_paired(
            pc["delta_min_pct"], pc["sd_pilot_pct"], alpha_step1, target_power=power_doc["target_power"]
        )
        assert pc["n_confirm_paired"] == n_exp
        assert math.isclose(pc["achieved_power_at_n_confirm"], pw_exp, abs_tol=1e-5)

    # Lock schema, canonical confirm analyzer hash, and every locked file SHA-256.
    assert lock_doc["schema"] == "clipr-j06-lock/1"
    assert lock_doc["confirm_py_exists_at_j06"] is False
    assert lock_doc["confirm_py_target_path"] == "studies/joint/confirm.py"
    spec_sha = j06._sha256_bytes(j06._canonical_json_bytes(lock_doc["confirm_analysis_spec"]))
    assert lock_doc["confirm_analysis_spec_sha256"] == spec_sha

    assert "studies/joint/pilot.py" in lock_doc["code_sha256"]
    assert "production/evidence/J06/pilot.json" in lock_doc["code_sha256"]
    assert "production/evidence/J06/power.json" in lock_doc["code_sha256"]
    for rel, expected_sha in lock_doc["code_sha256"].items():
        fpath = REPO_ROOT / rel
        assert fpath.is_file(), f"missing locked file: {rel}"
        assert _sha256_file(fpath) == expected_sha, f"hash mismatch for {rel}"

    # Unopened J07 pool re-audited against pilot and prior registries.
    c_pool = lock_doc["j07_confirm_pool"]
    assert c_pool["status"] == "unopened"
    assert c_pool["opened_in_j06"] is False
    assert c_pool["executed_in_j06"] == 0
    assert c_pool["n_main_slots"] == 128
    assert c_pool["n_cuda_slots"] == 32
    reaudit = j06.verify_j06_j07_disjoint(
        pilot_doc["seed_registry"], c_pool, prior_json_paths=PRIOR_PATHS
    )
    assert reaudit["ok"] is True
    assert lock_doc["disjoint_seed_audit"] == reaudit


def test_j06_artifacts_public_safe_hygiene():
    banned = (
        "/ho" + "me/",
        "cosmo" + "apjw",
        "cosmo_" + "debian",
        "stats" + "claw",
        ".sa" + "ves",
        "gh" + "o_",
        "DA" + "G-",
        "w" + "f_",
    )
    targets = [
        REPO_ROOT / "studies/joint/pilot.py",
        REPO_ROOT / "tests/test_joint_pilot.py",
        EVIDENCE_DIR / "pilot.json",
        EVIDENCE_DIR / "power.json",
        EVIDENCE_DIR / "lock.json",
    ]
    for path in targets:
        text = path.read_text(encoding="utf-8")
        for pat in banned:
            assert pat not in text, f"forbidden pattern found in {path.name}"
