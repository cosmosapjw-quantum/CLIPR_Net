"""Verification tests for RC2 DAG node D1 independent clean-room recount."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "tools/rc2_recount_d1.py"
FINDINGS_PATH = REPO / "production/rc2/validation/D1/findings.json"

ALLOWED_LABELS = {
    "ESTABLISHED_REDUCTION",
    "NUMERICALLY_CONFIRMED_SCOPED",
    "NEGATIVE_RESULT",
    "INCONCLUSIVE_UNDERPOWERED",
    "UNESTIMATED_ZERO_EXPOSURE",
    "IMPLEMENTATION_VERIFIED",
    "DEFERRED_EXTERNAL_GPU",
}

REQUIRED_CLAIM_KEYS = {
    "id",
    "node",
    "hypothesis",
    "classification",
    "effect_size",
    "simultaneous_ci95",
    "proof_or_counterexample",
    "validity_scope",
    "failure_modes",
    "allowed_claims",
    "disallowed_claims",
}


def _load_script_module():
    spec = importlib.util.spec_from_file_location("rc2_recount_d1", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rc2_recount_d1"] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_findings() -> dict:
    assert FINDINGS_PATH.is_file(), f"missing {FINDINGS_PATH}"
    return json.loads(FINDINGS_PATH.read_text(encoding="utf-8"))


def test_clean_room_imports_only_stdlib_numpy_scipy():
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"), filename=str(SCRIPT))
    allowed_roots = set(sys.stdlib_module_names) | {"numpy", "scipy"}
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative imports forbidden in clean-room script"
            if node.module:
                imported.add(node.module.split(".")[0])
    forbidden = imported - allowed_roots
    assert not forbidden, f"forbidden imports detected: {sorted(forbidden)}"
    assert "numpy" in imported and "scipy" in imported


def test_findings_core_invariants_and_locked_defaults():
    data = _load_findings()
    assert data["node"] == "D1"
    assert data["target"] == "1.3.0rc2"
    assert data["publication"] == "held_before_tag"
    assert data["recount_mismatches"] == 0, data["recount_mismatch_details"]
    assert data["exaggeration_violations"] == 0, data["exaggeration_violation_details"]
    assert data["default_policy_change_allowed"] is False
    assert data["locked_defaults"] == {
        "policies_default": "direct",
        "default_style": "mlp",
        "quartz_cpu": "observe_only",
        "active_controller": False,
        "cpu_plus_gpu": False,
    }


def test_review_bindings_match_disk_sha256():
    data = _load_findings()
    bindings = data["review_bindings"]
    assert set(bindings) == {"L1", "B1", "R3", "R4", "J2", "R5", "A1", "Q1"}
    for nid, info in bindings.items():
        ev_path = REPO / info["evidence_path"]
        actual = hashlib.sha256(ev_path.read_bytes()).hexdigest()
        assert info["sha256_match"] is True, nid
        assert info["evidence_sha256"] == actual == info["review_sha256"], nid


def test_claims_schema_labels_and_non_exaggeration():
    data = _load_findings()
    claims = data["claims"]
    assert len(claims) == 26
    ids = [c["id"] for c in claims]
    assert len(ids) == len(set(ids))
    seen_labels = set()
    for c in claims:
        assert REQUIRED_CLAIM_KEYS.issubset(c.keys()), c["id"]
        assert c["classification"] in ALLOWED_LABELS, c["id"]
        assert isinstance(c["validity_scope"], str) and c["validity_scope"].strip()
        assert isinstance(c["failure_modes"], list) and c["failure_modes"]
        assert isinstance(c["allowed_claims"], list) and c["allowed_claims"]
        assert isinstance(c["disallowed_claims"], list) and c["disallowed_claims"]
        seen_labels.add(c["classification"])
    expected_labels = ALLOWED_LABELS if data["deferred_gpu_slices"] else (ALLOWED_LABELS - {"DEFERRED_EXTERNAL_GPU"})
    assert seen_labels == expected_labels


def test_scientific_substance_across_nodes():
    data = _load_findings()
    pilots = data["pilot_baselines"]
    assert pilots["scope"] == "pilot_development_only_not_confirmatory"
    assert pilots["promotion_allowed"] is False
    assert pilots["budget_unmatched_conditions"]

    r4 = data["nodes"]["R4"]
    assert r4["all_thresholds_passed"] is False
    assert r4["e_same_S_counterexample"]["S_abs_diff"] <= 1e-12
    assert r4["e_same_S_counterexample"]["fourth_power_sum_a"] == pytest.approx(4.0)
    assert r4["e_same_S_counterexample"]["fourth_power_sum_b"] == pytest.approx(8.0)
    assert r4["b1_overlap_sweep"]["rho_0.7"]["threshold_passed"] is False

    j2 = data["nodes"]["J2"]
    assert j2["total_runs"] == 896
    assert j2["prefix_match_all_clusters"] is True
    assert j2["zero_exposure_strata_count"] == 16
    assert not any(j2["clears_delta_min_1pp_by_world"].values())

    r5 = data["nodes"]["R5"]
    assert r5["total_runs"] == 960
    assert r5["all_timing_gates_passed"] is True
    assert r5["zero_exposure_strata_count"] == 22
    assert r5["budgets"]["short"]["any_primary_clears_1pp"] is False
    assert r5["budgets"]["long"]["any_primary_clears_1pp"] is False
    assert r5["budgets"]["short"]["reduction_verdicts"]["overlap_0.7_quadratic"]["reduced_to"] == "direct_quadratic"
    assert r5["budgets"]["short"]["reduction_verdicts"]["same_S_fourth_moment"]["reduced_to"] == "direct_fourth_moment"

    b1 = data["nodes"]["B1"]
    assert b1["cpu_probe_checks_all_true"] is True
    assert b1["cpu_probe_checks_count"] == 11
    assert b1["cuda_exclusive_ran"] is True
    assert b1["valid_cuda_executed"] is True
    assert b1["union_rows_checked"] == 54

    a1 = data["nodes"]["A1"]
    assert a1["selfplay_games_replayed"] == 1600
    assert a1["arena_games_replayed"] == 2600
    assert a1["diagnostic_3x3_games_excluded"] == 360
    assert a1["cpu_equal_wall"]["uniform_puct"]["eligible_for_superiority"] is True
    assert a1["cpu_equal_wall"]["uniform_puct"]["diff_vs_half"] < -0.10
    assert a1["cpu_equal_wall"]["heuristic_ab"]["eligible_for_superiority"] is False
    assert a1["cuda_slice_completed"] is True
    assert a1["cuda_equal_wall"]["uniform_puct"]["eligible_for_superiority"] is True
    assert a1["cuda_equal_wall"]["uniform_puct"]["diff_vs_half"] < -0.15
    assert a1["all_train_ledgers_valid"] is True

    q1 = data["nodes"]["Q1"]
    assert q1["games_replayed"] == 2112
    assert q1["gpu_2x2_complete"] is True
    assert q1["deferred_gpu_cells"] == []
    assert q1["equal_wall_timing_gate"]["passed"] is False
    assert q1["equal_wall_timing_gate"]["eligible_for_superiority"] is False
    assert q1["gpu_conditioned_timing_gate"]["passed"] is False
    assert q1["f3_reverification_passed"] is True
    assert q1["audits_all_passed"] is True
    assert q1["cleanup_clean"] is True

    pq = data["pub_quality"]
    assert pq["E1"]["joint_false_id_count"] == 0
    assert pq["E1"]["joint_upper_bound_lt_005"] is True
    assert pq["E2"]["n_seeds"] == 64
    assert pq["E4"]["total_cells"] == 68


def test_deferred_gpu_slices_reflect_live_state():
    data = _load_findings()
    b1 = data["nodes"]["B1"]
    a1 = data["nodes"]["A1"]
    q1 = data["nodes"]["Q1"]
    deferred_nodes = {s["node"] for s in data["deferred_gpu_slices"]}
    expected = set()
    if not b1["cuda_exclusive_ran"]:
        expected.add("B1")
    if not a1["cuda_slice_completed"]:
        expected.add("A1")
    if q1["deferred_gpu_cells"]:
        expected.add("Q1")
    assert deferred_nodes == expected


def test_deterministic_rebuild_matches_committed_findings(tmp_path: Path):
    out_a = tmp_path / "a.json"
    out_b = tmp_path / "b.json"
    for out in (out_a, out_b):
        proc = subprocess.run(
            [sys.executable, "-B", str(SCRIPT), "--repo", str(REPO), "--out", str(out)],
            capture_output=True,
            text=True,
            check=True,
        )
        summary = json.loads(proc.stdout)
        assert summary["recount_mismatches"] == 0
        assert summary["exaggeration_violations"] == 0
    sha_committed = hashlib.sha256(FINDINGS_PATH.read_bytes()).hexdigest()
    sha_a = hashlib.sha256(out_a.read_bytes()).hexdigest()
    sha_b = hashlib.sha256(out_b.read_bytes()).hexdigest()
    assert sha_a == sha_b == sha_committed


def test_helpers_and_exaggeration_guard_detect_violations():
    mod = _load_script_module()
    assert mod.merge_interval_union_ms([(0.0, 5.0), (3.0, 8.0), (10.0, 12.0)]) == pytest.approx(10.0)
    ci = mod.clopper_pearson_ci95(0, 24)
    assert ci[0] == 0.0 and 0.14 < ci[1] < 0.15
    bad_claims = [{
        "id": "BAD",
        "node": "PILOTS",
        "classification": "NEGATIVE_RESULT",
        "allowed_claims": ["Confirmatory superiority achieved; promote to default"],
    }]
    viols = mod.audit_exaggerations(
        bad_claims,
        {"policies_default": "roles", "default_style": "mlp", "quartz_cpu": "active", "active_controller": True, "cpu_plus_gpu": True},
        {"promotion_allowed": True},
    )
    assert len(viols) >= 5


def test_public_safe_hygiene_and_packaging_exclusion():
    bad_fragments = (
        "/ho" + "me/",
        "cosmo" + "_debian",
        "stats" + "claw",
        ".sa" + "ves",
        "gh" + "o_",
        "tok" + "en",
        "cog" + "weave",
        "ct" + "xc",
        "phys" + "math",
        "anti" + "gravity",
        "sub" + "agent",
    )
    user_marker = "cosmo" + "sapjw"
    for path in (SCRIPT, Path(__file__), FINDINGS_PATH):
        text = path.read_text(encoding="utf-8")
        low = text.lower()
        for frag in bad_fragments:
            assert frag not in low, f"hygiene hit {frag!r} in {path.name}"
        cleaned = text.replace(user_marker + "-quantum/CLIPR_Net", "")
        assert user_marker not in cleaned.lower(), f"user marker hit in {path.name}"
    build_rel = importlib.util.spec_from_file_location("build_release", REPO / "tools/build_release.py")
    assert build_rel is not None and build_rel.loader is not None
    bmod = importlib.util.module_from_spec(build_rel)
    build_rel.loader.exec_module(bmod)
    rels = [
        str(SCRIPT.relative_to(REPO)),
        str(Path(__file__).resolve().relative_to(REPO)),
        str(FINDINGS_PATH.relative_to(REPO)),
    ]
    assert not bmod.sources(rels)
