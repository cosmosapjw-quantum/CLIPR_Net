"""Unit, lock-binding, raw.xz integrity, and recount tests for J07 confirmation."""

from __future__ import annotations

import hashlib
import json
import lzma
import math
from pathlib import Path

import numpy as np
import pytest

from clipr_net import policies
from clipr_net.world import world
from studies.joint import bench
from studies.joint import confirm as j07

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = REPO_ROOT / "production" / "evidence" / "J06" / "lock.json"
EVIDENCE_DIR = REPO_ROOT / "production" / "evidence" / "J07"
RAW_XZ_PATH = EVIDENCE_DIR / "raw.xz"
CONTRASTS_PATH = EVIDENCE_DIR / "contrasts.json"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_lock_verification_and_fail_closed(tmp_path: Path):
    info = j07.load_and_verify_lock(LOCK_PATH, REPO_ROOT)
    assert info["disjoint_audit"]["ok"] is True
    assert policies.DEFAULT == "direct"
    assert policies.DEFAULT_STYLE == "mlp"

    lock_doc = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    assert lock_doc["confirm_analysis_spec_sha256"] == info["confirm_analysis_spec_sha256"]

    # Tampered confirm_analysis_spec must fail closed.
    bad_spec = json.loads(json.dumps(lock_doc))
    bad_spec["confirm_analysis_spec"]["delta_min_pct"] = 0.01
    bad_spec_path = tmp_path / "bad_spec.json"
    bad_spec_path.write_text(json.dumps(bad_spec), encoding="utf-8")
    with pytest.raises(ValueError, match="confirm_analysis_spec_sha256 mismatch"):
        j07.load_and_verify_lock(bad_spec_path, REPO_ROOT)

    # Tampered code digest must fail closed.
    bad_code = json.loads(json.dumps(lock_doc))
    bad_code["code_sha256"]["src/clipr_net/policies.py"] = "0" * 64
    bad_code_path = tmp_path / "bad_code.json"
    bad_code_path.write_text(json.dumps(bad_code), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        j07.load_and_verify_lock(bad_code_path, REPO_ROOT)

    # Opened pool flag must fail closed.
    bad_pool = json.loads(json.dumps(lock_doc))
    bad_pool["j07_confirm_pool"]["opened_in_j06"] = True
    bad_pool_path = tmp_path / "bad_pool.json"
    bad_pool_path.write_text(json.dumps(bad_pool), encoding="utf-8")
    with pytest.raises(ValueError, match="prior opening"):
        j07.load_and_verify_lock(bad_pool_path, REPO_ROOT)


def test_holm_and_paired_stats_and_sign_perturbations():
    # Exact monotonic Holm-Bonferroni step-down.
    # Sorted: 0.01 <= 0.05/3 (rej), 0.02 <= 0.05/2 (rej), 0.04 <= 0.05/1 (rej).
    adj, rej = j07.holm_bonferroni([0.04, 0.01, 0.02], 0.05)
    assert math.isclose(adj[1], 0.03, abs_tol=1e-12)
    assert math.isclose(adj[2], 0.04, abs_tol=1e-12)
    assert math.isclose(adj[0], 0.04, abs_tol=1e-12)
    assert rej == [True, True, True]

    # Step-down halts at first failure even when a subsequent sorted p is smaller than its own rank bound.
    # Sorted: 0.02 > 0.05/3=0.01667 (stop!), 0.021 <= 0.05/2 (still False!), 0.024 <= 0.05 (still False!).
    adj2, rej2 = j07.holm_bonferroni([0.02, 0.021, 0.024], 0.05)
    assert rej2 == [False, False, False]
    assert adj2[0] <= adj2[1] <= adj2[2]

    # Paired stats sanity (positive, negative, non-inferiority).
    pos = j07.paired_contrast_stats(
        [1.0, 1.2, 0.9, 1.1, 1.0, 1.3],
        "greater",
        alpha=0.05,
        delta_min_pct=0.5,
        stratum_groups={"mixed": [1.0, 1.2], "mux": [0.9, 1.1], "reverse": [1.0, 1.3]},
    )
    assert pos["mean"] > 1.0
    assert pos["ci95_two_sided"][0] < pos["mean"] < pos["ci95_two_sided"][1]
    assert pos["wins"] == 6 and pos["losses"] == 0
    assert pos["p_raw"] < 1e-4

    ni_pass = j07.paired_contrast_stats(
        [-0.05, -0.02, 0.01, -0.04, 0.0, -0.03], "non_inferior", alpha=0.05, margin_pct=0.25
    )
    assert ni_pass["non_inferior_pass"] is True

    ni_fail = j07.paired_contrast_stats(
        [-0.4, -0.5, -0.35, -0.45, -0.38, -0.42], "non_inferior", alpha=0.05, margin_pct=0.25
    )
    assert ni_fail["non_inferior_pass"] is False

    # Sign perturbation preserves base arm 0 and exact unary projection for interaction_flip.
    p_orig, _ = world(11061001, "mux")
    p_ff, diag_ff = j07.perturb_world_probs(p_orig, "full_flip")
    assert np.allclose(p_ff[:, 0, :], p_orig[:, 0, :])
    assert np.allclose(p_ff[:, 1:, :], 1.0 - p_orig[:, 1:, :])
    assert diag_ff["max_abs_delta"] > 0.0

    p_if, diag_if = j07.perturb_world_probs(p_orig, "interaction_flip")
    assert np.allclose(p_if[:, 0, :], p_orig[:, 0, :])
    assert diag_if["max_unary_proj_drift"] < 1e-12
    assert diag_if["mean_abs_interaction_residual"] > 0.0


def test_raw_xz_integrity_and_independent_recount():
    assert RAW_XZ_PATH.is_file(), "missing production/evidence/J07/raw.xz"
    assert CONTRASTS_PATH.is_file(), "missing production/evidence/J07/contrasts.json"

    raw_xz_bytes = RAW_XZ_PATH.read_bytes()
    assert len(raw_xz_bytes) < j07.RAW_XZ_MAX_BYTES, f"raw.xz exceeds 5 MiB: {len(raw_xz_bytes)}"

    raw_json_bytes = lzma.decompress(raw_xz_bytes)
    raw_doc = json.loads(raw_json_bytes.decode("utf-8"))
    stored = json.loads(CONTRASTS_PATH.read_text(encoding="utf-8"))
    lock_doc = json.loads(LOCK_PATH.read_text(encoding="utf-8"))

    # Default policy surface untouched.
    assert policies.DEFAULT == "direct"
    assert policies.DEFAULT_STYLE == "mlp"
    assert stored["default_policy"] == "direct/mlp"
    assert stored["default_policy_modified"] is False

    # Provenance digests bind raw.xz, decompressed JSON, lock.json, and confirm.py.
    prov = stored["provenance"]
    assert _sha256_file(RAW_XZ_PATH) == prov["raw_xz_sha256"]
    assert hashlib.sha256(raw_json_bytes).hexdigest() == prov["raw_json_sha256"]
    assert _sha256_file(LOCK_PATH) == prov["lock_sha256"]
    assert lock_doc["confirm_analysis_spec_sha256"] == prov["confirm_analysis_spec_sha256"]
    assert raw_doc["lock_sha256"] == prov["lock_sha256"]
    assert raw_doc["confirm_analysis_spec_sha256"] == prov["confirm_analysis_spec_sha256"]
    assert raw_doc["phase_names"] == list(bench.PHASE_NAMES)
    assert prov["disjoint_seed_audit_ok"] is True

    # Exact row counts across all locked regimes (no dropped or substituted seeds).
    rows = raw_doc["rows"]
    eq_cpu = [r for r in rows if r["regime"] == "equal_compute_cpu"]
    eq_wall = [r for r in rows if r["regime"] == "equal_wall_time_cpu"]
    cuda_rows = [r for r in rows if r["regime"] == "cuda_confirm_slice"]
    sign_rows = [r for r in rows if r["regime"] == "sign_perturbation_cpu"]

    main_entries = [e for e in lock_doc["j07_confirm_pool"]["entries"] if e["split"] == "confirm"]
    cuda_entries = [e for e in lock_doc["j07_confirm_pool"]["entries"] if e["split"] == "confirm_cuda"]
    expected_main_seeds = {int(e["stream_seed"]) for e in main_entries}
    expected_cuda_seeds = {int(e["stream_seed"]) for e in cuda_entries}

    assert len(eq_cpu) == 128 * 15
    assert len(eq_wall) == 128 * 15
    assert {int(r["seed"]) for r in eq_cpu} == expected_main_seeds
    assert {int(r["seed"]) for r in eq_wall} == expected_main_seeds
    assert len({(int(r["seed"]), r["arm"]) for r in eq_cpu}) == 128 * 15
    assert len({(int(r["seed"]), r["arm"]) for r in eq_wall}) == 128 * 15
    assert all(int(r["reads"]) == 12 * 4096 for r in eq_cpu)
    assert all(int(r["paid_wd"]) == 0 for r in rows)
    assert all(float(r["dl_ms"]) == float(lock_doc["model_policy_configs"]["equal_wall_time_deadline_ms"]) for r in eq_wall)
    assert all(float(r["dl_ms"]) == 0.0 for r in eq_cpu)

    if cuda_rows:
        assert len(cuda_rows) == 32 * 15
        assert {int(r["seed"]) for r in cuda_rows} == expected_cuda_seeds
    assert len(sign_rows) == 24 * len(j07.SIGN_PERT_ARMS) * len(j07.SIGN_PERT_MODES)

    # Zero J06 pilot seed contamination inside J07 raw.xz.
    pilot_doc = json.loads((REPO_ROOT / "production" / "evidence" / "J06" / "pilot.json").read_text(encoding="utf-8"))
    pilot_seeds = {int(e["stream_seed"]) for e in pilot_doc["seed_registry"]["entries"]}
    raw_seeds = {int(r["seed"]) for r in rows}
    assert pilot_seeds.isdisjoint(raw_seeds)

    # Full independent recount matches stored contrasts.json verbatim.
    recount_summary = j07.recount_and_verify(EVIDENCE_DIR, LOCK_PATH)
    assert recount_summary["ok"] is True
    assert recount_summary["n_raw_rows"] == len(rows)

    # Independently recompute one primary contrast directly from raw counts without calling analyze_from_raw.
    eq_map = {(int(r["seed"]), r["arm"]): r for r in eq_cpu}
    r_bar = float(lock_doc["model_policy_configs"]["r_bar"])
    diffs = []
    for e in main_entries:
        s = int(e["stream_seed"])
        ra = eq_map[(s, "joint_discovery_reentry")]
        rb = eq_map[(s, "best_unary")]
        va = 100.0 * (ra["hits"] - r_bar * ra["paid"]) / ra["reads"]
        vb = 100.0 * (rb["hits"] - r_bar * rb["paid"]) / rb["reads"]
        diffs.append(va - vb)
    stored_bu = stored["equal_compute_cpu_matrix"]["net_gain_pct"]["primary"][0]
    assert stored_bu["name"] == "joint_reentry_vs_best_unary"
    assert stored_bu["n"] == 128
    assert math.isclose(float(np.mean(diffs)), stored_bu["mean"], abs_tol=1e-6)
    assert math.isclose(float(np.std(diffs, ddof=1)), stored_bu["sd"], abs_tol=1e-6)


def test_j07_artifacts_public_safe_hygiene():
    banned = (
        "/ho" + "me/",
        "cosmo" + "apjw",
        "cosmo_" + "debian",
        "stats" + "claw",
        ".sa" + "ves",
        "gh" + "o_",
        "to" + "ken",
        "DA" + "G-",
        "w" + "f_",
        "sub" + "agent",
        "work" + "flow",
        "orches" + "trator",
    )
    targets = [
        REPO_ROOT / "studies" / "joint" / "confirm.py",
        REPO_ROOT / "tests" / "test_joint_confirm.py",
        CONTRASTS_PATH,
    ]
    for path in targets:
        text = path.read_text(encoding="utf-8")
        lower = text.lower()
        for pat in banned:
            assert pat.lower() not in lower, f"forbidden pattern {pat!r} found in {path.name}"
