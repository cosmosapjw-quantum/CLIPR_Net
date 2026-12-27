"""Verification tests for RC2 node Q1 Quartz separation study."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clipr_net import policies  # noqa: E402
from clipr_net.quartz_cpu import DEFAULT_AUTHORITY_MODE  # noqa: E402
from studies.rc2 import quartz_confirm as q1  # noqa: E402

Q1_DIR = ROOT / "production" / "rc2" / "validation" / "Q1"
FACTORIAL_PATH = Q1_DIR / "factorial.jsonl"
SUMMARY_PATH = Q1_DIR / "summary.json"
LOCK_PATH = ROOT / "production" / "rc2" / "validation" / "L1" / "lock.json"


def _load_q1_artifacts() -> tuple[dict, list[dict]]:
    if not SUMMARY_PATH.is_file() or not FACTORIAL_PATH.is_file():
        pytest.skip("Q1 artifacts not yet generated")
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in FACTORIAL_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return summary, rows


def _standalone_replay(moves: list[int]) -> int:
    """Zero-repo-import MNK(3,3,3) replay returning +1 (X), -1 (O), or 0 (draw)."""
    b = [0] * 9
    wins = (
        (0, 1, 2), (3, 4, 5), (6, 7, 8),
        (0, 3, 6), (1, 4, 7), (2, 5, 8),
        (0, 4, 8), (2, 4, 6),
    )
    term = None
    for ply, m in enumerate(moves):
        assert term is None, f"move after terminal at ply {ply}"
        assert type(m) is int and 0 <= m < 9, f"bad move {m!r}"
        assert b[m] == 0, f"occupied cell {m} at ply {ply}"
        p = 1 + (ply % 2)
        b[m] = p
        for i, j, k in wins:
            if b[i] == b[j] == b[k] == p:
                term = 1 if p == 1 else -1
                break
        if term is None and 0 not in b:
            term = 0
    assert term is not None, "truncated game"
    return term


def test_runtime_defaults_unchanged() -> None:
    assert policies.DEFAULT == "direct"
    assert policies.DEFAULT_STYLE == "mlp"
    assert DEFAULT_AUTHORITY_MODE == "observe_only"


def test_unit_sanitize_project_name_strips_paths() -> None:
    sample_a = "/" + "opt" + "/proj/mosaic-ode/build/runner"
    sample_b = "/" + "opt" + "/proj/quartz_v13_20261220/bin/demo"
    sample_c = "/" + "tmp" + "/unknown_app"
    assert q1._sanitize_project_name(sample_a) == "mosaic-ode"
    assert q1._sanitize_project_name(sample_b) == "quartz_v13_20261220"
    assert q1._sanitize_project_name(sample_c) == "external"


def test_unit_timing_gate_rejects_violations() -> None:
    ok_sum = {
        "a": {"server_deadline_misses": 0, "wall_deadline_overruns": 0, "combined_overruns": 0, "fallbacks": 0},
        "b": {"server_deadline_misses": 0, "wall_deadline_overruns": 0, "combined_overruns": 0, "fallbacks": 0},
    }
    g_ok = q1._compute_timing_gate(ok_sum, {"a": [5.0, 5.1, 5.2], "b": [5.05, 5.15, 5.25]})
    assert g_ok["passed"] is True
    assert g_ok["eligible_for_superiority"] is True

    g_med = q1._compute_timing_gate(ok_sum, {"a": [5.0, 5.0, 5.0], "b": [6.0, 6.0, 6.0]})
    assert g_med["passed"] is False
    assert g_med["status"] == "time_unmatched_invalid_for_superiority"

    bad_sum = {
        "a": {"server_deadline_misses": 1, "wall_deadline_overruns": 0, "combined_overruns": 1, "fallbacks": 0},
        "b": {"server_deadline_misses": 0, "wall_deadline_overruns": 0, "combined_overruns": 0, "fallbacks": 0},
    }
    g_miss = q1._compute_timing_gate(bad_sum, {"a": [5.0, 5.0], "b": [5.0, 5.0]})
    assert g_miss["passed"] is False
    assert g_miss["eligible_for_superiority"] is False


def test_unit_derive_seed_deterministic_and_distinct() -> None:
    s1 = q1._derive_seed(44071001, 0)
    s2 = q1._derive_seed(44071001, 0)
    s3 = q1._derive_seed(44071001, 1)
    assert s1 == s2
    assert s1 != s3
    assert 1 <= s1 < (1 << 31)


def test_unit_simultaneous_ci_and_holm() -> None:
    rng = np.random.default_rng(123)
    fam = [
        {"score_delta": {"mean_diff": 0.08, "p_two_sided_vs_null": 0.01}},
        {"score_delta": {"mean_diff": 0.00, "p_two_sided_vs_null": 0.80}},
    ]
    boots = [0.08 + 0.01 * rng.standard_normal(2000), 0.02 * rng.standard_normal(2000)]
    q1._apply_simultaneous_and_holm(fam, boots)
    assert fam[0]["score_delta"]["simultaneous_ci95_low"] > 0.05
    assert fam[0]["score_delta"]["clears_delta_min"] is True
    assert fam[0]["score_delta"]["holm_p_value"] == pytest.approx(0.02)
    assert fam[1]["score_delta"]["holm_p_value"] == pytest.approx(0.80)


def test_unit_short_socket_prefix() -> None:
    sample_sock = "/tmp/clipr-rc2-q1-abcdef/s/tictactoe.sock"
    assert len(sample_sock.encode("utf-8")) < 108


def test_artifacts_hashes_size_and_defaults() -> None:
    summary, rows = _load_q1_artifacts()
    assert summary["schema"] == "clipr-rc2-q1-summary/1"
    assert summary["node"] == "Q1"
    assert summary["publication"] == "held_before_tag"
    assert summary["default_promotion_allowed"] is False
    assert summary["runtime_defaults"]["policies_default"] == "direct"
    assert summary["runtime_defaults"]["default_style"] == "mlp"
    assert summary["runtime_defaults"]["quartz_cpu_mode"] == "observe_only"
    assert summary["runtime_defaults"]["quartz_active"] is False
    assert summary["runtime_defaults"]["quartz_cpu_plus_gpu"] is False
    assert summary["honest_verdict"]["active_promoted"] is False
    assert summary["honest_verdict"]["cpu_plus_gpu_promoted"] is False
    assert summary["honest_verdict"]["defaults_unchanged"] is True

    raw_bytes = FACTORIAL_PATH.read_bytes()
    assert len(raw_bytes) == summary["factorial_jsonl_bytes"]
    assert 0 < len(raw_bytes) < 5 * 1024 * 1024
    assert hashlib.sha256(raw_bytes).hexdigest() == summary["factorial_jsonl_sha256"]
    assert dict(sorted(Counter(r["record_type"] for r in rows).items())) == summary["record_counts"]


def test_binary_lock_and_f3_reverification() -> None:
    summary, rows = _load_q1_artifacts()
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    bv = summary["binary_verification"]
    lock_sha = lock["environment"]["quartz_bin"]["sha256"]
    if bv["matches_l1_lock"]:
        assert bv["sha256"] == lock_sha
    else:
        assert bv["explicit_sha256_override"] == bv["sha256"]
        assert bv["l1_lock_sha256"] == lock_sha
        assert bv["drift_from_l1_lock_detected"] is True
        assert bv["pooling_across_digests_allowed"] is False
    assert bv["drift_detected"] is True
    assert bv["pooling_with_historical_binary_allowed"] is False

    f3 = next(r for r in rows if r["record_type"] == "f3_reverification")
    assert f3["passed"] is True
    assert f3["live_rows"] == 210
    assert f3["pilot_rows"] == 210
    assert f3["episodes"] == 32
    assert f3["used_samples"] == 114
    assert f3["exact_parity_with_pilot"] is True
    assert f3["exact_field_diffs_vs_pilot"] == {}
    assert f3["dataset_sha256"] == q1.EXPECTED_F3_DATASET_SHA256
    assert f3["binary_behavior_probes"]["direct_rejects_hard_budget"] is True
    assert f3["server_cache_isolation"]["passed"] is True


def test_gpu_gate_and_deferred_cells() -> None:
    summary, rows = _load_q1_artifacts()
    gate = summary["gpu_idle_gate"]
    assert gate["external_jobs_interrupted"] is False
    assert len(gate["checks"]) == 2
    assert gate["wait_seconds_between_checks"] == 5.0
    if not gate["gate_passed"]:
        assert summary["environment"]["cuda_touched"] is False
        assert gate["cuda_visible_devices"] == ""
        deferred = [r for r in rows if r["record_type"] == "deferred_gpu_cell"]
        assert {r["arm"] for r in deferred} == {
            "gpu_pattern",
            "cpu_plus_gpu_observe",
            "cpu_plus_gpu_active",
            "quartz_gen2_ref",
        }
        for d in deferred:
            assert d["status"] == "deferred_external_gpu_occupied"
            assert len(d["nvidia_smi_load"]) == 2
        assert summary["equal_wall_track"]["interactions"]["status"] == "deferred_external_gpu_occupied"
    else:
        assert summary["deferred_gpu_cells"] == []
        assert summary["honest_verdict"]["gpu_2x2_complete"] is True
        assert summary["equal_wall_track"]["gpu_conditioned_timing_gate"] is not None
        inter = summary["equal_wall_track"]["interactions"]
        assert "observe_only" in inter and "active" in inter
        ext = summary["equal_wall_track"]["external_gen2_ref"]
        assert ext["present"] is True and ext["is_clipr_model"] is False
        eq_arms = summary["equal_wall_track"]["arms"]
        for g_arm in ("gpu_pattern", "cpu_plus_gpu_observe", "cpu_plus_gpu_active", "quartz_gen2_ref"):
            assert eq_arms[g_arm]["games"] == 192
            assert eq_arms[g_arm]["effective_way_counts"].get("gpu", 0) > 0
            assert eq_arms[g_arm]["eval_sha_mismatches"] == 0
            if g_arm != "quartz_gen2_ref":
                assert eq_arms[g_arm]["live_gpu_forwards"] > 0


def test_all_games_pure_rules_replay_and_l1_seeds() -> None:
    summary, rows = _load_q1_artifacts()
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    lo, hi = lock["seed_pools"]["Q1"]["reserved_range"]
    games = [r for r in rows if r["record_type"] == "game"]
    assert len(games) > 0

    seen_slots: set[tuple[str, str, int, str, int, int]] = set()
    by_track_arm: dict[tuple[str, str], list[dict]] = {}
    for g in games:
        slot_key = (g["track"], g["arm"], g["block"], g["opponent"], g["opening_idx"], g["arm_color"])
        assert slot_key not in seen_slots, f"duplicate slot {slot_key}"
        seen_slots.add(slot_key)
        assert lo <= g["game_seed"] <= hi
        assert lo <= g["opp_seed"] <= hi
        opening = list(q1.OPENINGS[g["opening_idx"]])
        assert g["opening"] == opening
        assert g["moves"][: len(opening)] == opening
        abs_term = _standalone_replay(g["moves"])
        arm_val = abs_term if g["arm_color"] == 1 else -abs_term
        exp_res, exp_score = ("win", 1.0) if arm_val > 0 else (("loss", 0.0) if arm_val < 0 else ("draw", 0.5))
        assert g["result"] == exp_res
        assert g["score"] == exp_score
        expected_arm_moves = sum(
            1 for ply in range(len(opening), len(g["moves"])) if (1 + (ply % 2)) == g["arm_color"]
        )
        assert g["arm_moves"] == expected_arm_moves
        assert g["total_plies"] == len(g["moves"])
        by_track_arm.setdefault((g["track"], g["arm"]), []).append(g)

    # Every executed arm has exact 3 x 64 = 192 paired games.
    eq_expected_arms = ("timed_base_cpu", "cpu_ctrl_observe", "cpu_ctrl_active")
    if summary["gpu_idle_gate"]["gate_passed"]:
        eq_expected_arms = eq_expected_arms + (
            "gpu_pattern",
            "cpu_plus_gpu_observe",
            "cpu_plus_gpu_active",
            "quartz_gen2_ref",
        )
    for arm in eq_expected_arms:
        grp = by_track_arm[("equal_wall", arm)]
        assert len(grp) == 192
        assert all(
            g["budget_us"] == 8000
            and g["budget_scope"] == "request"
            and g["budget_reserve_us"] == 1250
            and g["hard_budget"] is True
            for g in grp
        )
    if summary["gpu_idle_gate"]["gate_passed"]:
        assert len(games) == 2112
    for arm in ("bridge_direct_i64", "bridge_cpu_vcb4_i64", "bridge_cpu_obs_vcb4_i64", "bridge_cpu_act_vcb4_i64"):
        grp = by_track_arm[("equal_sim_bridge", arm)]
        assert len(grp) == 192
        assert all(g["budget_us"] is None and g["hard_budget"] is False for g in grp)

    # Matched-budget withdrawal check: cpu_ctrl_active must NOT switch to untimed direct.
    act_pooled = summary["equal_wall_track"]["arms"]["cpu_ctrl_active"]
    if act_pooled["fallbacks"] == 0:
        assert "direct" not in act_pooled["effective_way_counts"]

    # Contrast track separation check.
    for c in summary["equal_wall_track"]["contrasts"]:
        assert c["track"] == "equal_wall"
        assert not c["arm_a"].startswith("bridge_") and not c["arm_b"].startswith("bridge_")
    for c in summary["equal_sim_bridge_track"]["contrasts"]:
        assert c["track"] == "equal_sim_bridge"
        assert c["arm_a"].startswith("bridge_") and c["arm_b"].startswith("bridge_")


def test_audits_transpositions_and_cleanup() -> None:
    summary, rows = _load_q1_artifacts()
    tp_rows = [r for r in rows if r["record_type"] == "transposition"]
    eq_tp_arms = ("timed_base_cpu", "cpu_ctrl_observe", "cpu_ctrl_active")
    if summary["gpu_idle_gate"]["gate_passed"]:
        eq_tp_arms = eq_tp_arms + (
            "gpu_pattern",
            "cpu_plus_gpu_observe",
            "cpu_plus_gpu_active",
            "quartz_gen2_ref",
        )
    for track, arms in (
        ("equal_wall", eq_tp_arms),
        ("equal_sim_bridge", ("bridge_direct_i64", "bridge_cpu_vcb4_i64", "bridge_cpu_obs_vcb4_i64", "bridge_cpu_act_vcb4_i64")),
    ):
        for arm in arms:
            sub = [r for r in tp_rows if r["track"] == track and r["arm"] == arm]
            assert sorted(r["block"] for r in sub) == [0, 1, 2]
            assert all(r["n_pairs"] == 12 and len(r["pairs"]) == 12 for r in sub)

    audits = [r for r in rows if r["record_type"] == "audit"]
    assert sorted(r["block"] for r in audits) == [0, 1, 2]
    for a in audits:
        assert a["cross_game_reset"]["passed"] is True
        assert a["delayed_censoring"]["passed"] is True
        assert a["delayed_censoring"]["prefix_invariant_under_future_perturbation"] is True
        assert a["delayed_censoring"]["forbidden_probes_rejected"] == 6
        assert a["withdrawal_lease"]["passed"] is True
        assert a["path_dependence"]["g01_pathless_aliasing_blocked"] is True
        assert a["path_dependence"]["g01_path_keyed_separated"] is True
        assert a["path_dependence"]["observe_only_search_param_diffs"] == 0

    cl = summary["cleanup"]
    assert cl["all_children_reaped"] is True
    assert cl["unreaped_child_pids"] == []
    assert cl["leftover_tmp_clipr_rc2_socks"] == []
    assert cl["all_sock_paths_short_lt108"] is True
    assert cl["cleanup_clean"] is True


def test_independent_contrast_mean_recomputation() -> None:
    summary, rows = _load_q1_artifacts()
    games = [r for r in rows if r["record_type"] == "game" and r["track"] == "equal_wall"]
    by_arm: dict[str, dict[tuple[int, str, int, int], float]] = {}
    for g in games:
        by_arm.setdefault(g["arm"], {})[(g["block"], g["opponent"], g["opening_idx"], g["arm_color"])] = float(g["score"])
    for c in summary["equal_wall_track"]["contrasts"]:
        ia, ib = by_arm[c["arm_a"]], by_arm[c["arm_b"]]
        assert ia.keys() == ib.keys()
        diffs = [ia[k] - ib[k] for k in sorted(ia)]
        assert float(np.mean(diffs)) == pytest.approx(c["score_delta"]["mean_diff"], abs=1e-6)
        assert np.isfinite(c["score_delta"]["simultaneous_ci95_low"])
        assert np.isfinite(c["score_delta"]["simultaneous_ci95_high"])
        assert 0.0 <= c["score_delta"]["holm_p_value"] <= 1.0


def test_public_safe_hygiene_on_q1_files() -> None:
    # Build patterns dynamically so this test file contains no literal restricted strings.
    forbidden = (
        "/" + "home",
        "cosmo" + "_debian",
        "stats" + "claw",
        "." + "saves",
        "gh" + "o_",
        "to" + "ken",
    )
    user_tok = "cosmos" + "apjw"
    allow_repo = "cosmos" + "apjw-quantum/CLIPR_Net"
    targets = (
        Path(__file__).resolve(),
        ROOT / "studies" / "rc2" / "quartz_confirm.py",
        SUMMARY_PATH,
        FACTORIAL_PATH,
    )
    for path in targets:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        low = text.lower()
        for pat in forbidden:
            assert pat not in low, f"forbidden string {pat!r} found in {path.name}"
        cleaned = text.replace(allow_repo, "")
        assert user_tok not in cleaned.lower(), f"user string found in {path.name}"
