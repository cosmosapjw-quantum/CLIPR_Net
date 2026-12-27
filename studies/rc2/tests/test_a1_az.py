"""Tests for RC2 A1 general-game self-play confirmation suite."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from clipr_net import policies
from studies.games.az_general import (
    EQ_WALL_MOVE_CAP_S,
    EVAL_NON_DIAG_NAMES,
    WALL_TOLERANCE,
    WallBudget,
    calibration_metrics,
    make_game,
)
from studies.rc2.az_confirm import (
    COST_CURVE_ONLY_MODE,
    CUDA_DEFERRED_STATUS,
    DEFAULT_ARENA_PATH,
    DEFAULT_SUMMARY_PATH,
    DIAG_GAME_NAME,
    HELD_OUT_GAMES,
    IN_DIST_GAMES,
    MATCHED_MODE,
    NODE_ID,
    OPPONENTS,
    _cluster_bootstrap_and_tests,
    heuristic_ab_iterative_action,
    load_a1_lock,
    make_openings_for_seed,
)
from studies.rc2.budget_meter import (
    INVALID_SUPERIORITY_STATUS,
    REPO_ROOT,
    SECTION5_PHASES,
    TotalComputeLedger,
    sha256_file,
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


def test_lock_and_defaults() -> None:
    lock = load_a1_lock()
    assert len(lock["cpu_train_seeds"]) == 6
    assert len(lock["cpu_eval_seeds"]) == 6
    assert len(lock["cuda_train_seeds"]) == 4
    assert len(lock["cuda_eval_seeds"]) == 4
    assert len(lock["opening_sample_seeds"]) == len(EVAL_NON_DIAG_NAMES)
    assert lock["bootstrap_resamples"] == 4000
    assert math.isclose(lock["delta_min_score_rate"], 0.05)
    assert DIAG_GAME_NAME not in EVAL_NON_DIAG_NAMES
    assert set(IN_DIST_GAMES) | set(HELD_OUT_GAMES) == set(EVAL_NON_DIAG_NAMES)
    assert set(IN_DIST_GAMES).isdisjoint(set(HELD_OUT_GAMES))
    assert policies.DEFAULT == "direct"
    assert policies.DEFAULT_STYLE == "mlp"


def test_wall_budget_completed_pairs_only() -> None:
    wb = WallBudget(train_s=10.0, horizon=20)
    c0 = wb.cap()
    assert math.isclose(c0, (10.0 / 20.0 + 4.0 * EQ_WALL_MOVE_CAP_S) / 4.0)
    wb.charge(
        {
            "contender_moves": 6,
            "opponent_moves": 10,
            "contender_wall_s": 0.05,
            "opponent_wall_s": 0.50,
        }
    )
    c1 = wb.cap()
    expected = ((10.0 + 0.05 - 0.50) / 18.0 + (6.0 / 2.0) * EQ_WALL_MOVE_CAP_S) / (10.0 / 2.0)
    assert math.isclose(c1, expected, rel_tol=1e-12)
    # Fill remaining horizon badly out-of-band and ensure cost_curve_only flag.
    for _ in range(9):
        wb.charge(
            {
                "contender_moves": 4,
                "opponent_moves": 4,
                "contender_wall_s": 0.04,
                "opponent_wall_s": 0.10,
            }
        )
    s = wb.summary()
    assert not s["matched_time"]
    assert s["reporting_mode"] == "cost_curve_only"
    assert s["promotion_allowed"] is False
    with pytest.raises(ValueError):
        wb.cap()


def test_heuristic_ab_iterative_legal_and_tactical() -> None:
    # Immediate win detection on 4x4 MNK.
    g4 = make_game("mnk_4x4_3")
    st = (1, 1, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    act, depth, exact = heuristic_ab_iterative_action(g4, st, seconds=0.05)
    assert act == 2
    assert depth == 1
    assert exact is True

    # Exact solve early exit on ring_6 within budget (no artificial sleeping).
    gr6 = make_game("ring_6")
    a6, d6, ex6 = heuristic_ab_iterative_action(gr6, gr6.initial(), seconds=0.10)
    assert bool(gr6.legal(gr6.initial())[a6])
    assert d6 >= 6
    assert ex6 is True

    # Deadline enforcement on mnk_5x5_4.
    g5 = make_game("mnk_5x5_4")
    a5, d5, _ = heuristic_ab_iterative_action(g5, g5.initial(), seconds=0.03)
    assert bool(g5.legal(g5.initial())[a5])
    assert d5 >= 1


def test_make_openings_paired_deterministic() -> None:
    g = make_game("mnk_4x4_3_blocked")
    o1 = make_openings_for_seed("mnk_4x4_3_blocked", g, 44064004, 44061001, 6)
    o2 = make_openings_for_seed("mnk_4x4_3_blocked", g, 44064004, 44061001, 6)
    o3 = make_openings_for_seed("mnk_4x4_3_blocked", g, 44064004, 44061002, 6)
    assert o1 == o2
    assert len(o1) == 6
    assert o1[0] == g.initial()
    assert o1 != o3


def test_cluster_bootstrap_and_holm() -> None:
    res = _cluster_bootstrap_and_tests(
        {
            "strong": [0.70, 0.72, 0.68, 0.75, 0.71, 0.69],
            "weak": [0.45, 0.48, 0.50, 0.46, 0.49, 0.47],
        },
        null_value=0.5,
        delta_min=0.05,
        bootstrap_seed=44069999,
        n_resamples=1000,
        alpha=0.05,
    )
    assert res["strong"]["beats_delta_min_boot_sim"] is True
    assert res["strong"]["beats_delta_min_t_sim"] is True
    assert res["weak"]["beats_delta_min_boot_sim"] is False
    assert res["weak"]["beats_delta_min_t_sim"] is False
    assert res["strong"]["p_holm_bonferroni"] >= res["strong"]["p_two_sided_vs_null"]
    assert res["weak"]["p_holm_bonferroni"] >= res["weak"]["p_two_sided_vs_null"]


def test_calibration_metrics_bounds() -> None:
    cal = calibration_metrics([1.0, -1.0, 0.0], [1.0, -1.0, 0.0])
    assert math.isclose(cal["brier"], 0.0)
    assert math.isclose(cal["ece"], 0.0)
    assert math.isclose(cal["brier_skill"], 1.0)


def test_ledger_summary_contract_keys() -> None:
    ledger = TotalComputeLedger(device="cpu", mandatory_phases=SECTION5_PHASES)
    ledger.start()
    for pname in SECTION5_PHASES:
        with ledger.phase(pname, rows=0, work_units=0):
            pass
    ledger.stop()
    s = ledger.summary()
    for key in (
        "eligible_for_superiority",
        "status",
        "unaccounted_gap_ms",
        "reasons",
        "missing_phases",
        "wall_union_ms",
        "phases",
    ):
        assert key in s
    assert s["missing_phases"] == []
    assert s["eligible_for_superiority"] is True


def test_code_public_safe_hygiene() -> None:
    for rel in ("studies/rc2/az_confirm.py", "studies/rc2/tests/test_a1_az.py"):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert _hygiene_hits(text) == [], rel


def test_evidence_artifacts_replay_and_invariants() -> None:
    if not DEFAULT_SUMMARY_PATH.exists() or not DEFAULT_ARENA_PATH.exists():
        pytest.skip("A1 validation evidence not yet generated")

    summary_raw = DEFAULT_SUMMARY_PATH.read_text(encoding="utf-8")
    arena_raw = DEFAULT_ARENA_PATH.read_text(encoding="utf-8")
    assert _hygiene_hits(summary_raw) == []
    assert _hygiene_hits(arena_raw) == []

    summary = json.loads(summary_raw)
    assert summary["node"] == NODE_ID
    assert summary["publication"] == "held_before_tag"
    assert summary["default_promotion_allowed"] is False
    assert summary["arena_jsonl_bytes"] == DEFAULT_ARENA_PATH.stat().st_size
    assert summary["arena_jsonl_bytes"] < 5 * 1024 * 1024
    assert summary["arena_jsonl_sha256"] == sha256_file(DEFAULT_ARENA_PATH)

    gate = summary["gpu_idle_gate"]
    assert len(gate["checks"]) == 2
    if not gate["gate_passed"]:
        assert summary["cuda_slice_status"] == CUDA_DEFERRED_STATUS
        assert summary["cuda_slice"] is None
    else:
        assert summary["cuda_slice_status"] == "completed"
        assert summary["cuda_slice"]["n_train_seeds"] == 4

    cpu = summary["cpu_slice"]
    assert cpu["n_train_seeds"] == 6
    assert cpu["all_14_section5_phases_covered"] is True
    assert cpu["all_train_ledgers_valid"] is True
    assert cpu["all_eval_ledgers_valid"] is True

    slices_to_check = [cpu]
    if summary["cuda_slice"] is not None:
        cuda = summary["cuda_slice"]
        assert cuda["all_14_section5_phases_covered"] is True
        assert cuda["all_train_ledgers_valid"] is True
        assert cuda["all_eval_ledgers_valid"] is True
        slices_to_check.append(cuda)

    for sl in slices_to_check:
        for sr in sl["per_seed"]:
            assert sr["train_ledger_missing_phases"] == []
            assert sr["train_ledger_valid"] is True
            assert sr["train_ledger_reasons"] == []
            u_ms = sr["train_ledger_union_wall_ms"]
            g_ms = sr["train_ledger_unaccounted_gap_ms"]
            assert g_ms <= 10.0
            assert abs(sr["train_wall_s"] * 1000.0 - (u_ms + g_ms)) < 5.0
        assert sl["contract_audit"]["selfplay_contract_violations"] == 0
        assert DIAG_GAME_NAME not in sl["equal_wall_time_summary"]["uniform_puct"]["per_game"]
        assert DIAG_GAME_NAME not in sl["equal_wall_time_summary"]["heuristic_ab"]["per_game"]
        assert DIAG_GAME_NAME not in sl["fixed_sims32_diagnostic"]["uniform_puct"]["per_game"]
        assert sl["diagnostic_3x3_excluded"]["included_in_transfer_metrics"] is False
        for opp in OPPONENTS:
            tg = sl["timing_gates"][opp]
            for sr in sl["per_seed"]:
                w = sr["wall_opponents"][opp]
                ratio = w["az_total_wall_s"] / w["base_total_wall_s"]
                assert math.isclose(ratio, w["actual_time_ratio"], rel_tol=1e-5, abs_tol=1e-5)
                in_band = (1.0 - WALL_TOLERANCE) <= ratio <= (1.0 + WALL_TOLERANCE)
                if in_band:
                    assert w["reporting_mode"] == MATCHED_MODE
                else:
                    assert w["reporting_mode"] == COST_CURVE_ONLY_MODE
                    assert w["timing_status"] == INVALID_SUPERIORITY_STATUS
            if not tg["all_seeds_in_095_105_band"]:
                assert tg["slice_reporting_mode"] == COST_CURVE_ONLY_MODE
    assert len(SECTION5_PHASES) == 14

    # Replay 100% of self-play and arena games from arena.jsonl!
    games_cache = {name: make_game(name) for name in (*EVAL_NON_DIAG_NAMES, DIAG_GAME_NAME)}
    lines = [json.loads(line) for line in arena_raw.splitlines() if line.strip()]
    assert lines[0]["record_type"] == "meta"
    assert len(lines) == summary["arena_record_counts"]["total_lines"]

    seen_pair_openings: dict[tuple[str, str, int, str, str, int], list[tuple[bool, tuple[int, ...]]]] = {}
    replayed_sp = 0
    replayed_arena = 0

    for rec in lines[1:]:
        rt = rec["record_type"]
        game = games_cache[rec["game"]]
        if rt == "selfplay_game":
            state = game.initial()
            for a in rec["moves"]:
                assert bool(game.legal(state)[a])
                state = game.play(state, a)
            out = game.outcome(state)
            assert out is not None
            first_result = float(out) if len(rec["moves"]) % 2 == 0 else -float(out)
            assert math.isclose(first_result, rec["first_result"])
            replayed_sp += 1
        elif rt == "arena_game":
            opening = tuple(rec["opening"])
            state = opening
            for a in rec["moves"]:
                assert bool(game.legal(state)[a])
                state = game.play(state, a)
            out = game.outcome(state)
            assert out is not None
            mover_first = float(out) if len(rec["moves"]) % 2 == 0 else -float(out)
            score_c = mover_first if rec["contender_first"] else -mover_first
            assert math.isclose(score_c, rec["score_contender"])
            if rec["game"] == DIAG_GAME_NAME:
                assert rec["diagnostic_only"] is True
                assert rec["split"] == "diagnostic_only"
            else:
                assert rec["diagnostic_only"] is False
            key = (rec.get("device", "cpu"), rec["phase"], rec["seed"], rec["opponent"], rec["game"], rec["pair_idx"])
            seen_pair_openings.setdefault(key, []).append((rec["contender_first"], opening))
            replayed_arena += 1
        else:
            raise AssertionError(f"unexpected record_type: {rt}")

    assert replayed_sp == summary["arena_record_counts"]["selfplay_game"]
    assert replayed_arena == (
        summary["arena_record_counts"]["arena_game_non_diag"]
        + summary["arena_record_counts"]["arena_game_diag_excluded"]
    )
    # Every paired matchup must have identical opening and both alternating colors.
    for key, entries in seen_pair_openings.items():
        assert len(entries) == 2, key
        assert {e[0] for e in entries} == {True, False}, key
        assert entries[0][1] == entries[1][1], key
