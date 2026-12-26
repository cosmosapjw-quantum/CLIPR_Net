"""G04 tests for the research-only CPU feedback controller on QUARTZ telemetry."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from clipr_net import policies
from clipr_net.contract import ContractError
from clipr_net.quartz import QuartzServer
from clipr_net.quartz_cpu import (
    DEFAULT_AUTHORITY_MODE,
    DelayedAuditLedger,
    QuartzCpuController,
    TelemetryRecord,
    WithdrawalLeaseTracker,
    build_prefix_training_samples,
    enforce_path_safety_gate,
    load_controller_weights,
    save_controller_weights,
    train_cpu_controller,
)

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_DIR = ROOT / "production" / "evidence" / "G04"
REAL_QUARTZ = os.environ.get("QUARTZ_BIN", "")

real_quartz = pytest.mark.skipif(
    not (REAL_QUARTZ and os.path.isfile(REAL_QUARTZ)),
    reason="requires QUARTZ_BIN",
)


def _synthetic_records(n: int = 36) -> list[dict]:
    rows = []
    trajectory = (0, 1, 2, 4, 3, 6, 5)  # legal nonterminal prefixes through ply 6
    for i in range(n):
        gid = f"g{i // 6:02d}"
        ply = (i % 6) + 1
        over = (i % 9 == 0)
        rows.append(
            {
                "game_id": gid,
                "issued_tick": i,
                "ply": ply,
                "legal_count": max(1, 9 - ply),
                "root_value": round(-0.6 if over else (0.15 * ((i % 5) - 2)), 4),
                "sims_total": 16 if (i % 3 == 0) else 64,
                "early_stopped": (i % 3 == 0),
                "block0_overrun": over,
                "deadline_miss": over,
                "wall_ms": 1.0 if not over else 15.0,
                "move_path": trajectory[:ply],
                "board_key": f"b{i}",
                "requested_iters": 64,
                "chosen_move": trajectory[ply],
                "propensity": 0.5,
                "release_tick": i + (1 + (i % 3)),
                "receipt_missing": (i % 7 == 6),
                "audit_withdraw_label": 1 if over else 0,
                "audit_stop_label": 1 if (i % 3 == 0) else 0,
                "released_outcome": -1.0 if over else 1.0 if (i % 2 == 0) else -0.25,
                "audit_error_bit": 1 if over else 0,
            }
        )
    return rows


def test_lazy_torch_import_and_defaults_unchanged():
    code = (
        "import sys, clipr_net, clipr_net.quartz_cpu\n"
        "print('torch' in sys.modules, 'clipr_net.quartz_cpu' in sys.modules)\n"
    )
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(ROOT / "src")}
    done = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, env=env, check=True)
    assert done.stdout.strip() == "False True"
    code_bare = "import sys, clipr_net\nprint('torch' in sys.modules, 'clipr_net.quartz_cpu' in sys.modules)\n"
    done_bare = subprocess.run([sys.executable, "-B", "-c", code_bare], capture_output=True, text=True, env=env, check=True)
    assert done_bare.stdout.strip() == "False False"
    assert policies.DEFAULT == "direct"
    assert policies.DEFAULT_STYLE == "mlp"
    assert DEFAULT_AUTHORITY_MODE == "observe_only"


def test_causal_prefix_training_and_delayed_censoring():
    rows = _synthetic_records(36)
    cutoff = 24
    x1, y1, m1 = build_prefix_training_samples(rows, cutoff_tick=cutoff)
    assert m1["used_samples"] > 0 and m1["max_used_issued_tick"] < cutoff
    assert m1["dropped_missing_receipt"] > 0 and m1["dropped_future_or_pending"] > 0

    # Perturb every future, pending, or missing-receipt row -> exact dataset invariance.
    mutated = []
    for r in rows:
        if r["issued_tick"] >= cutoff or r["release_tick"] > cutoff or r["receipt_missing"]:
            mutated.append({**r, "released_outcome": -r["released_outcome"], "audit_withdraw_label": 1 - r["audit_withdraw_label"], "audit_error_bit": 1 - r["audit_error_bit"]})
        else:
            mutated.append(dict(r))
    x2, y2, m2 = build_prefix_training_samples(mutated, cutoff_tick=cutoff)
    assert m1["dataset_sha256"] == m2["dataset_sha256"]
    assert np.array_equal(x1, x2) and np.array_equal(y1, y2)

    # DelayedAuditLedger never releases early, missing receipts, or forbidden fields.
    ledger = DelayedAuditLedger()
    ledger.record_issued(rows[0])
    assert not ledger.read_outcome_at(0, now_tick=0)["released"]
    assert ledger.blocked_future_reads == 1
    assert ledger.read_outcome_at(0, now_tick=rows[0]["release_tick"])["released"]
    ledger.record_issued(rows[6])  # receipt_missing=True
    assert ledger.read_outcome_at(6, now_tick=99)["status"] == "missing_receipt"
    ledger.release_ready(99)
    assert all(not r.receipt_missing for r in ledger.released_history)
    with pytest.raises(ContractError, match="forbidden signal field"):
        ledger.record_issued({**rows[0], "unread_outcome": 1})
    with pytest.raises(ContractError, match="forbidden signal field"):
        ledger.record_issued({**rows[0], "sibling_reward": 0.5})
    assert ledger.blocked_forbidden_fields == 2


def test_deterministic_weights_and_roundtrip(tmp_path):
    rows = _synthetic_records(36)
    cfg1, t1, m1 = train_cpu_controller(rows, cutoff_tick=28, seed=26040901, epochs=12)
    cfg2, t2, m2 = train_cpu_controller(rows, cutoff_tick=28, seed=26040901, epochs=12)
    assert m1["weights_sha256"] == m2["weights_sha256"]
    assert m1["torch_vs_numpy_max_abs_diff"] < 1e-5
    wt = tmp_path / "ctrl.clprcpu"
    saved = save_controller_weights(wt, cfg1, t1)
    lcfg, ltens, lsha = load_controller_weights(wt)
    assert lsha == saved["weights_sha256"] == m1["weights_sha256"]
    assert lcfg == cfg1
    assert all(np.array_equal(ltens[k], t2[k]) for k in t2)


def test_authority_separation_path_gate_and_reset():
    rows = _synthetic_records(36)
    cfg, tens, _ = train_cpu_controller(rows, cutoff_tick=28, seed=26040902, epochs=16)
    ctrl = QuartzCpuController(cfg, tens, rng_seed=26040902)
    assert ctrl.mode == "observe_only"

    # Observe-only never mutates effective_way/effective_iters/adjusted_root_value.
    dec_obs = ctrl.step(rows[0], requested_way="cpu")
    assert dec_obs.effective_mode == "observe_only"
    assert not dec_obs.applied_to_search
    assert dec_obs.effective_way == "cpu" and dec_obs.effective_iters == 64

    # Same position reached via [0,4,1] vs [1,4,0] under trajectory controller.
    def _eval_seq(seq: tuple[int, ...], gid: str):
        ctrl.reset_game(gid)
        ctrl.set_mode("active")
        out = None
        for p in range(1, len(seq) + 1):
            out = ctrl.step(
                {
                    "game_id": gid,
                    "issued_tick": p - 1,
                    "ply": p,
                    "legal_count": 9 - p,
                    "root_value": 0.1 * (p - 1),
                    "sims_total": 16 if seq[p - 1] % 2 == 0 else 64,
                    "early_stopped": seq[p - 1] % 2 == 0,
                    "block0_overrun": False,
                    "deadline_miss": False,
                    "wall_ms": 1.0,
                    "move_path": seq[:p],
                    "board_key": "same_board" if p == len(seq) else f"p{p}",
                    "requested_iters": 64,
                }
            )
        return out

    da = _eval_seq((0, 4, 1), "g_a")
    db = _eval_seq((1, 4, 0), "g_b")
    score_diff = max(abs(da.withdraw_prob - db.withdraw_prob), abs(da.stop_prob - db.stop_prob))
    assert score_diff > 1e-6
    gate = enforce_path_safety_gate(
        ctrl,
        {
            "active_max_score_diff": score_diff,
            "active_max_adjusted_value_diff": 0.0,
            "active_decision_flips": 0,
            "quartz_active_eval_flips": 0,
        },
    )
    assert gate["contaminated"] and gate["effective_mode"] == "observe_only"
    with pytest.raises(ContractError, match="restricted"):
        ctrl.set_mode("active")

    # New-game reset yields bit-exact match vs fresh controller.
    c_dirty = QuartzCpuController(cfg, tens, rng_seed=26040903)
    for r in rows[:6]:
        c_dirty.step({**r, "block0_overrun": True, "wall_ms": 19.0})
    c_dirty.reset_game("fresh", reset_audit_state=True)
    c_clean = QuartzCpuController(cfg, tens, rng_seed=26040903)
    c_clean.reset_game("fresh", reset_audit_state=True)
    d1 = c_dirty.step({**rows[10], "game_id": "fresh"})
    d2 = c_clean.step({**rows[10], "game_id": "fresh"})
    assert d1.withdraw_prob == d2.withdraw_prob and d1.value_residual == d2.value_residual
    assert c_dirty.history_snapshot()["steps"] == c_clean.history_snapshot()["steps"] == 1


def test_overrun_fallback_and_withdrawal_tracker():
    rows = _synthetic_records(24)
    cfg, tens, _ = train_cpu_controller(rows, cutoff_tick=20, seed=26040904, epochs=8)
    ctrl = QuartzCpuController(cfg, tens, mode="active", cpu_budget_us=2000, max_consecutive_overruns=1, enable_memo=False)
    d_ov = ctrl.step(rows[0], simulated_overhead_us=5000.0)
    assert d_ov.bypassed and d_ov.bypass_reason == "cpu_budget_overrun"
    assert d_ov.effective_mode == "observe_only" and not d_ov.applied_to_search
    assert ctrl.authority_restricted and ctrl.mode == "observe_only"

    c2 = QuartzCpuController(cfg, tens, mode="active", cpu_budget_us=20000, enable_memo=False)
    assert c2.step(rows[0], inject_fault="raise").bypass_reason == "inference_exception"
    assert c2.step(rows[1], inject_fault="nan").bypass_reason == "non_finite_output"

    tr = WithdrawalLeaseTracker(clean_audits_to_return=3)
    assert tr.step(0, withdraw_signal=True, fault_active=False, audit_released=True)["wrongful_withdrawal"]
    assert not tr.step(1, withdraw_signal=False, fault_active=False, audit_released=True)["returned_to_active"]
    assert not tr.step(2, withdraw_signal=False, fault_active=False, audit_released=True)["returned_to_active"]
    assert tr.step(3, withdraw_signal=False, fault_active=False, audit_released=True)["returned_to_active"]
    iv = tr.latency_summary(coverage=0.95)
    assert iv["returned"] == 1 and iv["median"] == 3.0


def test_delay_zero_propensity_gate_and_game_id_regressions():
    rows = _synthetic_records(24)

    # 1) Delay-0 self-leak must be rejected both via from_mapping and direct dataclass construction.
    with pytest.raises(ContractError, match="release_tick"):
        TelemetryRecord.from_mapping({**rows[0], "release_tick": rows[0]["issued_tick"]})
    with pytest.raises(ContractError, match="release_tick"):
        TelemetryRecord(
            game_id="g0",
            issued_tick=5,
            ply=1,
            legal_count=8,
            root_value=0.0,
            sims_total=64,
            early_stopped=False,
            block0_overrun=False,
            deadline_miss=False,
            wall_ms=1.0,
            release_tick=5,
            audit_error_bit=1,
        )
    # game_end_tick must be strictly after issued_tick and <= release_tick.
    with pytest.raises(ContractError, match="game_end_tick"):
        TelemetryRecord.from_mapping({**rows[0], "game_end_tick": rows[0]["issued_tick"]})
    with pytest.raises(ContractError, match="game_end_tick"):
        TelemetryRecord.from_mapping({**rows[0], "game_end_tick": rows[0]["issued_tick"] + 4, "release_tick": rows[0]["issued_tick"] + 2})

    # Flipping a row's own audit_error_bit must never shift its own feat[11].
    flip_rows = [dict(r) for r in rows]
    flip_rows[0]["audit_error_bit"] = 1 - int(flip_rows[0]["audit_error_bit"])
    x_a, _, _ = build_prefix_training_samples(rows, cutoff_tick=20)
    x_b, _, _ = build_prefix_training_samples(flip_rows, cutoff_tick=20)
    assert float(x_a[0, 11]) == float(x_b[0, 11])

    # 2) DelayedAuditLedger.release_ready must enforce propensity positivity and real chosen_move.
    ledger_prop = DelayedAuditLedger(min_propensity=0.20)
    ledger_prop.record_issued({**rows[0], "propensity": 0.01, "receipt_missing": False, "audit_error_bit": 1, "chosen_move": 3})
    with pytest.raises(ContractError, match="propensity"):
        ledger_prop.release_ready(10)
    assert ledger_prop.released_history == []
    assert ledger_prop.audit_err_ema == 0.0

    ledger_cm = DelayedAuditLedger(min_propensity=0.20)
    ledger_cm.record_issued({**rows[0], "propensity": 0.25, "receipt_missing": False, "audit_error_bit": 1, "chosen_move": None})
    with pytest.raises(ContractError, match="chosen_move"):
        ledger_cm.release_ready(10)
    assert ledger_cm.released_history == []

    # Valid chosen_move and propensity >= min_propensity release cleanly.
    ledger_ok = DelayedAuditLedger(min_propensity=0.20)
    ledger_ok.record_issued({**rows[0], "propensity": 0.25, "receipt_missing": False, "audit_error_bit": 1, "chosen_move": 5})
    rel_ok = ledger_ok.release_ready(10)
    assert len(rel_ok) == 1 and rel_ok[0].chosen_move == 5 and rel_ok[0].propensity == 0.25

    # 3) enforce_path_safety_gate must fail closed on missing keys, NaN, Inf, negatives, bools, and non-mappings.
    cfg, tens, _ = train_cpu_controller(rows, cutoff_tick=20, seed=26040905, epochs=6)
    clean_audit = {
        "active_max_score_diff": 0.0,
        "active_max_adjusted_value_diff": 0.0,
        "active_decision_flips": 0,
        "quartz_active_eval_flips": 0,
    }
    c_clean = QuartzCpuController(cfg, tens, mode="active")
    assert enforce_path_safety_gate(c_clean, clean_audit)["contaminated"] is False
    assert c_clean.mode == "active" and not c_clean.authority_restricted

    bad_audits = [
        {},
        {**clean_audit, "active_max_score_diff": float("nan")},
        {**clean_audit, "active_max_adjusted_value_diff": float("inf")},
        {**clean_audit, "active_max_score_diff": -0.01},
        {**clean_audit, "active_decision_flips": True},
        {**clean_audit, "quartz_active_eval_flips": -1},
        {k: v for k, v in clean_audit.items() if k != "quartz_active_eval_flips"},
        None,
    ]
    for bad in bad_audits:
        c_bad = QuartzCpuController(cfg, tens, mode="active")
        gate = enforce_path_safety_gate(c_bad, bad)  # type: ignore[arg-type]
        assert gate["contaminated"] is True
        assert gate["effective_mode"] == "observe_only"
        assert c_bad.mode == "observe_only" and c_bad.authority_restricted

    # 4) read_outcome_at must never collide across games sharing issued_tick.
    col = DelayedAuditLedger()
    col.record_issued({**rows[0], "game_id": "gA", "issued_tick": 0, "release_tick": 2, "receipt_missing": False, "audit_error_bit": 1, "released_outcome": 1.0})
    col.record_issued({**rows[0], "game_id": "gB", "issued_tick": 0, "release_tick": 2, "receipt_missing": False, "audit_error_bit": 0, "released_outcome": -1.0})
    with pytest.raises(ContractError, match="ambiguous issued_tick"):
        col.read_outcome_at(0, now_tick=5)
    with pytest.raises(ContractError, match="duplicate telemetry key"):
        col.record_issued({**rows[0], "game_id": "gA", "issued_tick": 0, "release_tick": 2, "receipt_missing": False, "audit_error_bit": 0})
    ra = col.read_outcome_at(0, now_tick=5, game_id="gA")
    rb = col.read_outcome_at(0, now_tick=5, game_id="gB")
    assert ra["released"] and ra["game_id"] == "gA" and ra["audit_error_bit"] == 1 and ra["released_outcome"] == 1.0
    assert rb["released"] and rb["game_id"] == "gB" and rb["audit_error_bit"] == 0 and rb["released_outcome"] == -1.0


@real_quartz
def test_real_quartz_terminal_release_after_game_end(tmp_path):
    study_dir = ROOT / "studies" / "games"
    if str(study_dir) not in sys.path:
        sys.path.insert(0, str(study_dir))
    import quartz_cpu as g04_study

    with QuartzServer(REAL_QUARTZ, cwd=str(tmp_path), timeout=10.0) as server:
        records, _, total_ticks = g04_study._collect_quartz_games(server, n_games=12, seed=26040911, iters=32)
    cutoff = int(total_ticks * 0.70)
    assert records
    for r in records:
        assert r["issued_tick"] < r["game_end_tick"] < r["release_tick"]
        TelemetryRecord.from_mapping(r)
    unfinished_gids = {r["game_id"] for r in records if r["game_end_tick"] > cutoff}
    assert all(r["release_tick"] > cutoff for r in records if r["game_id"] in unfinished_gids)

    # Perturbing terminal outcomes of game g000 must leave feat[11] of every ply in g000 unchanged.
    mut = [dict(r) for r in records]
    for r in mut:
        if r["game_id"] == "g000":
            r["audit_error_bit"] = 1 - int(r["audit_error_bit"])
            r["released_outcome"] = -float(r["released_outcome"])
    x1, _, m1 = build_prefix_training_samples(records, cutoff_tick=total_ticks + 10)
    x2, _, m2 = build_prefix_training_samples(mut, cutoff_tick=total_ticks + 10)
    g000_len = sum(1 for r in records if r["game_id"] == "g000" and not r["receipt_missing"])
    assert g000_len > 0 and m1["used_samples"] == m2["used_samples"]
    assert np.array_equal(x1[:g000_len, 11], x2[:g000_len, 11])


@real_quartz
def test_real_quartz_cpu_telemetry_contract(tmp_path):
    with QuartzServer(REAL_QUARTZ, cwd=str(tmp_path), timeout=10.0) as server:
        server.configure("tictactoe", clear_cache=True)
        resp = server.move("tictactoe", way="cpu", moves=[0, 4, 8], iters=64, seed=26040910)
        assert resp["controller_mode"] == "quartz_prod"
        assert resp["evaluator_loaded"] is False
        rec = TelemetryRecord.from_mapping(
            {
                "game_id": "live0",
                "issued_tick": 0,
                "ply": 3,
                "legal_count": int(resp["next_legal_count"]) + 1,
                "root_value": float(resp["root_value"]),
                "sims_total": int(resp["sims_total"]),
                "early_stopped": bool(resp["early_stopped"]),
                "block0_overrun": bool(resp["block0_overrun"]),
                "deadline_miss": bool(resp["deadline_miss"]),
                "wall_ms": float(resp["wall_ms"]),
                "move_path": (0, 4, 8),
                "chosen_move": int(resp["move"]),
            }
        )
        assert rec.ply == 3


def test_evidence_compact_and_public_safe():
    ctrl_path = EVIDENCE_DIR / "controller.json"
    trace_path = EVIDENCE_DIR / "cpu_trace.json"
    if not (ctrl_path.is_file() and trace_path.is_file()):
        pytest.skip("G04 evidence not generated yet")
    total_bytes = ctrl_path.stat().st_size + trace_path.stat().st_size
    assert total_bytes < 500 * 1024
    ctrl = json.loads(ctrl_path.read_text(encoding="utf-8"))
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    assert ctrl["defaults"] == {"policy": "direct", "style": "mlp"}
    assert ctrl["authority_policy"]["declared_default_mode"] == "observe_only"
    assert ctrl["authority_policy"]["active_authority_promoted"] is False
    assert trace["new_game_reset"]["passed"] is True
    assert trace["delayed_censoring"]["passed"] is True
    assert trace["cpu_budget_overrun"]["passed"] is True

    forbidden = re.compile(
        r"(/home|cosmosapjw|cosmo_debian|statsclaw|\.saves|gho_|\btoken\b|DAG-|wf_|\bagent\b|\bworkflow\b)",
        re.IGNORECASE,
    )
    for path in (
        ctrl_path,
        trace_path,
        ROOT / "src" / "clipr_net" / "quartz_cpu.py",
        ROOT / "studies" / "games" / "quartz_cpu.py",
        Path(__file__),
    ):
        text = path.read_text(encoding="utf-8")
        # Exclude the regex pattern line itself when scanning this test file.
        if path == Path(__file__):
            text = "\n".join(ln for ln in text.splitlines() if "forbidden = re.compile" not in ln and "(/home|" not in ln)
        assert not forbidden.search(text), f"public-safe violation in {path.name}"
