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
                "move_path": tuple((i + k) % 9 for k in range(ply)),
                "board_key": f"b{i}",
                "requested_iters": 64,
                "chosen_move": i % 9,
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
        {"active_max_score_diff": score_diff, "active_max_adjusted_value_diff": 0.0, "active_decision_flips": 0},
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
