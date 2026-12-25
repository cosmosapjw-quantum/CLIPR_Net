"""Unit and evidence verification tests for J04 lease, persistence, and latency bounds."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import binom

from clipr_net import policies
from clipr_net import reentry as re_
from clipr_net.contract import ContractError
from clipr_net.decision import CUBE, action
from clipr_net.gate import MismatchMonitor
from clipr_net.policies import Bank, Policy
from clipr_net.reentry import GuardReentry
from studies.joint import lease as j04

REPO_ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_DIR = REPO_ROOT / "production" / "evidence" / "J04"
DESIGN = {
    "tau": 0.10,
    "lam": 0.4,
    "window": 32,
    "alarm": 7,
    "alpha_f": 0.05,
    "spending_seq": "double_index",
    "q": 0.10,
    "u": 0.05,
    "back_off": False,
    "rho_0": 0,
}


def _sample_family_and_k2():
    fid, _ = re_.compute_family_id("clipr-test", "sixbit-two-arm", DESIGN)
    kappa, spec = re_.compute_k2_key((0, 2, 5), "mux3", {"role": "selector", "sign": 1}, "recon-v1")
    return fid, kappa, spec


def test_clean_audit_149_150_exact_boundary():
    mon = MismatchMonitor(0.10, 0.05, lam=0.4, window=32, alarm=7)
    sm = re_.LeaseStateMachine(tolerance=0.10, lam=0.4, window=32, alarm=7, initial_alpha=0.05)
    assert sm.begin_epoch(tick=0, n_star_e=150, alpha_e=0.05, pilot_p0=0.0)["started"] is True
    for i in range(1, 150):
        assert mon.add(False) == "probation"
        assert sm.observe_audit(False, tick=i) == "probation"
    assert mon.upper() == pytest.approx(0.1002639643, abs=1e-10)
    assert mon.upper() > 0.10
    assert sm.upper() == pytest.approx(mon.upper(), abs=1e-15)
    assert sm.y_stat == 149 and not sm.licensed

    assert mon.add(False) == "licensed"
    assert sm.observe_audit(False, tick=150) == "licensed"
    assert mon.upper() == pytest.approx(0.0999288712, abs=1e-10)
    assert mon.upper() <= 0.10
    assert sm.upper() == pytest.approx(mon.upper(), abs=1e-15)
    assert sm.y_stat == 150 and sm.licensed

    # Exact integer equivalence with MismatchMonitor on mixed sequences.
    rng = np.random.default_rng(2026122504)
    for _ in range(12):
        m2 = MismatchMonitor(0.10, 0.05, lam=0.4, window=32, alarm=7)
        s2 = re_.LeaseStateMachine(tolerance=0.10, lam=0.4, window=32, alarm=7, initial_alpha=0.05)
        s2.begin_epoch(tick=0, n_star_e=150, alpha_e=0.05, pilot_p0=0.0)
        for t in range(1, 400):
            mm = bool(rng.random() < 0.03)
            st_m = m2.add(mm)
            st_s = s2.observe_audit(mm, tick=t)
            assert st_m == st_s
            if st_m == "withdrawn":
                break


@pytest.mark.parametrize(
    ("alpha_e", "n_star"),
    [
        (0.05, 150),
        (re_.global_index_alpha(0.05, 1), 185),
        (re_.double_index_alpha(0.05, 1, 1), 220),
        (re_.double_index_alpha(0.02, 1, 1), 265),
        (re_.double_index_alpha(0.05, 1, 2), 275),
    ],
)
def test_zero_pre_qualification_transitions(alpha_e, n_star):
    assert re_.n_star_for_alpha(alpha_e) == n_star
    sm = re_.LeaseStateMachine(tolerance=0.10, lam=0.4, window=32, alarm=7, initial_alpha=alpha_e)
    sm.begin_epoch(tick=0, n_star_e=n_star, alpha_e=alpha_e, pilot_p0=0.0, is_reactivation=True)
    for t in range(1, n_star):
        assert sm.observe_audit(False, tick=t) == "reauditing"
        assert not sm.licensed
    assert sm.observe_audit(False, tick=n_star) == "licensed"

    # Build slack above n_star so only the 7-in-32 rolling alarm triggers withdrawal.
    for extra in range(1, 160):
        assert sm.observe_audit(False, tick=n_star + extra) == "licensed"
    for k in range(6):
        assert sm.observe_audit(True, tick=n_star + 160 + k) == "licensed"
    assert sm.observe_audit(True, tick=n_star + 166) == "withdrawn"
    assert sm.is_withdrawn and sm.transitions[-1]["reason"] == "alarm"
    with pytest.raises(ContractError):
        sm.observe_audit(False, tick=n_star + 200)


def test_zero_ordinary_paid_calls_while_withdrawn(monkeypatch):
    sm = re_.LeaseStateMachine()
    assert sm.is_withdrawn and not sm.ordinary_paid_allowed
    with pytest.raises(ContractError, match="D1: ordinary paid calls are forbidden"):
        sm.ordinary_decision(tick=0, paid=True)
    assert sm.ordinary_decision(tick=0, paid=False) == "direct"

    sm.begin_epoch(tick=1, n_star_e=150, alpha_e=0.05, pilot_p0=0.0, is_reactivation=True)
    assert sm.is_withdrawn
    with pytest.raises(ContractError, match="D1: ordinary paid calls are forbidden"):
        sm.ordinary_decision(tick=2, paid=True)
    assert sm.ordinary_decision(tick=2, paid=False) == "direct"
    assert sm.counters["ordinary_paid_calls_while_withdrawn"] == 0

    # Confirm legacy GuardReentry keeps Bank.apply asleep while withdrawn.
    monkeypatch.setattr(Bank, "apply", lambda *args: pytest.fail("ordinary bank called while withdrawn"))
    p = Policy("guard")
    scores = np.full((4, 64), 0.2)
    x = np.tile(CUBE, (4, 2))
    p.previous = (action(scores), np.ones(64, dtype=int))
    p.table(scores, x, np.zeros_like(x), 1)
    assert p.withdrawn
    audit = GuardReentry(p, seed=11)
    audit.begin(now=1, start=2, size=8, delay=1, cost=0.01, audit_cost=0.02)
    for i in range(8):
        tk = audit.issue(2 + i, 0, 1)
        audit.observe(tk, 3 + i, int(tk.action == tk.direct))
    assert audit.finish()["reset"] is False and p.withdrawn


def test_p_pipe_n_star_kkt_and_elond_clamp():
    assert re_.n_star_for_alpha(0.05) == 150
    expected_double = {
        (1, 1): 220,
        (1, 2): 275,
        (2, 1): 275,
        (2, 2): 329,
        (1, 10): 420,
        (10, 10): 620,
        (100, 100): 1072,
    }
    for (j, e), target in expected_double.items():
        assert re_.n_star_for_alpha(re_.double_index_alpha(0.05, j, e)) == target
    expected_global = {1: 185, 2: 240, 10: 385, 100: 611, 1000: 841}
    for m, target in expected_global.items():
        assert re_.n_star_for_alpha(re_.global_index_alpha(0.05, m)) == target
    assert re_.n_star_for_alpha(re_.double_index_alpha(0.02, 1, 1)) == 265

    pipe = re_.PipeAlphaBudget(0.05)
    alloc = re_.kkt_stage_allocation(0.05, {"J03": 3.0, "J04": 2.0})
    assert sum(alloc.values()) == pytest.approx(0.05, abs=1e-15)
    pipe.reserve("J03", alloc["J03"])
    pipe.reserve("J04", alloc["J04"])
    with pytest.raises(ContractError, match="exceeded"):
        pipe.reserve("J05", 0.001)

    with pytest.raises(ContractError, match="min_theta >= 20.0"):
        re_.ELondTracker(0.05, min_theta=10.0)
    tracker = re_.ELondTracker(0.05, min_theta=20.0)
    for e in range(1, 6):
        rec = tracker.begin_epoch(1, e, gamma_je=0.2)
        assert rec["theta"] >= 20.0 and rec["n_star"] >= 150
        tracker.close_epoch(1, e, discovered=True)
    assert tracker.discoveries == 5


def test_k2_key_and_family_id_reject_generator_truth():
    fid, kappa, spec = _sample_family_and_k2()
    assert len(fid) == 64 and len(kappa) == 64
    with pytest.raises(ContractError, match="forbidden generator-truth"):
        re_.compute_k2_key((0, 1), "xor2", {"p1": 0.5}, "recon-v1")
    with pytest.raises(ContractError, match="forbidden generator-truth"):
        re_.compute_family_id("s", "t", dict(DESIGN, true_mask=[1, 2]))
    with pytest.raises(ContractError, match="duplicates"):
        re_.compute_k2_key((1, 1), "xor2", "pos", "recon-v1")
    with pytest.raises(ContractError, match="missing required"):
        re_.compute_family_id("s", "t", {"tau": 0.1})


def test_persistent_error_budget_f1_to_f7(tmp_path):
    fid, kappa, spec = _sample_family_and_k2()

    # F1: crash right after begin before first coin -> alpha NOT refunded, no epoch reuse.
    p1 = tmp_path / "f1.json"
    with re_.PersistentErrorBudget(p1, family_id=fid, alpha_f=0.05) as b:
        j = b.register(kappa, spec, now=0)
        b.begin(kappa, 1, seed_commit="sc-1", start=1, q=0.1, n_star_e=220, now=1)
        spent = b.alpha_spent
        assert spent == pytest.approx(0.05 / 4.0)
        with pytest.raises(ContractError, match="cannot lower criterion"):
            b.begin(kappa, 2, seed_commit="sc-low", start=10, q=0.1, n_star_e=150, now=2)
    with re_.PersistentErrorBudget.open(p1, family_id=fid) as br:
        with pytest.raises(ContractError, match="duplicate epoch"):
            br.begin(kappa, 1, seed_commit="sc-dup-e", start=10, q=0.1, n_star_e=220, now=10)
        br.abort_epoch(kappa, j, 1, "crash_f1", now=11)
        assert br.alpha_spent == pytest.approx(spent)

    # F2: crash mid-audit -> resume works, duplicate issue refused.
    p2 = tmp_path / "f2.json"
    with re_.PersistentErrorBudget(p2, family_id=fid, alpha_f=0.05) as b:
        j = b.register(kappa, spec, now=0)
        b.begin(kappa, 1, seed_commit="sc-2", start=1, q=0.1, n_star_e=220, now=1)
        b.audit(kappa, j, 1, issue=0, coin=1, due=8, now=2)
    with re_.PersistentErrorBudget.open(p2, family_id=fid) as br:
        with pytest.raises(ContractError, match="duplicate audit issue"):
            br.audit(kappa, j, 1, issue=0, coin=1, due=8, now=3)
        br.bit(kappa, j, 1, issue=0, value=0, now=8)
        br.close_epoch(kappa, j, 1, "ok", now=9)

    # F3: concurrent second writer lock and stale generation CAS both refused.
    p3 = tmp_path / "f3.json"
    with re_.PersistentErrorBudget(p3, family_id=fid, alpha_f=0.05) as b:
        b.register(kappa, spec, now=0)
        with pytest.raises(ContractError, match="F3: single-writer lock"):
            re_.PersistentErrorBudget.open(p3, family_id=fid, lock=True)
    with pytest.raises(ContractError, match="F3: stale or forked generation"):
        re_.PersistentErrorBudget.open(p3, family_id=fid, expected_generation=0, lock=True)

    # F4: corrupt/truncated snapshot, truncated WAL, flipped byte, missing WAL -> fail closed.
    p4 = tmp_path / "f4.json"
    with re_.PersistentErrorBudget(p4, family_id=fid, alpha_f=0.05) as b:
        b.register(kappa, spec, now=0)
        b.begin(kappa, 1, seed_commit="sc-4", start=1, q=0.1, n_star_e=220, now=1)
    wal4 = p4.with_name(p4.name + ".wal")
    orig_snap = p4.read_text(encoding="utf-8")
    orig_wal = wal4.read_text(encoding="utf-8")

    # Truncated WAL
    wal4.write_text(orig_wal[:-10], encoding="utf-8")
    bud, info = re_.PersistentErrorBudget.load_or_fail_withdrawn(p4, family_id=fid)
    assert bud is None and info["withdrawn"] is True

    # Flipped byte in WAL
    wal4.write_text(orig_wal.replace("sc-4", "sc-X", 1), encoding="utf-8")
    bud, info = re_.PersistentErrorBudget.load_or_fail_withdrawn(p4, family_id=fid)
    assert bud is None and info["withdrawn"] is True

    # Dropped first WAL line
    wal4.write_text(orig_wal.splitlines(True)[1], encoding="utf-8")
    bud, info = re_.PersistentErrorBudget.load_or_fail_withdrawn(p4, family_id=fid)
    assert bud is None and info["withdrawn"] is True

    # Missing WAL
    wal4.unlink()
    bud, info = re_.PersistentErrorBudget.load_or_fail_withdrawn(p4, family_id=fid)
    assert bud is None and info["withdrawn"] is True

    # Corrupt/truncated JSON snapshot
    wal4.write_text(orig_wal, encoding="utf-8")
    p4.write_text(orig_snap[:20], encoding="utf-8")
    bud, info = re_.PersistentErrorBudget.load_or_fail_withdrawn(p4, family_id=fid)
    assert bud is None and info["withdrawn"] is True

    # Restored state loads cleanly
    p4.write_text(orig_snap, encoding="utf-8")
    with re_.PersistentErrorBudget.open(p4, family_id=fid) as br:
        assert br.generation == 2

    # F5: replayed seed_commit refused on restart.
    p5 = tmp_path / "f5.json"
    with re_.PersistentErrorBudget(p5, family_id=fid, alpha_f=0.05) as b:
        j = b.register(kappa, spec, now=0)
        b.begin(kappa, 1, seed_commit="sc-replay", start=1, q=0.1, n_star_e=220, now=1)
        b.abort_epoch(kappa, j, 1, "end", now=2)
    with re_.PersistentErrorBudget.open(p5, family_id=fid) as br:
        with pytest.raises(ContractError, match="F5: duplicate seed_commit"):
            br.begin(kappa, 2, seed_commit="sc-replay", start=10, q=0.1, n_star_e=275, now=10)

    # F6: clock rollback refused.
    p6 = tmp_path / "f6.json"
    with re_.PersistentErrorBudget(p6, family_id=fid, alpha_f=0.05) as b:
        b.register(kappa, spec, now=50)
        with pytest.raises(ContractError, match="F6: clock rollback"):
            b.begin(kappa, 1, seed_commit="sc-6", start=10, q=0.1, n_star_e=220, now=49)

    # F7: K2 collision / mismatched hash refused.
    p7 = tmp_path / "f7.json"
    with re_.PersistentErrorBudget(p7, family_id=fid, alpha_f=0.05) as b:
        b.register(kappa, spec, now=0)
        with pytest.raises(ContractError, match="F7:"):
            b.register(kappa, dict(spec, grammar_func_id="other"), now=1)


def test_l_lo_robustness_and_pilot_p0_gate():
    l95 = re_.l95_c_le(0.10, 150)
    assert l95 == 1696
    assert float(binom.sf(149, 1695, 0.10)) < 0.95 <= float(binom.sf(149, 1696, 0.10))
    assert re_.l95_c_le(0.20, 150) == 843
    assert re_.l95_c_le(0.25, 150) == 672
    assert re_.l95_c_le(1.0, 150) == 150

    w1 = re_.expected_audits_to_license(150, 0.01)
    assert w1["wald_mean_audits"] == pytest.approx(187.5) and w1["pilot_ok"] is True
    w2 = re_.expected_audits_to_license(150, 0.05)
    assert math.isinf(w2["wald_mean_audits"]) and w2["pilot_ok"] is False

    infeasible = re_.robustness_for_l_lo(150, 1000, [0.02, 0.05, 0.10], pilot_p0=0.0)
    assert infeasible["status"] == re_.NO_LICENSE_EXPOSURE and infeasible["selected_q"] is None
    blocked = re_.robustness_for_l_lo(150, 5000, [0.10, 0.20], pilot_p0=0.02)
    assert blocked["status"] == re_.NO_LICENSE_EXPOSURE and blocked["pilot_ok"] is False
    ok = re_.robustness_for_l_lo(150, 1700, [0.05, 0.10, 0.20], pilot_p0=0.01)
    assert ok["status"] == "FEASIBLE" and ok["selected_q"] == 0.10

    hb = re_.bernstein_cusum_threshold(0.5, 16000, 0.01, k=0.025)
    assert hb["h_b"] == pytest.approx(290.47, abs=0.05)
    with pytest.raises(ContractError, match="c=0.5"):
        re_.bernstein_cusum_threshold(0.5, 16000, 0.01, c=0.0)


def test_order_statistic_interval_bounds_and_censoring():
    for r in (30, 50, 100, 200, 400):
        vals = list(range(1, r + 1))
        for qv in (0.5, 0.9):
            ci = re_.order_statistic_interval(vals, quantile=qv, coverage=0.95)
            assert ci["achievable"] is True
            cov = float(binom.cdf(ci["k"] - 1, r, qv) - binom.cdf(ci["j"] - 1, r, qv))
            assert cov >= 0.95
            assert ci["lower"] <= ci["upper"]

    cens = [float(x) for x in range(1, 20)] + [math.inf] * 15
    ci_c = re_.order_statistic_interval(cens, quantile=0.5, coverage=0.95)
    assert ci_c["upper"] is None and ci_c["upper_censored"] is True
    with pytest.raises(ContractError, match="NaN"):
        re_.order_statistic_interval([1.0, float("nan"), 2.0])


def test_j04_evidence_artifacts_and_defaults():
    assert policies.DEFAULT == "direct"
    assert policies.DEFAULT_STYLE == "mlp"
    csv_path = EVIDENCE_DIR / "lease.csv"
    json_path = EVIDENCE_DIR / "transitions.json"
    if not csv_path.exists() or not json_path.exists():
        pytest.skip("J04 evidence artifacts not generated yet")

    assert csv_path.stat().st_size + json_path.stat().st_size < 5 * 1024 * 1024
    doc = json.loads(json_path.read_text(encoding="utf-8"))
    assert doc["default_policy"] == "direct/mlp"
    assert doc["clean_boundary"]["n_149"]["licensed"] is False
    assert doc["clean_boundary"]["n_149"]["upper"] == pytest.approx(0.1002639643, abs=1e-10)
    assert doc["clean_boundary"]["n_150"]["licensed"] is True
    assert doc["clean_boundary"]["n_150"]["upper"] == pytest.approx(0.0999288712, abs=1e-10)
    assert doc["fault_injection_f1_f7"]["all_passed"] is True
    assert doc["seed_registry_check"]["ok"] is True

    for rec in doc["regime_results"]:
        assert rec["pre_qual_transitions"] == 0
        assert rec["ordinary_paid_while_withdrawn"] == 0
        for key in ("switch_latency", "return_latency"):
            lat = rec[key]
            ci = lat.get("ci95_median")
            if ci and ci.get("achievable") and ci["lower"] is not None and ci["upper"] is not None:
                assert 0.0 <= ci["lower"] <= ci["upper"]
                if lat["median"] is not None:
                    assert ci["lower"] <= lat["median"] <= ci["upper"]

    with csv_path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert rows and len(rows) >= 15
    assert all(r["pre_qual_transitions"] == "0" for r in rows)
    assert all(r["ordinary_paid_while_withdrawn"] == "0" for r in rows)
    assert j04.SIM_REPLICATES >= 30
