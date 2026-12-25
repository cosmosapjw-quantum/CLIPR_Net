"""Research-only J04 lease, withdrawal, persistence, and latency evidence builder.

Generates compact, byte-deterministic evidence artifacts:
- ``lease.csv``: flat summary table covering the exact 149/150 clean-audit
  boundary, regime x policy simulation summaries (stable, transient
  disappearance+reappearance, permanent reversal), pilot ``p0`` sensitivity, and
  pre-declared ``L_lo`` robustness rows.
- ``transitions.json``: structured record with the exact 149/150 boundary
  matching ``MismatchMonitor``, ``n*`` spending tables (double-index,
  global-index, P-pipe, KKT, e-LOND with ``theta >= 20`` clamp), ``L_lo`` /
  ``C_<=`` ``L95`` tables, regime order-statistic 95% switch/return latency
  intervals (RQ-18 I-a), representative validated ``TwoArmStreamGuard``
  transition traces, ``PersistentErrorBudget`` F1-F7 fault-injection results,
  RQ-15..RQ-20 defaults, and the disjoint J04 C0-C6 seed registry.

Nothing in the default ``direct``/``mlp`` path imports or enables this module.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from clipr_net import joint, policies
from clipr_net import reentry as re_
from clipr_net.contract import ContractError
from clipr_net.gate import MismatchMonitor
from studies.joint import generators as _gen

J04_SEED_ROOTS: dict[str, int] = {
    "dev": 117430517,
    "confirm": 117430523,
    "theory": 117430531,
}
_J04_SCOPE_TAG = 1104
_SPLIT_CODES = {"dev": 1, "confirm": 2, "theory": 3}

SIM_HORIZON = 12000
SIM_TAU1 = 3000
SIM_TAU2 = 5000
SIM_DELAY = 8
SIM_D_MAX = 100
SIM_Q = 0.10
SIM_REPLICATES = 60
ALPHA_TOT = 0.05
TOLERANCE = 0.10
LAM = 0.4
WINDOW = 32
ALARM = 7

CSV_FIELDS = (
    "section",
    "regime",
    "policy",
    "n_star_initial",
    "q",
    "pilot_p0",
    "l_lo",
    "replicates",
    "pre_qual_transitions",
    "ordinary_paid_while_withdrawn",
    "mean_audit_calls",
    "mean_effective_audits",
    "mean_licensed_steps",
    "active_fraction",
    "mean_post_license_harm_steps",
    "mean_post_license_harm_regret",
    "wrongful_withdrawals",
    "switch_rate",
    "switch_med",
    "switch_q90",
    "switch_ci95_lo",
    "switch_ci95_hi",
    "return_rate",
    "return_med",
    "return_q90",
    "return_ci95_lo",
    "return_ci95_hi",
    "mean_alpha_spent",
    "status",
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_j04_seed_entry(eid: str, split: str, idx: int, consumer_sha: str) -> dict[str, Any]:
    return {
        "id": eid,
        "split": split,
        "entropy": [J04_SEED_ROOTS[split], _J04_SCOPE_TAG, idx, _SPLIT_CODES[split], 1],
        "spawn_key": [],
        "consumer": "studies/joint/lease.py",
        "consumer_sha256": consumer_sha,
    }


def _collect_excluded(paths: list[Path]) -> tuple[set[int], set[str]]:
    excluded_roots: set[int] = set()
    excluded_pools: set[str] = set()
    for path in paths:
        if not path.exists():
            raise ContractError(f"missing prior seed registry artifact: {path}")
        doc = json.loads(path.read_text(encoding="utf-8"))
        sr = doc.get("seed_registry", doc.get("seeds"))
        if not isinstance(sr, dict):
            raise ContractError(f"missing seed_registry in {path}")
        for r in sr.get("excluded_ranges", []):
            if "values" in r:
                excluded_roots.update(int(v) for v in r["values"])
            elif "start" in r and "end" in r:
                excluded_roots.update(range(int(r["start"]), int(r["end"]) + 1))
        for entry in sr.get("entries", []):
            excluded_roots.add(int(entry["entropy"][0]))
            excluded_pools.add(_gen._pool_key(entry["entropy"], entry.get("spawn_key", [])))
    return excluded_roots, excluded_pools


def build_j04_seed_registry(
    *,
    j01_protocol_path: Path,
    j02_scaling_path: Path,
    j03_null_path: Path,
    consumer_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build explicit 5-word J04 seed registry disjoint from v1.0.0 and J01-J03."""
    cpath = Path(__file__) if consumer_path is None else consumer_path
    csha = _sha256_file(cpath)
    specs = (
        ("J04-dev-stable", "dev", 1),
        ("J04-dev-transient", "dev", 2),
        ("J04-dev-reversal", "dev", 3),
        ("J04-dev-pilot_p0", "dev", 4),
        ("J04-dev-trace", "dev", 5),
        ("J04-confirm-stable", "confirm", 1),
        ("J04-confirm-transient", "confirm", 2),
        ("J04-confirm-reversal", "confirm", 3),
        ("J04-confirm-pilot_p0", "confirm", 4),
        ("J04-confirm-trace", "confirm", 5),
        ("J04-theory-boundary", "theory", 1),
        ("J04-theory-l_lo", "theory", 2),
    )
    reg = {
        "format": _gen.SEED_REG_FORMAT,
        "numpy_version": np.__version__,
        "bit_generator": _gen.EXPECTED_BIT_GENERATOR,
        "root_seeds": dict(J04_SEED_ROOTS),
        "derivation_rule": "explicit_5word_entropy_[root,1104,idx,split_code,1]",
        "entries": [_make_j04_seed_entry(eid, split, idx, csha) for eid, split, idx in specs],
    }
    excluded_roots, excluded_pools = _collect_excluded(
        [j01_protocol_path, j02_scaling_path, j03_null_path]
    )
    repo_root = Path(__file__).resolve().parents[2]
    check = _gen.verify_seed_registration(
        reg,
        excluded_roots=excluded_roots,
        excluded_pools=excluded_pools,
        repo_root=repo_root,
    )
    if not check["ok"]:
        raise ContractError(f"J04 seed registry failed C0-C6: {check['failures']}")
    return reg, check


def _rng_for(reg: dict[str, Any], entry_id: str) -> np.random.Generator:
    for entry in reg["entries"]:
        if entry["id"] == entry_id:
            seq = np.random.SeedSequence(entry["entropy"], spawn_key=entry.get("spawn_key", []))
            return np.random.Generator(np.random.PCG64(seq))
    raise ContractError(f"unknown seed entry id: {entry_id!r}")


def _regime_world_sequence(regime: str) -> dict[str, Any]:
    g05 = _gen.build_sixbit_world("G05")
    g07b = _gen.build_sixbit_world("G07B")
    g08o = _gen.build_sixbit_world("G08O")
    p0_a, p1_a, law_a = g05.float_tables()
    opt_g05 = (p1_a > p0_a).astype(np.int64)
    tables: dict[str, dict[str, Any]] = {}
    for name, w in (("G05", g05), ("G07B", g07b), ("G08O", g08o)):
        p0, p1, law = w.float_tables()
        opt = (p1 > p0).astype(np.int64)
        # Expected reward regret of applying frozen G05 decision rule in world w.
        p_opt = np.where(opt == 1, p1, p0)
        p_stored = np.where(opt_g05 == 1, p1, p0)
        tables[name] = {
            "p0": p0,
            "p1": p1,
            "law": law,
            "opt": opt,
            "mismatch": (opt_g05 != opt).astype(np.int64),
            "regret": np.maximum(0.0, p_opt - p_stored),
            "p1_rate": float(np.sum(law * (opt_g05 != opt))),
        }
    return {"regime": regime, "opt_g05": opt_g05, "tables": tables}


def _next_epoch_params(policy_name: str, epoch_idx: int, elond: re_.ELondTracker | None) -> tuple[float, int]:
    """Return ``(alpha_e, n_star_e)`` for 1-based epoch index ``epoch_idx``."""
    if policy_name == "fixed_alpha_150":
        ae = ALPHA_TOT
        return ae, re_.n_star_for_alpha(ae, lam=LAM, tolerance=TOLERANCE)
    if policy_name == "exhaustion_global":
        ae = re_.global_index_alpha(ALPHA_TOT, epoch_idx)
        return ae, re_.n_star_for_alpha(ae, lam=LAM, tolerance=TOLERANCE)
    if policy_name == "exhaustion_double_index":
        ae = re_.double_index_alpha(ALPHA_TOT, 1, epoch_idx)
        return ae, re_.n_star_for_alpha(ae, lam=LAM, tolerance=TOLERANCE)
    if policy_name == "elond_clamped":
        assert elond is not None
        rec = elond.begin_epoch(1, epoch_idx)
        return float(rec["alpha_eff"]), int(rec["n_star"])
    raise ContractError(f"unknown policy: {policy_name!r}")


def _verify_clean_boundary() -> dict[str, Any]:
    mon = MismatchMonitor(TOLERANCE, ALPHA_TOT, lam=LAM, window=WINDOW, alarm=ALARM)
    sm = re_.LeaseStateMachine(
        tolerance=TOLERANCE,
        lam=LAM,
        window=WINDOW,
        alarm=ALARM,
        initial_alpha=ALPHA_TOT,
    )
    started = sm.begin_epoch(tick=0, n_star_e=150, alpha_e=ALPHA_TOT, pilot_p0=0.0, is_reactivation=False)
    assert started["started"] is True
    for i in range(1, 149 + 1):
        s_mon = mon.add(False)
        s_sm = sm.observe_audit(False, tick=i, regime_is_clean=True)
        assert s_mon == "probation" and s_sm == "probation"
    u149_mon = mon.upper()
    u149_sm = sm.upper()
    assert abs(u149_mon - u149_sm) <= 1e-15
    assert u149_mon > TOLERANCE

    s_mon_150 = mon.add(False)
    s_sm_150 = sm.observe_audit(False, tick=150, regime_is_clean=True)
    u150_mon = mon.upper()
    u150_sm = sm.upper()
    assert s_mon_150 == "licensed" and s_sm_150 == "licensed"
    assert abs(u150_mon - u150_sm) <= 1e-15
    assert u150_mon <= TOLERANCE

    return {
        "tolerance": TOLERANCE,
        "lam": LAM,
        "alpha": ALPHA_TOT,
        "window": WINDOW,
        "alarm": ALARM,
        "n_star": 150,
        "n_149": {
            "state": "probation",
            "licensed": False,
            "y_stat": 149,
            "upper": round(u149_mon, 10),
            "upper_gt_tolerance": bool(u149_mon > TOLERANCE),
        },
        "n_150": {
            "state": "licensed",
            "licensed": True,
            "y_stat": 150,
            "upper": round(u150_mon, 10),
            "upper_le_tolerance": bool(u150_mon <= TOLERANCE),
        },
        "matches_mismatch_monitor": True,
    }


def _build_n_star_tables() -> dict[str, Any]:
    double_idx = {
        f"({j},{e})": re_.n_star_for_alpha(re_.double_index_alpha(ALPHA_TOT, j, e))
        for j, e in ((1, 1), (1, 2), (2, 1), (2, 2), (1, 10), (10, 10), (100, 100))
    }
    global_idx = {
        f"m={m}": re_.n_star_for_alpha(re_.global_index_alpha(ALPHA_TOT, m))
        for m in (1, 2, 10, 100, 1000)
    }
    p_pipe_af02_11 = re_.n_star_for_alpha(re_.double_index_alpha(0.02, 1, 1))
    kkt = re_.kkt_stage_allocation(ALPHA_TOT, {"J03": 3.0, "J04": 2.0})
    tracker = re_.ELondTracker(ALPHA_TOT, min_theta=re_.DEFAULT_ELOND_MIN_THETA)
    elond_rows = []
    for e in range(1, 5):
        rec = tracker.begin_epoch(1, e, gamma_je=0.25)
        tracker.close_epoch(1, e, discovered=True)
        elond_rows.append({
            "e": e,
            "d_lock": rec["d_lock"],
            "gamma_je": rec["gamma_je"],
            "theta": round(rec["theta"], 6),
            "n_star": rec["n_star"],
            "clamped": rec["clamped"],
        })
    return {
        "double_index_alpha_0_05": double_idx,
        "global_index_alpha_0_05": global_idx,
        "p_pipe_alpha_0_02_1_1": p_pipe_af02_11,
        "kkt_example_alpha_0_05": {k: round(v, 8) for k, v in kkt.items()},
        "elond_clamped_example": elond_rows,
        "elond_min_theta": re_.DEFAULT_ELOND_MIN_THETA,
        "elond_floor_n_star": re_.n_star_for_alpha(1.0 / re_.DEFAULT_ELOND_MIN_THETA),
    }


def _build_l_lo_table() -> dict[str, Any]:
    qs = (0.02, 0.05, 0.10, 0.20, 0.25, 1.0)
    l95_150 = {str(q): {"c_le": re_.l95_c_le(q, 150), "c_lt": re_.l95_c_le(q, 150) + 1} for q in qs}
    p0_table = [
        {
            "p0": p0,
            "n_star_150": _json_safe_wald(re_.expected_audits_to_license(150, p0)),
            "n_star_185": _json_safe_wald(re_.expected_audits_to_license(185, p0)),
        }
        for p0 in (0.0, 0.005, 0.01, 0.02, 0.05)
    ]
    robustness = [
        _compact_rob(
            re_.robustness_for_l_lo(ns, ll, qs, pilot_p0=0.0, d_max=SIM_D_MAX, c_a=1.0, g=0.0)
        )
        for ns in (150, 185, 220)
        for ll in (500, 1000, 1500, 1700, 2000, 5000)
    ]
    pilot_blocked = _compact_rob(
        re_.robustness_for_l_lo(150, 5000, qs, pilot_p0=0.02, d_max=SIM_D_MAX, c_a=1.0, g=0.0)
    )
    h_b_example = re_.bernstein_cusum_threshold(0.5, 16000, 0.01, k=0.025)
    return {
        "l95_n_star_150": l95_150,
        "p0_expected_audits": p0_table,
        "robustness_grid": robustness,
        "pilot_p0_blocked_example": pilot_blocked,
        "bernstein_cusum_example": {k: round(v, 6) for k, v in h_b_example.items()},
    }


def _json_safe_wald(rec: dict[str, Any]) -> dict[str, Any]:
    out = dict(rec)
    for k in ("wald_mean_audits", "exposure_increase_ratio"):
        v = out[k]
        out[k] = None if math.isinf(v) else round(v, 4)
    return out


def _compact_rob(rec: dict[str, Any]) -> dict[str, Any]:
    return {
        "n_star": rec["n_star"],
        "l_lo": rec["l_lo"],
        "d_max": rec["d_max"],
        "pilot_p0": rec["pilot_p0"],
        "pilot_ok": rec["pilot_ok"],
        "status": rec["status"],
        "selected_q": rec["selected_q"],
    }


def _run_fault_injection_checks() -> dict[str, Any]:
    design = {
        "tau": TOLERANCE,
        "lam": LAM,
        "window": WINDOW,
        "alarm": ALARM,
        "alpha_f": ALPHA_TOT,
        "spending_seq": "double_index",
        "q": SIM_Q,
        "u": 0.05,
        "back_off": False,
        "rho_0": 0,
    }
    fid, _ = re_.compute_family_id("clipr-j04", "sixbit-two-arm", design)
    kappa, spec = re_.compute_k2_key((1, 3, 5), "mux_order3", {"role": "branch", "sign": 1}, "recon-v1")
    results: dict[str, bool] = {}

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)

        # F1: crash after begin before first coin -> alpha stays spent, epoch non-reusable.
        p1 = td / "f1.json"
        b1 = re_.PersistentErrorBudget(p1, family_id=fid, alpha_f=ALPHA_TOT)
        j1 = b1.register(kappa, spec, now=0)
        b1.begin(kappa, 1, seed_commit="sc-f1-1", start=1, q=0.1, n_star_e=220, now=1)
        spent_f1 = b1.alpha_spent
        b1.close_handle()
        b1r = re_.PersistentErrorBudget.open(p1, family_id=fid)
        try:
            b1r.begin(kappa, 1, seed_commit="sc-f1-2", start=10, q=0.1, n_star_e=220, now=10)
            dup_refused = False
        except ContractError:
            dup_refused = True
        b1r.abort_epoch(kappa, j1, 1, "crash_before_coin", now=11)
        results["F1_begin_crash_no_refund"] = bool(
            dup_refused and abs(b1r.alpha_spent - spent_f1) <= 1e-15 and spent_f1 > 0.0
        )
        b1r.close_handle()

        # F2: crash mid-audit -> ticket restored, resume allowed, duplicate issue rejected.
        p2 = td / "f2.json"
        b2 = re_.PersistentErrorBudget(p2, family_id=fid, alpha_f=ALPHA_TOT)
        j2 = b2.register(kappa, spec, now=0)
        b2.begin(kappa, 1, seed_commit="sc-f2-1", start=1, q=0.1, n_star_e=220, now=1)
        b2.audit(kappa, j2, 1, issue=0, coin=1, due=8, now=2)
        b2.close_handle()
        b2r = re_.PersistentErrorBudget.open(p2, family_id=fid)
        try:
            b2r.audit(kappa, j2, 1, issue=0, coin=1, due=8, now=3)
            dup_audit_refused = False
        except ContractError:
            dup_audit_refused = True
        b2r.bit(kappa, j2, 1, issue=0, value=0, now=8)
        b2r.close_epoch(kappa, j2, 1, "resumed", now=9)
        results["F2_mid_audit_resume"] = bool(dup_audit_refused)
        b2r.close_handle()

        # F3: duplicate controller lock + stale generation CAS refused.
        p3 = td / "f3.json"
        b3 = re_.PersistentErrorBudget(p3, family_id=fid, alpha_f=ALPHA_TOT)
        b3.register(kappa, spec, now=0)
        _, lock_info = re_.PersistentErrorBudget.load_or_fail_withdrawn(p3, family_id=fid, lock=True)
        b3.close_handle()
        _, cas_info = re_.PersistentErrorBudget.load_or_fail_withdrawn(
            p3, family_id=fid, expected_generation=0, lock=True
        )
        results["F3_lock_and_cas_refused"] = bool(
            lock_info["withdrawn"] and cas_info["withdrawn"]
        )

        # F4: truncated / corrupted WAL fails closed and stays withdrawn.
        p4 = td / "f4.json"
        b4 = re_.PersistentErrorBudget(p4, family_id=fid, alpha_f=ALPHA_TOT)
        b4.register(kappa, spec, now=0)
        b4.close_handle()
        wal4 = p4.with_name(p4.name + ".wal")
        wal4.write_text(wal4.read_text(encoding="utf-8")[:-5], encoding="utf-8")
        _, f4_info = re_.PersistentErrorBudget.load_or_fail_withdrawn(p4, family_id=fid)
        results["F4_corrupt_wal_withdrawn"] = bool(f4_info["withdrawn"])

        # F5: same seed commit replay rejected after restart.
        p5 = td / "f5.json"
        b5 = re_.PersistentErrorBudget(p5, family_id=fid, alpha_f=ALPHA_TOT)
        j5 = b5.register(kappa, spec, now=0)
        b5.begin(kappa, 1, seed_commit="sc-f5-dup", start=1, q=0.1, n_star_e=220, now=1)
        b5.abort_epoch(kappa, j5, 1, "done", now=2)
        b5.close_handle()
        b5r = re_.PersistentErrorBudget.open(p5, family_id=fid)
        try:
            b5r.begin(kappa, 2, seed_commit="sc-f5-dup", start=10, q=0.1, n_star_e=275, now=10)
            replay_refused = False
        except ContractError:
            replay_refused = True
        results["F5_seed_replay_refused"] = bool(replay_refused)
        b5r.close_handle()

        # F6: clock rollback rejected.
        p6 = td / "f6.json"
        b6 = re_.PersistentErrorBudget(p6, family_id=fid, alpha_f=ALPHA_TOT)
        b6.register(kappa, spec, now=10)
        try:
            b6.begin(kappa, 1, seed_commit="sc-f6", start=5, q=0.1, n_star_e=220, now=5)
            rollback_refused = False
        except ContractError:
            rollback_refused = True
        results["F6_clock_rollback_refused"] = bool(rollback_refused)
        b6.close_handle()

        # F7: K2 key spec collision rejected.
        p7 = td / "f7.json"
        b7 = re_.PersistentErrorBudget(p7, family_id=fid, alpha_f=ALPHA_TOT)
        b7.register(kappa, spec, now=0)
        bad_spec = dict(spec, grammar_func_id="tampered_grammar")
        try:
            b7.register(kappa, bad_spec, now=1)
            collision_refused = False
        except ContractError:
            collision_refused = True
        results["F7_key_collision_refused"] = bool(collision_refused)
        b7.close_handle()

    return {"all_passed": all(results.values()), "checks": results}


def _simulate_single_run(
    rng: np.random.Generator,
    *,
    regime: str,
    policy_name: str,
    world_info: dict[str, Any],
    q: float = SIM_Q,
    pilot_p0: float = 0.0,
    horizon: int = SIM_HORIZON,
    delay: int = SIM_DELAY,
    record_dto_trace: bool = False,
) -> dict[str, Any]:
    sm = re_.LeaseStateMachine(
        tolerance=TOLERANCE,
        lam=LAM,
        window=WINDOW,
        alarm=ALARM,
        initial_alpha=ALPHA_TOT,
    )
    elond = re_.ELondTracker(ALPHA_TOT, min_theta=re_.DEFAULT_ELOND_MIN_THETA) if policy_name == "elond_clamped" else None
    guard = (
        joint.TwoArmStreamGuard(scope=f"j04-{regime}-{policy_name}", generation=0, require_fixed_pi=True)
        if record_dto_trace
        else None
    )

    epoch_idx = 0
    alpha_spent = 0.0
    pilot_blocked = False
    if pilot_p0 > sm.pilot_p0_max:
        sm.begin_epoch(tick=0, n_star_e=150, alpha_e=ALPHA_TOT, pilot_p0=pilot_p0, is_reactivation=False)
        pilot_blocked = True
    else:
        epoch_idx = 1
        ae, ns = _next_epoch_params(policy_name, epoch_idx, elond)
        alpha_spent += ae
        sm.begin_epoch(tick=0, n_star_e=ns, alpha_e=ae, pilot_p0=pilot_p0, is_reactivation=False)

    # FIFO issue-order delayed feedback queue: (due_tick, orig_tick, reward_bit, is_audit, mismatch_bit, is_clean)
    pending: list[tuple[int, int, int, bool, int, bool]] = []
    head = 0
    pre_qual_transitions = 0
    licensed_steps = 0
    switch_delay = math.inf
    return_delay = math.inf
    licensed_at_tau1 = False
    withdrew_during_shift = False
    total_effective_audits = 0

    # Pre-sample per-phase i.i.d. draws from J01 world tables for fast exact simulation.
    cells_by_t = np.empty(horizon, dtype=np.int64)
    wkeys_by_t: list[str] = []
    if regime == "stable":
        cells_by_t[:] = rng.choice(64, size=horizon, p=world_info["tables"]["G05"]["law"])
        wkeys_by_t = ["G05"] * horizon
    elif regime == "transient_disappear_reappear":
        cells_by_t[:SIM_TAU1] = rng.choice(64, size=SIM_TAU1, p=world_info["tables"]["G05"]["law"])
        cells_by_t[SIM_TAU1:SIM_TAU2] = rng.choice(
            64, size=SIM_TAU2 - SIM_TAU1, p=world_info["tables"]["G08O"]["law"]
        )
        cells_by_t[SIM_TAU2:] = rng.choice(
            64, size=horizon - SIM_TAU2, p=world_info["tables"]["G05"]["law"]
        )
        wkeys_by_t = ["G05"] * SIM_TAU1 + ["G08O"] * (SIM_TAU2 - SIM_TAU1) + ["G05"] * (horizon - SIM_TAU2)
    else:
        cells_by_t[:SIM_TAU1] = rng.choice(64, size=SIM_TAU1, p=world_info["tables"]["G05"]["law"])
        cells_by_t[SIM_TAU1:] = rng.choice(
            64, size=horizon - SIM_TAU1, p=world_info["tables"]["G07B"]["law"]
        )
        wkeys_by_t = ["G05"] * SIM_TAU1 + ["G07B"] * (horizon - SIM_TAU1)
    u_arm = rng.random(horizon)
    u_rew = rng.random(horizon)
    u_aud = rng.random(horizon)
    u_p0 = rng.random(horizon) if pilot_p0 > 0.0 else None

    for t in range(horizon):
        # 1. Resolve all due FIFO issue-order feedback items.
        while head < len(pending) and pending[head][0] == t:
            _, orig_t, rbit, is_audit, mm_bit, is_clean = pending[head]
            head += 1
            if guard is not None:
                guard.release(joint.TwoArmReleaseDTO(tick=orig_t, reward_bit=rbit))
            if is_audit and not pilot_blocked:
                prev_state = sm.state
                prev_n = sm.n
                prev_y = sm.y_stat
                prev_n_star = sm.n_star_e
                new_state = sm.observe_audit(bool(mm_bit), tick=t, regime_is_clean=is_clean)
                total_effective_audits += 1
                if prev_state in ("probation", "reauditing") and new_state == "licensed":
                    if prev_n + 1 - 20 * (sm.mismatches) < prev_n_star or prev_y + 1 < prev_n_star:
                        pre_qual_transitions += 1
                    if regime == "transient_disappear_reappear" and withdrew_during_shift and t >= SIM_TAU2:
                        if math.isinf(return_delay):
                            return_delay = float(t - SIM_TAU2)
                if prev_state == "licensed" and new_state == "withdrawn":
                    if regime in ("transient_disappear_reappear", "permanent_reversal") and licensed_at_tau1:
                        if t >= SIM_TAU1 and math.isinf(switch_delay):
                            switch_delay = float(t - SIM_TAU1)
                            if regime == "transient_disappear_reappear" and t < SIM_TAU2:
                                withdrew_during_shift = True
                if new_state == "withdrawn":
                    if elond is not None and prev_state == "licensed":
                        elond.close_epoch(1, epoch_idx, discovered=True)
                    elif elond is not None:
                        elond.close_epoch(1, epoch_idx, discovered=False)
                    epoch_idx += 1
                    ae, ns = _next_epoch_params(policy_name, epoch_idx, elond)
                    alpha_spent += ae
                    sm.begin_epoch(tick=t, n_star_e=ns, alpha_e=ae, pilot_p0=pilot_p0, is_reactivation=True)

        if regime in ("transient_disappear_reappear", "permanent_reversal") and t == SIM_TAU1:
            licensed_at_tau1 = sm.licensed

        wkey = wkeys_by_t[t]
        wt = world_info["tables"][wkey]
        cell = int(cells_by_t[t])
        arm = 1 if u_arm[t] < 0.5 else 0
        reward_prob = float(wt["p1"][cell] if arm == 1 else wt["p0"][cell])
        reward_bit = 1 if u_rew[t] < reward_prob else 0

        if guard is not None:
            bits = tuple(int((cell >> b) & 1) for b in range(6))
            guard.issue(joint.TwoArmProbeDTO(tick=t, context_bits=bits, chosen_arm=arm, propensity=0.5))

        stale_harm = float(wt["regret"][cell])
        if sm.licensed:
            licensed_steps += 1
            sm.ordinary_decision(tick=t, paid=True, stale_harm=stale_harm)
        else:
            # D1: strictly ordinary direct fallback; zero ordinary paid calls while withdrawn.
            sm.ordinary_decision(tick=t, paid=False, stale_harm=0.0)

        is_audit = (not pilot_blocked) and (u_aud[t] < q)
        base_mm = int(wt["mismatch"][cell])
        if base_mm == 0 and u_p0 is not None:
            mm_bit = 1 if u_p0[t] < pilot_p0 else 0
        else:
            mm_bit = base_mm
        is_clean = (wkey == "G05" and pilot_p0 == 0.0)
        pending.append((t + delay, t, reward_bit, is_audit, mm_bit, is_clean))

    c = sm.counters
    out: dict[str, Any] = {
        "pre_qual_transitions": pre_qual_transitions,
        "ordinary_paid_while_withdrawn": c["ordinary_paid_calls_while_withdrawn"],
        "audit_calls": c["total_audit_calls"],
        "effective_audits": total_effective_audits,
        "licensed_steps": licensed_steps,
        "active_fraction": licensed_steps / horizon,
        "post_license_harm_steps": c["post_license_harm_steps"],
        "post_license_harm_regret": c["post_license_harm_regret"],
        "wrongful_withdrawals": c["wrongful_withdrawals"],
        "licensed_at_tau1": licensed_at_tau1,
        "switch_delay": switch_delay,
        "withdrew_during_shift": withdrew_during_shift,
        "return_delay": return_delay,
        "alpha_spent": alpha_spent,
        "pilot_blocked": pilot_blocked,
        "final_state": c["state"],
        "final_epoch": c["epoch"],
    }
    if record_dto_trace:
        out["sample_transitions"] = sm.transitions[:12]
        out["guard_issued"] = horizon
        out["guard_released"] = head
    return out


def _summarize_interval(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"n": 0, "median": None, "q90": None, "ci95": None}
    finite = sorted(vals)
    med_ci = re_.order_statistic_interval(finite, quantile=0.5, coverage=0.95)
    q90_ci = re_.order_statistic_interval(finite, quantile=0.9, coverage=0.95)
    return {
        "n": len(vals),
        "median": med_ci["median"],
        "q90": q90_ci["median"] if len(vals) == 1 else _safe_q90(finite),
        "ci95_median": med_ci,
        "ci95_q90": q90_ci,
    }


def _safe_q90(sorted_vals: list[float]) -> float | None:
    idx = min(len(sorted_vals) - 1, math.ceil(0.9 * len(sorted_vals)) - 1)
    v = sorted_vals[idx]
    return None if math.isinf(v) else round(v, 2)


def _fmt_num(v: Any, nd: int = 4) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        if math.isinf(v):
            return "inf"
        return f"{v:.{nd}f}"
    return str(v)


def _run_regime_cell(
    rng: np.random.Generator,
    *,
    regime: str,
    policy_name: str,
    replicates: int,
    q: float = SIM_Q,
    pilot_p0: float = 0.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    winfo = _regime_world_sequence(regime)
    runs = [
        _simulate_single_run(
            rng,
            regime=regime,
            policy_name=policy_name,
            world_info=winfo,
            q=q,
            pilot_p0=pilot_p0,
            record_dto_trace=(idx == 0),
        )
        for idx in range(replicates)
    ]
    n_pre = sum(r["pre_qual_transitions"] for r in runs)
    n_paid_w = sum(r["ordinary_paid_while_withdrawn"] for r in runs)
    assert n_pre == 0, f"pre-qualification transition detected in {regime}/{policy_name}"
    assert n_paid_w == 0, f"ordinary paid call while withdrawn in {regime}/{policy_name}"

    sw_eligible = [r["switch_delay"] for r in runs if r["licensed_at_tau1"]]
    sw_finite = [v for v in sw_eligible if not math.isinf(v)]
    ret_eligible = [r["return_delay"] for r in runs if r["withdrew_during_shift"]]
    ret_finite = [v for v in ret_eligible if not math.isinf(v)]

    sw_sum = _summarize_interval(sw_eligible) if len(sw_eligible) >= 30 else {
        "n": len(sw_eligible),
        "median": float(np.median(sw_finite)) if sw_finite else None,
        "q90": _safe_q90(sorted(sw_finite)) if sw_finite else None,
        "ci95_median": None,
        "ci95_q90": None,
    }
    ret_sum = _summarize_interval(ret_eligible) if len(ret_eligible) >= 30 else {
        "n": len(ret_eligible),
        "median": float(np.median(ret_finite)) if ret_finite else None,
        "q90": _safe_q90(sorted(ret_finite)) if ret_finite else None,
        "ci95_median": None,
        "ci95_q90": None,
    }

    init_n_star = (
        150 if policy_name == "fixed_alpha_150"
        else 185 if policy_name == "exhaustion_global"
        else 220
    )
    status = re_.NO_LICENSE_EXPOSURE if pilot_p0 > re_.DEFAULT_PILOT_P0_MAX else "OK"
    p1_shift = winfo["tables"]["G07B" if regime == "permanent_reversal" else "G08O"]["p1_rate"]
    pred_switch = round(7.0 / (q * p1_shift) + SIM_DELAY, 2) if regime != "stable" else None
    pred_return = round(init_n_star / q + SIM_DELAY, 2) if regime == "transient_disappear_reappear" else None

    sw_ci = sw_sum["ci95_median"]
    ret_ci = ret_sum["ci95_median"]
    csv_row = {
        "section": "pilot_p0" if pilot_p0 > 0.0 else "regime_policy",
        "regime": regime,
        "policy": policy_name,
        "n_star_initial": init_n_star,
        "q": _fmt_num(q, 2),
        "pilot_p0": _fmt_num(pilot_p0, 3),
        "l_lo": "",
        "replicates": replicates,
        "pre_qual_transitions": n_pre,
        "ordinary_paid_while_withdrawn": n_paid_w,
        "mean_audit_calls": _fmt_num(float(np.mean([r["audit_calls"] for r in runs])), 2),
        "mean_effective_audits": _fmt_num(float(np.mean([r["effective_audits"] for r in runs])), 2),
        "mean_licensed_steps": _fmt_num(float(np.mean([r["licensed_steps"] for r in runs])), 2),
        "active_fraction": _fmt_num(float(np.mean([r["active_fraction"] for r in runs])), 4),
        "mean_post_license_harm_steps": _fmt_num(float(np.mean([r["post_license_harm_steps"] for r in runs])), 2),
        "mean_post_license_harm_regret": _fmt_num(float(np.mean([r["post_license_harm_regret"] for r in runs])), 4),
        "wrongful_withdrawals": sum(r["wrongful_withdrawals"] for r in runs),
        "switch_rate": _fmt_num(len(sw_finite) / len(sw_eligible), 4) if sw_eligible else "",
        "switch_med": _fmt_num(sw_sum["median"], 1),
        "switch_q90": _fmt_num(sw_sum["q90"], 1),
        "switch_ci95_lo": _fmt_num(sw_ci["lower"], 1) if sw_ci else "",
        "switch_ci95_hi": _fmt_num(sw_ci["upper"], 1) if sw_ci else "",
        "return_rate": _fmt_num(len(ret_finite) / len(ret_eligible), 4) if ret_eligible else "",
        "return_med": _fmt_num(ret_sum["median"], 1),
        "return_q90": _fmt_num(ret_sum["q90"], 1),
        "return_ci95_lo": _fmt_num(ret_ci["lower"], 1) if ret_ci else "",
        "return_ci95_hi": _fmt_num(ret_ci["upper"], 1) if ret_ci else "",
        "mean_alpha_spent": _fmt_num(float(np.mean([r["alpha_spent"] for r in runs])), 6),
        "status": status,
    }
    json_rec = {
        "regime": regime,
        "policy": policy_name,
        "n_star_initial": init_n_star,
        "q": q,
        "pilot_p0": pilot_p0,
        "replicates": replicates,
        "horizon": SIM_HORIZON,
        "delay": SIM_DELAY,
        "tau1": SIM_TAU1 if regime != "stable" else None,
        "tau2": SIM_TAU2 if regime == "transient_disappear_reappear" else None,
        "pre_qual_transitions": n_pre,
        "ordinary_paid_while_withdrawn": n_paid_w,
        "mean_audit_calls": round(float(np.mean([r["audit_calls"] for r in runs])), 2),
        "mean_effective_audits": round(float(np.mean([r["effective_audits"] for r in runs])), 2),
        "mean_licensed_steps": round(float(np.mean([r["licensed_steps"] for r in runs])), 2),
        "active_fraction": round(float(np.mean([r["active_fraction"] for r in runs])), 4),
        "mean_post_license_harm_steps": round(float(np.mean([r["post_license_harm_steps"] for r in runs])), 2),
        "mean_post_license_harm_regret": round(float(np.mean([r["post_license_harm_regret"] for r in runs])), 4),
        "wrongful_withdrawals": sum(r["wrongful_withdrawals"] for r in runs),
        "switch_eligible": len(sw_eligible),
        "switch_count": len(sw_finite),
        "switch_latency": sw_sum,
        "predicted_switch_mean_nb": pred_switch,
        "return_eligible": len(ret_eligible),
        "return_count": len(ret_finite),
        "return_latency": ret_sum,
        "predicted_return_mean_nb": pred_return,
        "mean_alpha_spent": round(float(np.mean([r["alpha_spent"] for r in runs])), 6),
        "status": status,
        "representative_trace": {
            "guard_issued": runs[0]["guard_issued"],
            "guard_released": runs[0]["guard_released"],
            "transitions_head": runs[0]["sample_transitions"],
        },
    }
    return csv_row, json_rec


def build_evidence(
    out_dir: Path,
    *,
    j01_protocol_path: Path,
    j02_scaling_path: Path,
    j03_null_path: Path,
    replicates: int = SIM_REPLICATES,
) -> dict[str, Any]:
    assert policies.DEFAULT == "direct" and policies.DEFAULT_STYLE == "mlp"
    out_dir.mkdir(parents=True, exist_ok=True)
    reg, reg_check = build_j04_seed_registry(
        j01_protocol_path=j01_protocol_path,
        j02_scaling_path=j02_scaling_path,
        j03_null_path=j03_null_path,
    )

    boundary = _verify_clean_boundary()
    n_star_tables = _build_n_star_tables()
    l_lo_table = _build_l_lo_table()
    faults = _run_fault_injection_checks()
    assert faults["all_passed"], f"fault injection failed: {faults}"

    csv_rows: list[dict[str, Any]] = []
    # Clean 149/150 boundary rows
    for n_key, st_label in (("n_149", "UNLICENSED"), ("n_150", "LICENSED")):
        b = boundary[n_key]
        csv_rows.append({
            "section": "clean_boundary",
            "regime": "clean_p0_0",
            "policy": f"MismatchMonitor_n{n_key[2:]}",
            "n_star_initial": 150,
            "q": "1.00",
            "pilot_p0": "0.000",
            "l_lo": "",
            "replicates": 1,
            "pre_qual_transitions": 0,
            "ordinary_paid_while_withdrawn": 0,
            "mean_audit_calls": n_key[2:],
            "mean_effective_audits": n_key[2:],
            "mean_licensed_steps": 0 if n_key == "n_149" else 1,
            "active_fraction": "",
            "mean_post_license_harm_steps": 0,
            "mean_post_license_harm_regret": "0.0000",
            "wrongful_withdrawals": 0,
            "switch_rate": "",
            "switch_med": "",
            "switch_q90": "",
            "switch_ci95_lo": "",
            "switch_ci95_hi": "",
            "return_rate": "",
            "return_med": "",
            "return_q90": "",
            "return_ci95_lo": "",
            "return_ci95_hi": "",
            "mean_alpha_spent": "0.050000",
            "status": f"{st_label}(U={b['upper']:.6f})",
        })

    regime_records: list[dict[str, Any]] = []
    policies_list = (
        "fixed_alpha_150",
        "exhaustion_global",
        "exhaustion_double_index",
        "elond_clamped",
    )
    regimes_seed = (
        ("stable", "J04-confirm-stable"),
        ("transient_disappear_reappear", "J04-confirm-transient"),
        ("permanent_reversal", "J04-confirm-reversal"),
    )
    for regime, seed_id in regimes_seed:
        rng = _rng_for(reg, seed_id)
        for pol in policies_list:
            crow, jrec = _run_regime_cell(rng, regime=regime, policy_name=pol, replicates=replicates)
            csv_rows.append(crow)
            regime_records.append(jrec)

    # Pilot p0 sensitivity rows (refusing >0.01 without lowering criteria)
    p0_rng = _rng_for(reg, "J04-confirm-pilot_p0")
    pilot_rows: list[dict[str, Any]] = []
    for p0 in (0.005, 0.01, 0.02, 0.05):
        crow, jrec = _run_regime_cell(
            p0_rng,
            regime="stable",
            policy_name="exhaustion_double_index",
            replicates=30,
            pilot_p0=p0,
        )
        csv_rows.append(crow)
        pilot_rows.append(jrec)

    # Pre-declared L_lo robustness rows
    for entry in l_lo_table["robustness_grid"]:
        if entry["n_star"] == 150 or entry["l_lo"] in (1000, 1700, 2000):
            csv_rows.append({
                "section": "l_lo_robustness",
                "regime": "design_grid",
                "policy": f"nstar_{entry['n_star']}",
                "n_star_initial": entry["n_star"],
                "q": _fmt_num(entry["selected_q"], 2) if entry["selected_q"] is not None else "",
                "pilot_p0": "0.000",
                "l_lo": entry["l_lo"],
                "replicates": 0,
                "pre_qual_transitions": 0,
                "ordinary_paid_while_withdrawn": 0,
                "mean_audit_calls": "",
                "mean_effective_audits": "",
                "mean_licensed_steps": "",
                "active_fraction": "",
                "mean_post_license_harm_steps": "",
                "mean_post_license_harm_regret": "",
                "wrongful_withdrawals": 0,
                "switch_rate": "",
                "switch_med": "",
                "switch_q90": "",
                "switch_ci95_lo": "",
                "switch_ci95_hi": "",
                "return_rate": "",
                "return_med": "",
                "return_q90": "",
                "return_ci95_lo": "",
                "return_ci95_hi": "",
                "mean_alpha_spent": "0.050000",
                "status": entry["status"],
            })

    csv_path = out_dir / "lease.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in csv_rows:
            writer.writerow(row)

    transitions_doc = {
        "schema": "clipr-j04-transitions/1",
        "node": "J04",
        "research_only": True,
        "default_policy": f"{policies.DEFAULT}/{policies.DEFAULT_STYLE}",
        "rq_defaults": {
            "RQ-15": "time_uniform_union_bound",
            "RQ-16": "exhaustion_plus_persistent_counters_p_pipe_alpha_0_05_elond_theta_ge_20",
            "RQ-17": "c_a_1_q_fixed_declared_l_lo_pilot_p0_le_0_01",
            "RQ-18": "G_a_plus_I_a_order_statistic_95_ci",
            "RQ-19": "K2_fine_key_no_generator_truth",
            "RQ-20": "fixed_c_half_bernstein_cusum_h_b",
        },
        "clean_boundary": boundary,
        "n_star_tables": n_star_tables,
        "l_lo_robustness": l_lo_table,
        "fault_injection_f1_f7": faults,
        "regime_results": regime_records,
        "pilot_p0_results": pilot_rows,
        "seed_registry": reg,
        "seed_registry_check": reg_check,
    }
    json_path = out_dir / "transitions.json"
    json_path.write_text(
        json.dumps(transitions_doc, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return {
        "lease_csv": str(csv_path),
        "lease_csv_bytes": csv_path.stat().st_size,
        "lease_csv_sha256": _sha256_file(csv_path),
        "transitions_json": str(json_path),
        "transitions_json_bytes": json_path.stat().st_size,
        "transitions_json_sha256": _sha256_file(json_path),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build J04 lease and transition evidence")
    ap.add_argument("--build-evidence", type=Path, required=True)
    ap.add_argument("--j01-protocol", type=Path, required=True)
    ap.add_argument("--j02-scaling", type=Path, required=True)
    ap.add_argument("--j03-null", type=Path, required=True)
    ap.add_argument("--replicates", type=int, default=SIM_REPLICATES)
    args = ap.parse_args(argv)
    summary = build_evidence(
        args.build_evidence,
        j01_protocol_path=args.j01_protocol,
        j02_scaling_path=args.j02_scaling,
        j03_null_path=args.j03_null,
        replicates=args.replicates,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
