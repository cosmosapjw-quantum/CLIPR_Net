"""G04 study: research-only CPU feedback controller on real QUARTZ 1.3.0 telemetry.

Runs strictly on CPU (``CUDA_VISIBLE_DEVICES=''``), reads ``QUARTZ_BIN`` without
modifying the QUARTZ directory, never commits ``.pt`` binaries, keeps
``policies.DEFAULT == 'direct'`` and ``DEFAULT_STYLE == 'mlp'`` unchanged, and
writes replayable evidence files:
- ``.tmp/rc2/G04/controller.json`` (deterministic non-timed record)
- ``.tmp/rc2/G04/cpu_trace.json`` (per-test trace + timed slice)
- ``.tmp/rc2/G04/rollouts.json`` (offline audit only)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clipr_net import __version__, policies, release
from clipr_net.contract import ContractError
from clipr_net.game_contract import (
    CachePartitionError,
    PartitionedGameCache,
    build_game_memo_key,
    canonical_path_key,
    canonical_rng_key,
)
from clipr_net.games import MNK
from clipr_net.quartz import QuartzServer
from clipr_net.quartz_cpu import (
    DEFAULT_AUTHORITY_MODE,
    FEATURE_NAMES,
    FEATURE_SCHEMA,
    DelayedAuditLedger,
    QuartzCpuController,
    TelemetryRecord,
    WithdrawalLeaseTracker,
    build_prefix_training_samples,
    enforce_path_safety_gate,
    load_controller_weights,
    save_controller_weights,
    train_cpu_controller,
    wilson_interval,
)

EVIDENCE_DIR = ROOT / ".tmp" / "rc2" / "G04"
SEED_DATA = 26040101
SEED_TRAIN = 26040201
SEED_QUARTZ = 26040301
SEED_RESET = 26040401
SEED_WITHDRAW = 26040501

TRANSPOSITION_PAIRS: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...] = (
    ((0, 4, 1), (1, 4, 0)),
    ((0, 4, 8), (8, 4, 0)),
    ((0, 4, 2, 1), (2, 1, 0, 4)),
    ((0, 1, 4, 3, 2), (2, 3, 4, 1, 0)),
    ((0, 4, 8, 2, 6), (6, 2, 8, 4, 0)),
    ((4, 0, 1, 2), (1, 2, 4, 0)),
    ((0, 4, 3, 6, 1), (1, 6, 3, 4, 0)),
    ((2, 4, 6), (6, 4, 2)),
    ((0, 2, 1, 3), (1, 3, 0, 2)),
    ((4, 2, 0, 6), (0, 6, 4, 2)),
    ((0, 1, 2, 4, 3), (2, 4, 0, 1, 3)),
    ((1, 0, 3, 4, 5), (3, 4, 1, 0, 5)),
)


def _board_key_from_moves(moves: tuple[int, ...] | list[int]) -> tuple[str, int, int]:
    game = MNK(3, 3, 3)
    state = game.initial()
    for mv in moves:
        state = game.play(state, int(mv))
    bkey = "".join(str(int(c)) for c in state) + f":p{int(game.mover(state))}"
    legal_count = int(np.sum(game.legal(state)))
    return bkey, legal_count, int(game.mover(state))


def _pcts(values_us: list[float]) -> dict[str, float | int]:
    arr = np.asarray(values_us, dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "p50_us": 0.0, "p95_us": 0.0, "p99_us": 0.0, "max_us": 0.0, "mean_us": 0.0}
    return {
        "n": int(arr.size),
        "p50_us": round(float(np.percentile(arr, 50)), 3),
        "p95_us": round(float(np.percentile(arr, 95)), 3),
        "p99_us": round(float(np.percentile(arr, 99)), 3),
        "max_us": round(float(np.max(arr)), 3),
        "mean_us": round(float(np.mean(arr)), 3),
    }


def _collect_quartz_games(
    server: QuartzServer,
    *,
    n_games: int = 32,
    seed: int = SEED_DATA,
    iters: int = 64,
) -> tuple[list[dict[str, Any]], list[float], int]:
    """Collect real QUARTZ 1.3.0 ``way='cpu'`` game trajectories with delayed receipts."""
    rng = np.random.default_rng(seed)
    game = MNK(3, 3, 3)
    records: list[dict[str, Any]] = []
    live_walls_ms: list[float] = []
    tick = 0
    for gi in range(n_games):
        gid = f"g{gi:03d}"
        state = game.initial()
        moves: list[int] = []
        game_rows: list[dict[str, Any]] = []
        server.configure("tictactoe", clear_cache=True)
        while game.outcome(state) is None:
            legal = np.flatnonzero(game.legal(state))
            if moves:
                resp = server.move(
                    "tictactoe",
                    way="cpu",
                    moves=list(moves),
                    iters=iters,
                    seed=SEED_QUARTZ + gi * 17 + len(moves),
                )
                live_walls_ms.append(float(resp.get("wall_ms", 0.0)))
                sims = int(resp.get("sims_total", 0))
                rv = float(resp.get("root_value", 0.0))
                es = bool(resp.get("early_stopped", False))
                b0_ov = bool(resp.get("block0_overrun", False))
                d_miss = bool(resp.get("deadline_miss", False))
                proposed = resp["move"]
                if (isinstance(proposed, bool) or not isinstance(proposed, (int, np.integer))
                        or int(proposed) not in legal):
                    raise ContractError("QUARTZ proposed an illegal move")
                bkey, leg_cnt, _ = _board_key_from_moves(moves)
                # Deterministic proxy wall time for reproducible non-timed training evidence.
                proxy_wall_ms = round(0.05 * sims, 4)
                game_rows.append(
                    {
                        "game_id": gid,
                        "issued_tick": tick,
                        "ply": len(moves),
                        "legal_count": leg_cnt,
                        "root_value": rv,
                        "sims_total": sims,
                        "early_stopped": es,
                        "block0_overrun": b0_ov,
                        "deadline_miss": d_miss,
                        "wall_ms": proxy_wall_ms,
                        "move_path": tuple(moves),
                        "board_key": bkey,
                        "requested_iters": iters,
                        "proposed_move": int(proposed),
                        "propensity": 1.0 / leg_cnt,
                    }
                )
                tick += 1
            act = int(legal[int(rng.integers(0, len(legal)))])
            if moves:
                # Labels describe the uniform rollout, not the engine recommendation.
                game_rows[-1]["chosen_move"] = act
            moves.append(act)
            state = game.play(state, act)
        # outcome is relative to the player to move at the terminal board.
        terminal_value = float(game.outcome(state))
        game_end_tick = tick
        for row in game_rows:
            rel_out = terminal_value * (-1) ** (len(moves) - row["ply"])
            delay = int((1, 2, 4)[(row["issued_tick"]) % 3])
            missing = bool(row["issued_tick"] % 5 == 4)
            abs_err = abs(rel_out - row["root_value"])
            # Terminal-outcome audit receipts are released strictly after game_end_tick.
            withdraw_lbl = 1 if (row["block0_overrun"] or row["deadline_miss"] or abs_err > 1.05) else 0
            stop_lbl = 1 if (row["early_stopped"] or abs(row["root_value"]) >= 0.75) else 0
            err_bit = 1 if abs_err > 0.90 else 0
            row.update(
                {
                    "game_end_tick": game_end_tick,
                    "release_tick": game_end_tick + delay,
                    "receipt_missing": missing,
                    "audit_withdraw_label": withdraw_lbl,
                    "audit_stop_label": stop_lbl,
                    "released_outcome": rel_out,
                    "audit_error_bit": err_bit,
                }
            )
            records.append(row)
    return records, live_walls_ms, tick


def _run_path_dependence(
    server: QuartzServer,
    ctrl_traj: QuartzCpuController,
    ctrl_markov: QuartzCpuController,
) -> dict[str, Any]:
    """Test (a): same board reached via different move paths."""
    quartz_intrinsic_diffs = 0
    traj_obs_diffs = 0
    traj_active_flips = 0
    traj_max_score_diff = 0.0
    traj_max_adj_val_diff = 0.0
    markov_max_score_diff = 0.0
    markov_flips = 0
    quartz_active_eval_flips = 0
    quartz_active_max_rv_diff = 0.0
    pair_rows: list[dict[str, Any]] = []

    # Verify G01 pathless aliasing is explicitly rejected and path-keyed memo separates paths.
    g01_cache = PartitionedGameCache(
        enabled=True,
        expected_rule_id="mnk_3x3_3",
        expected_weights_sha256=ctrl_traj.weights_sha256,
        expected_generation=0,
        expected_evaluator_id="g04_probe",
    )
    rkey = canonical_rng_key(SEED_QUARTZ, "path_probe", 0)
    b0, _, _ = _board_key_from_moves(TRANSPOSITION_PAIRS[0][0])
    pathless_blocked = False
    try:
        k_none = build_game_memo_key(
            state_key=b0.encode("utf-8"),
            path_key=None,
            rng_key=rkey,
            rule_id="mnk_3x3_3",
            weights_sha256=ctrl_traj.weights_sha256,
            generation=0,
            evaluator_id="g04_probe",
            history_dependent=False,
        )
        g01_cache.evaluate(k_none, lambda: {"v": 0.1}, observed_path=TRANSPOSITION_PAIRS[0][0])
        g01_cache.evaluate(k_none, lambda: {"v": 0.2}, observed_path=TRANSPOSITION_PAIRS[0][1])
    except CachePartitionError:
        pathless_blocked = True

    g01_sep_cache = PartitionedGameCache(
        enabled=True,
        history_dependent=True,
        expected_rule_id="mnk_3x3_3",
        expected_weights_sha256=ctrl_traj.weights_sha256,
        expected_generation=0,
        expected_evaluator_id="g04_probe",
    )
    ka = build_game_memo_key(
        state_key=b0.encode("utf-8"),
        path_key=canonical_path_key(TRANSPOSITION_PAIRS[0][0]),
        rng_key=rkey,
        rule_id="mnk_3x3_3",
        weights_sha256=ctrl_traj.weights_sha256,
        generation=0,
        evaluator_id="g04_probe",
        history_dependent=True,
    )
    kb = build_game_memo_key(
        state_key=b0.encode("utf-8"),
        path_key=canonical_path_key(TRANSPOSITION_PAIRS[0][1]),
        rng_key=rkey,
        rule_id="mnk_3x3_3",
        weights_sha256=ctrl_traj.weights_sha256,
        generation=0,
        evaluator_id="g04_probe",
        history_dependent=True,
    )
    va = g01_sep_cache.evaluate(ka, lambda: {"v": 0.25}, observed_path=TRANSPOSITION_PAIRS[0][0])
    vb = g01_sep_cache.evaluate(kb, lambda: {"v": -0.25}, observed_path=TRANSPOSITION_PAIRS[0][1])
    path_keyed_separated = (va["v"] != vb["v"]) and (len(g01_sep_cache) == 2)

    for idx, (pa, pb) in enumerate(TRANSPOSITION_PAIRS):
        ba, lega, ma = _board_key_from_moves(pa)
        bb, legb, mb = _board_key_from_moves(pb)
        assert ba == bb and ma == mb, f"pair {idx} is not a transposition"

        # Query real QUARTZ 1.3.0 at fixed iters=64 on both paths.
        server.configure("tictactoe", clear_cache=True)
        ra = server.move("tictactoe", way="cpu", moves=list(pa), iters=64, seed=SEED_QUARTZ + idx)
        server.configure("tictactoe", clear_cache=True)
        rb = server.move("tictactoe", way="cpu", moves=list(pb), iters=64, seed=SEED_QUARTZ + idx)
        q_same = (
            ra["move"] == rb["move"]
            and abs(float(ra["root_value"]) - float(rb["root_value"])) <= 1e-9
            and int(ra["sims_total"]) == int(rb["sims_total"])
        )
        if not q_same:
            quartz_intrinsic_diffs += 1

        def _replay_path(ctrl: QuartzCpuController, path: tuple[int, ...], mode: str, gid: str) -> Any:
            ctrl.reset_game(gid)
            ctrl.mode = mode
            ctrl.authority_restricted = False
            ctrl.restriction_reason = None
            dec = None
            for ply in range(1, len(path) + 1):
                prefix = path[:ply]
                bk, lg, _ = _board_key_from_moves(prefix)
                # Use the real QUARTZ evaluation at the transposition terminal;
                # use deterministic prefix proxy stats for earlier plies.
                if ply == len(path):
                    rv_use = float(ra["root_value"])
                    sims_use = int(ra["sims_total"])
                    es_use = bool(ra["early_stopped"])
                    ch_use = int(ra["move"])
                else:
                    rv_use = round(0.15 * ((prefix[-1] % 5) - 2), 4)
                    sims_use = 16 if (prefix[-1] % 2 == 0) else 64
                    es_use = bool(prefix[-1] % 2 == 0)
                    ch_use = int(path[ply])
                dec = ctrl.step(
                    {
                        "game_id": gid,
                        "issued_tick": ply - 1,
                        "ply": ply,
                        "legal_count": lg,
                        "root_value": rv_use,
                        "sims_total": sims_use,
                        "early_stopped": es_use,
                        "block0_overrun": False,
                        "deadline_miss": False,
                        "wall_ms": round(0.05 * sims_use, 4),
                        "move_path": prefix,
                        "board_key": bk,
                        "requested_iters": 64,
                        "chosen_move": ch_use,
                    },
                    requested_way="cpu",
                )
            return dec

        # Trajectory controller: observe_only preserves requested search parameters.
        oa = _replay_path(ctrl_traj, pa, "observe_only", f"pa_obs_{idx}")
        ob = _replay_path(ctrl_traj, pb, "observe_only", f"pb_obs_{idx}")
        if (oa.effective_way != ob.effective_way) or (oa.effective_iters != ob.effective_iters) or (
            abs(oa.adjusted_root_value - ob.adjusted_root_value) > 1e-9
        ):
            traj_obs_diffs += 1

        # Trajectory controller: diagnostic active path on identical board via pa vs pb.
        aa = _replay_path(ctrl_traj, pa, "active", f"pa_act_{idx}")
        ab = _replay_path(ctrl_traj, pb, "active", f"pb_act_{idx}")
        s_diff = max(abs(aa.withdraw_prob - ab.withdraw_prob), abs(aa.stop_prob - ab.stop_prob))
        v_diff = abs(aa.adjusted_root_value - ab.adjusted_root_value)
        traj_max_score_diff = max(traj_max_score_diff, s_diff)
        traj_max_adj_val_diff = max(traj_max_adj_val_diff, v_diff)
        d_flip = (aa.effective_action != ab.effective_action) or (aa.effective_iters != ab.effective_iters)
        if d_flip:
            traj_active_flips += 1

        # Markov-only control: history features strictly zeroed.
        ma_dec = _replay_path(ctrl_markov, pa, "active", f"pa_mk_{idx}")
        mb_dec = _replay_path(ctrl_markov, pb, "active", f"pb_mk_{idx}")
        mk_diff = max(
            abs(ma_dec.withdraw_prob - mb_dec.withdraw_prob),
            abs(ma_dec.stop_prob - mb_dec.stop_prob),
            abs(ma_dec.adjusted_root_value - mb_dec.adjusted_root_value),
        )
        markov_max_score_diff = max(markov_max_score_diff, mk_diff)
        if ma_dec.effective_action != mb_dec.effective_action:
            markov_flips += 1

        # Real QUARTZ 1.3.0 impact when prior path shifts active budget (8 vs 64 iters).
        server.configure("tictactoe", clear_cache=True)
        q_act_a = server.move("tictactoe", way="cpu", moves=list(pa), iters=8 if (pa[0] % 2 == 0) else 64, seed=SEED_QUARTZ + idx)
        server.configure("tictactoe", clear_cache=True)
        q_act_b = server.move("tictactoe", way="cpu", moves=list(pb), iters=8 if (pb[0] % 2 == 0) else 64, seed=SEED_QUARTZ + idx)
        q_rv_diff = abs(float(q_act_a["root_value"]) - float(q_act_b["root_value"]))
        quartz_active_max_rv_diff = max(quartz_active_max_rv_diff, q_rv_diff)
        q_flip = (q_act_a["move"] != q_act_b["move"]) or (q_rv_diff > 1e-6)
        if q_flip:
            quartz_active_eval_flips += 1

        pair_rows.append(
            {
                "pair": idx,
                "path_a": list(pa),
                "path_b": list(pb),
                "board_key": ba,
                "quartz_fixed64_same": q_same,
                "traj_score_diff": round(s_diff, 6),
                "traj_adj_val_diff": round(v_diff, 6),
                "traj_action_pair": [aa.effective_action, ab.effective_action],
                "markov_diff": round(mk_diff, 6),
                "quartz_budget_shift_moves": [int(q_act_a["move"]), int(q_act_b["move"])],
                "quartz_budget_shift_rv_diff": round(q_rv_diff, 6),
            }
        )

    audit = {
        "n_pairs": len(TRANSPOSITION_PAIRS),
        "quartz_fixed_iters_intrinsic_diffs": quartz_intrinsic_diffs,
        "g01_pathless_aliasing_blocked": pathless_blocked,
        "g01_path_keyed_separated": path_keyed_separated,
        "observe_only_search_param_diffs": traj_obs_diffs,
        "active_max_score_diff": round(traj_max_score_diff, 6),
        "active_max_adjusted_value_diff": round(traj_max_adj_val_diff, 6),
        "active_decision_flips": traj_active_flips,
        "markov_control_max_diff": round(markov_max_score_diff, 6),
        "markov_control_flips": markov_flips,
        "quartz_active_eval_flips": quartz_active_eval_flips,
        "quartz_active_max_rv_diff": round(quartz_active_max_rv_diff, 6),
        "pairs": pair_rows,
    }
    gate = enforce_path_safety_gate(ctrl_traj, audit)
    audit["safety_gate"] = gate
    return audit


def _run_new_game_reset(arch_cfg: dict[str, Any], tensors: dict[str, np.ndarray], records: list[dict[str, Any]]) -> dict[str, Any]:
    """Test (b): zero cross-game leakage after reset_game()."""
    by_game: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_game.setdefault(rec["game_id"], []).append(rec)
    gids = sorted(by_game.keys())
    n_pairs = min(16, len(gids) // 2)
    max_diff = 0.0
    leaks = 0
    steps_after_reset_nonzero = 0
    for i in range(n_pairs):
        prior = by_game[gids[2 * i]]
        target = by_game[gids[2 * i + 1]]
        c_poison = QuartzCpuController(arch_cfg, tensors, mode="observe_only", cpu_budget_us=500_000, rng_seed=SEED_RESET + i)
        # Feed heavily mutated/overrun prior game history and released audit errors.
        max_dirty_release = 0
        for j, rec in enumerate(prior):
            rel_t = int(rec["issued_tick"]) + 1
            max_dirty_release = max(max_dirty_release, rel_t)
            dirty = {
                **rec,
                "root_value": -0.99 if j % 2 == 0 else 0.99,
                "block0_overrun": True,
                "deadline_miss": True,
                "wall_ms": 19.5,
                "game_end_tick": max(int(rec.get("game_end_tick", rel_t)), rel_t),
                "release_tick": max(int(rec.get("game_end_tick", rel_t)), rel_t),
                "receipt_missing": False,
                "audit_error_bit": 1,
            }
            c_poison.ledger.record_issued(dirty)
            c_poison.step(dirty)
        c_poison.ledger.release_ready(max(max_dirty_release, max(int(r.get("game_end_tick", r["issued_tick"] + 1)) for r in prior)))
        assert c_poison.ledger.audit_err_ema > 0.0
        c_poison.reset_game(target[0]["game_id"], reset_audit_state=True)
        if c_poison.history_snapshot()["steps"] != 0 or c_poison.history_snapshot()["audit_err_ema"] != 0.0:
            steps_after_reset_nonzero += 1
        c_fresh = QuartzCpuController(arch_cfg, tensors, mode="observe_only", cpu_budget_us=500_000, rng_seed=SEED_RESET + i)
        c_fresh.reset_game(target[0]["game_id"], reset_audit_state=True)
        for rec in target:
            dp = c_poison.step(rec)
            df = c_fresh.step(rec)
            diff = max(
                abs(dp.withdraw_prob - df.withdraw_prob),
                abs(dp.stop_prob - df.stop_prob),
                abs(dp.value_residual - df.value_residual),
                abs(dp.adjusted_root_value - df.adjusted_root_value),
            )
            max_diff = max(max_diff, diff)
            if diff > 0.0 or dp.memo_key_digest != df.memo_key_digest:
                leaks += 1
    return {
        "n_pairs": n_pairs,
        "max_output_diff": max_diff,
        "cross_game_leaks": leaks,
        "steps_after_reset_nonzero": steps_after_reset_nonzero,
        "passed": bool(leaks == 0 and steps_after_reset_nonzero == 0 and max_diff == 0.0),
    }


def _run_delayed_censoring(records: list[dict[str, Any]], cutoff_tick: int) -> dict[str, Any]:
    """Test (c): delayed-feedback censoring, missing receipts, and future-tail invariance."""
    ledger = DelayedAuditLedger()
    subset = records[:80]
    for rec in subset:
        ledger.record_issued(rec)

    # Probe every record before its release_tick -> must stay censored.
    premature_released = 0
    for rec in subset:
        pre_tick = max(0, int(rec["release_tick"]) - 1)
        if pre_tick < int(rec["release_tick"]):
            out = ledger.read_outcome_at(int(rec["issued_tick"]), now_tick=pre_tick, game_id=str(rec["game_id"]))
            if out["released"]:
                premature_released += 1

    # Verify terminal release causality and zero unfinished-game admission at cutoff_tick.
    terminal_before_game_end = sum(
        1
        for r in records
        if int(r["release_tick"]) <= int(r["game_end_tick"]) or int(r["game_end_tick"]) <= int(r["issued_tick"])
    )
    unfinished_gids = {str(r["game_id"]) for r in records if int(r["game_end_tick"]) > cutoff_tick}
    unfinished_admitted = sum(
        1
        for r in records
        if str(r["game_id"]) in unfinished_gids
        and not r["receipt_missing"]
        and int(r["release_tick"]) <= cutoff_tick
    )

    # Verify cross-game same-tick read ambiguity fails closed and game_id separates receipts.
    col_ledger = DelayedAuditLedger()
    col_a = {**subset[0], "game_id": "col_a", "issued_tick": 0, "game_end_tick": 1, "release_tick": 2, "receipt_missing": False, "audit_error_bit": 1}
    col_b = {**subset[0], "game_id": "col_b", "issued_tick": 0, "game_end_tick": 1, "release_tick": 2, "receipt_missing": False, "audit_error_bit": 0}
    col_ledger.record_issued(col_a)
    col_ledger.record_issued(col_b)
    same_tick_collision_blocked = False
    try:
        col_ledger.read_outcome_at(0, now_tick=5)
    except ContractError:
        same_tick_collision_blocked = True
    ra = col_ledger.read_outcome_at(0, now_tick=5, game_id="col_a")
    rb = col_ledger.read_outcome_at(0, now_tick=5, game_id="col_b")
    same_tick_game_id_separated = (
        ra["released"] and rb["released"] and ra["audit_error_bit"] == 1 and rb["audit_error_bit"] == 0
    )

    # Verify G01 propensity positivity is never silently clamped.
    prop_ledger = DelayedAuditLedger(min_propensity=0.20)
    prop_ledger.record_issued({**subset[0], "game_id": "prop_bad", "issued_tick": 0, "game_end_tick": 1, "release_tick": 2, "receipt_missing": False, "propensity": 0.01, "audit_error_bit": 1})
    low_propensity_rejected = False
    try:
        prop_ledger.release_ready(5)
    except ContractError:
        low_propensity_rejected = True

    # Release strictly up to mid-horizon.
    mid_tick = subset[len(subset) // 2]["issued_tick"]
    ledger.release_ready(mid_tick)
    mid_stats = ledger.stats(now_tick=mid_tick)

    # Release through max release_tick and verify missing receipts never enter released_history.
    max_rel = max(int(r["release_tick"]) for r in subset)
    ledger.release_ready(max_rel)
    end_stats = ledger.stats(now_tick=max_rel)
    missing_leaked = sum(1 for r in ledger.released_history if r.receipt_missing)

    # Forbidden signal field rejection probes (6 distinct keys incl. nested).
    base = dict(subset[0])
    probes = [
        {**base, "unread_outcome": 1},
        {**base, "future_outcome": -1.0},
        {**base, "future_move": 4},
        {**base, "sibling_reward": 0.5},
        {**base, "oracle_value": 1.0},
        {**base, "hidden_state": 0},
    ]
    forbidden_rejected = 0
    for probe in probes:
        try:
            ledger.record_issued(probe)
        except ContractError:
            forbidden_rejected += 1

    # Causal prefix invariance: perturb EVERY record with release_tick > cutoff_tick or issued_tick >= cutoff_tick.
    _, _, meta_orig = build_prefix_training_samples(records, cutoff_tick=cutoff_tick)
    perturbed: list[dict[str, Any]] = []
    for rec in records:
        if rec["issued_tick"] >= cutoff_tick or int(rec["release_tick"]) > cutoff_tick or rec["receipt_missing"]:
            perturbed.append(
                {
                    **rec,
                    "released_outcome": -float(rec["released_outcome"]),
                    "audit_withdraw_label": 1 - int(rec["audit_withdraw_label"]),
                    "audit_stop_label": 1 - int(rec["audit_stop_label"]),
                    "audit_error_bit": 1 - int(rec["audit_error_bit"]),
                }
            )
        else:
            perturbed.append(dict(rec))
    _, _, meta_pert = build_prefix_training_samples(perturbed, cutoff_tick=cutoff_tick)
    prefix_invariant = meta_orig["dataset_sha256"] == meta_pert["dataset_sha256"]

    return {
        "subset_size": len(subset),
        "premature_released": premature_released,
        "missing_receipts_leaked": missing_leaked,
        "terminal_before_game_end": terminal_before_game_end,
        "unfinished_games_admitted": unfinished_admitted,
        "same_tick_collision_blocked": same_tick_collision_blocked,
        "same_tick_game_id_separated": same_tick_game_id_separated,
        "low_propensity_rejected": low_propensity_rejected,
        "mid_horizon_stats": mid_stats,
        "end_horizon_stats": end_stats,
        "forbidden_probes_total": len(probes),
        "forbidden_probes_rejected": forbidden_rejected,
        "cutoff_tick": cutoff_tick,
        "max_used_issued_tick": meta_orig["max_used_issued_tick"],
        "max_used_release_tick": meta_orig["max_used_release_tick"],
        "prefix_dataset_sha256": meta_orig["dataset_sha256"],
        "prefix_invariant_under_future_perturbation": prefix_invariant,
        "passed": bool(
            premature_released == 0
            and missing_leaked == 0
            and terminal_before_game_end == 0
            and unfinished_admitted == 0
            and same_tick_collision_blocked
            and same_tick_game_id_separated
            and low_propensity_rejected
            and forbidden_rejected == len(probes)
            and prefix_invariant
            and end_stats["missing_receipt_count"] > 0
        ),
    }


def _run_withdrawal_and_return(arch_cfg: dict[str, Any], tensors: dict[str, np.ndarray]) -> dict[str, Any]:
    """Test (d): wrongful withdrawal rate and return latency intervals across 40 episodes."""
    rng = np.random.default_rng(SEED_WITHDRAW)
    n_episodes = 40
    horizon = 40
    k_return = 5

    clean_tracker = WithdrawalLeaseTracker(clean_audits_to_return=k_return)
    clean_wrongful_episodes = 0
    clean_wrongful_entries = 0
    clean_total_ticks = 0

    fault_tracker = WithdrawalLeaseTracker(clean_audits_to_return=k_return)
    fault_detected_episodes = 0
    premature_returns = 0
    fault_total_wrongful_outside_burst = 0

    for ep in range(n_episodes):
        # 1) Clean/null regime: no true degradation, only bounded jitter in telemetry.
        ctrl = QuartzCpuController(arch_cfg, tensors, mode="active", cpu_budget_us=500_000, rng_seed=SEED_WITHDRAW + ep)
        ctrl.reset_game(f"clean_{ep}")
        clean_tracker.reset_episode()
        ep_wrongful = False
        for t in range(horizon):
            noisy_rv = float(np.clip(rng.normal(0.0, 0.35), -1.0, 1.0))
            rec = {
                "game_id": f"clean_{ep}",
                "issued_tick": t,
                "ply": t % 9,
                "legal_count": max(1, 9 - (t % 9)),
                "root_value": noisy_rv,
                "sims_total": 64,
                "early_stopped": bool(rng.random() < 0.25),
                "block0_overrun": False,
                "deadline_miss": False,
                "wall_ms": round(float(np.clip(rng.normal(2.0, 0.4), 0.2, 5.0)), 4),
                "move_path": tuple(int(x) for x in rng.integers(0, 9, size=max(1, t % 6))),
                "requested_iters": 64,
            }
            dec = ctrl.step(rec, requested_way="cpu")
            # Withdraw if controller emits withdraw OR spikes above conservative threshold.
            sig = (dec.advisory_action == "withdraw_to_direct") or (dec.withdraw_prob >= 0.55)
            st = clean_tracker.step(t, withdraw_signal=sig, fault_active=False, audit_released=(t % 2 == 0))
            if st["wrongful_withdrawal"]:
                clean_wrongful_entries += 1
                ep_wrongful = True
            clean_total_ticks += 1
        if ep_wrongful:
            clean_wrongful_episodes += 1
        clean_tracker.close_episode()

        # 2) Transient-degradation regime: fault burst on ticks 8..12, then clean recovery.
        ctrl_f = QuartzCpuController(arch_cfg, tensors, mode="active", cpu_budget_us=500_000, rng_seed=SEED_WITHDRAW + 100 + ep)
        ctrl_f.reset_game(f"fault_{ep}")
        fault_tracker.reset_episode()
        detected = False
        burst_end = 12
        burst_withdrawal_seen = False
        for t in range(horizon):
            in_burst = 8 <= t <= burst_end
            rec = {
                "game_id": f"fault_{ep}",
                "issued_tick": t,
                "ply": t % 9,
                "legal_count": max(1, 9 - (t % 9)),
                "root_value": -0.95 if in_burst else float(np.clip(rng.normal(0.1, 0.2), -1.0, 1.0)),
                "sims_total": 16 if in_burst else 64,
                "early_stopped": False,
                "block0_overrun": bool(in_burst),
                "deadline_miss": bool(in_burst),
                "wall_ms": 18.0 if in_burst else 2.0,
                "move_path": tuple(int(x) for x in rng.integers(0, 9, size=max(1, t % 6))),
                "requested_iters": 64,
            }
            dec = ctrl_f.step(rec, requested_way="cpu")
            # Safety trigger combines learned withdraw head and hard overrun telemetry.
            sig = (dec.advisory_action == "withdraw_to_direct") or bool(rec["block0_overrun"]) or bool(rec["deadline_miss"])
            st = fault_tracker.step(t, withdraw_signal=sig, fault_active=in_burst, audit_released=True)
            if in_burst and st["withdrawn"]:
                detected = True
                burst_withdrawal_seen = True
            if st["wrongful_withdrawal"]:
                fault_total_wrongful_outside_burst += 1
            if st["returned_to_active"] and burst_withdrawal_seen and t < burst_end + k_return:
                premature_returns += 1
        if detected:
            fault_detected_episodes += 1
        fault_tracker.close_episode()

    return {
        "n_episodes": n_episodes,
        "horizon_ticks": horizon,
        "clean_audits_to_return": k_return,
        "clean_regime": {
            "wrongful_withdrawal_episode_rate": wilson_interval(clean_wrongful_episodes, n_episodes),
            "wrongful_withdrawal_entry_count": clean_wrongful_entries,
            "total_ticks": clean_total_ticks,
            "return_latency_ticks": clean_tracker.latency_summary(coverage=0.95),
        },
        "transient_fault_regime": {
            "detected_episodes": wilson_interval(fault_detected_episodes, n_episodes),
            "wrongful_outside_burst": fault_total_wrongful_outside_burst,
            "premature_returns": premature_returns,
            "return_latency_ticks": fault_tracker.latency_summary(coverage=0.95),
        },
    }


def _run_cpu_budget_overrun(arch_cfg: dict[str, Any], tensors: dict[str, np.ndarray]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Test (e): fail-safe fallback to observe_only on CPU overrun, exception, and NaN."""
    sample = {
        "game_id": "ov0",
        "issued_tick": 0,
        "ply": 2,
        "legal_count": 7,
        "root_value": 0.1,
        "sims_total": 64,
        "early_stopped": False,
        "block0_overrun": False,
        "deadline_miss": False,
        "wall_ms": 2.0,
        "move_path": (0, 4),
        "board_key": "100020000:p1",
        "requested_iters": 64,
    }

    # 1) Tight live 1 us budget -> guaranteed live overrun and restriction after 2 consecutive misses.
    c_tight = QuartzCpuController(arch_cfg, tensors, mode="active", cpu_budget_us=1, max_consecutive_overruns=2, enable_memo=False)
    tight_decs = [c_tight.step({**sample, "issued_tick": i}) for i in range(4)]
    tight_all_bypassed = all(d.bypassed and d.effective_mode == "observe_only" and not d.applied_to_search for d in tight_decs)
    tight_restricted = c_tight.authority_restricted and c_tight.mode == "observe_only"

    # 2) Simulated overhead overrun (2000 us budget, 5000 us simulated).
    c_sim = QuartzCpuController(arch_cfg, tensors, mode="active", cpu_budget_us=2000, max_consecutive_overruns=1, enable_memo=False)
    d_sim = c_sim.step(sample, simulated_overhead_us=5000.0)
    sim_ok = d_sim.bypassed and d_sim.bypass_reason == "cpu_budget_overrun" and c_sim.authority_restricted

    # 3) Exception and NaN fault injection.
    c_flt = QuartzCpuController(arch_cfg, tensors, mode="active", cpu_budget_us=20000, enable_memo=False)
    d_exc = c_flt.step({**sample, "issued_tick": 0}, inject_fault="raise")
    d_nan = c_flt.step({**sample, "issued_tick": 1}, inject_fault="nan")
    fault_ok = (
        d_exc.bypassed and d_exc.bypass_reason == "inference_exception" and d_exc.effective_mode == "observe_only"
        and d_nan.bypassed and d_nan.bypass_reason == "non_finite_output" and d_nan.effective_mode == "observe_only"
    )

    # 4) Timed live inference latency slice (n=60) under 2000 us budget.
    c_lat = QuartzCpuController(arch_cfg, tensors, mode="observe_only", cpu_budget_us=2000, enable_memo=False)
    lat_us: list[float] = []
    for i in range(60):
        d = c_lat.step({**sample, "issued_tick": i, "ply": i % 9})
        lat_us.append(float(d.elapsed_us))

    deterministic = {
        "tight_1us_all_bypassed": tight_all_bypassed,
        "tight_1us_restricted_to_observe_only": tight_restricted,
        "tight_1us_overrun_count": c_tight.cpu_overrun_count,
        "simulated_overrun_bypass_ok": sim_ok,
        "simulated_overrun_reason": d_sim.bypass_reason,
        "fault_injection_bypass_ok": fault_ok,
        "fault_reasons": [d_exc.bypass_reason, d_nan.bypass_reason],
        "passed": bool(tight_all_bypassed and tight_restricted and sim_ok and fault_ok),
    }
    timed = {
        "controller_cpu_budget_us": 2000,
        "controller_step_latency": _pcts(lat_us),
        "controller_live_overruns": c_lat.cpu_overrun_count,
    }
    return deterministic, timed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=EVIDENCE_DIR)
    parser.add_argument("--quartz-bin", default=os.environ.get("QUARTZ_BIN", ""))
    args = parser.parse_args()

    qbin = str(args.quartz_bin)
    if not qbin or not os.path.isfile(qbin):
        raise SystemExit("QUARTZ_BIN must point to an executable mcts_demo binary")

    out_dir: Path = args.out_dir
    if out_dir.resolve().is_relative_to((ROOT / "production" / "evidence").resolve()):
        raise ValueError("G04 is frozen. Use a separate output directory.")
    out_dir.mkdir(parents=True, exist_ok=True)
    binary_sha256 = hashlib.sha256(Path(qbin).read_bytes()).hexdigest()

    t_start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="clipr-g04-") as td:
        with QuartzServer(qbin, cwd=td, timeout=15.0) as server:
            raw_info = dict(server.info or {})
            server_info = {
                "name": raw_info.get("name"),
                "version": raw_info.get("version"),
                "api_version": raw_info.get("api_version"),
            }
            records, live_walls_ms, total_ticks = _collect_quartz_games(server, n_games=32, seed=SEED_DATA, iters=64)
            cutoff_tick = int(total_ticks * 0.70)

            # Train primary trajectory controller strictly on past released receipts <= cutoff_tick.
            arch_cfg, tensors, train_meta = train_cpu_controller(
                records, cutoff_tick=cutoff_tick, seed=SEED_TRAIN, epochs=40, lr=0.03, hidden_dim=24, history_mode="trajectory",
            )
            # Rebuild deterministically in memory to verify canonical SHA-256 parity.
            arch_cfg_2, tensors_2, train_meta_2 = train_cpu_controller(
                records, cutoff_tick=cutoff_tick, seed=SEED_TRAIN, epochs=40, lr=0.03, hidden_dim=24, history_mode="trajectory",
            )
            rebuild_match = train_meta["weights_sha256"] == train_meta_2["weights_sha256"]
            with tempfile.NamedTemporaryFile(suffix=".clprcpu", delete=False) as tf:
                tmp_wt = Path(tf.name)
            try:
                saved = save_controller_weights(tmp_wt, arch_cfg, tensors)
                ld_cfg, ld_tens, ld_sha = load_controller_weights(tmp_wt)
                roundtrip_ok = (ld_sha == saved["weights_sha256"] == train_meta["weights_sha256"]) and (ld_cfg == arch_cfg) and all(
                    np.array_equal(ld_tens[k], tensors[k]) for k in tensors
                )
            finally:
                tmp_wt.unlink(missing_ok=True)

            # Train Markov-only control network (history slice zeroed).
            mk_cfg, mk_tensors, mk_meta = train_cpu_controller(
                records, cutoff_tick=cutoff_tick, seed=SEED_TRAIN, epochs=40, lr=0.03, hidden_dim=24, history_mode="markov_only",
            )

            ctrl_traj = QuartzCpuController(arch_cfg, tensors, cpu_budget_us=500_000, rng_seed=SEED_TRAIN)
            ctrl_markov = QuartzCpuController(mk_cfg, mk_tensors, history_mode="markov_only", cpu_budget_us=500_000, rng_seed=SEED_TRAIN)
            assert ctrl_traj.mode == DEFAULT_AUTHORITY_MODE == "observe_only"

            path_audit = _run_path_dependence(server, ctrl_traj, ctrl_markov)
            reset_audit = _run_new_game_reset(arch_cfg, tensors, records)
            censor_audit = _run_delayed_censoring(records, cutoff_tick)
            withdraw_audit = _run_withdrawal_and_return(arch_cfg, tensors)
            overrun_det, overrun_timed = _run_cpu_budget_overrun(arch_cfg, tensors)

    total_wall_ms = round((time.perf_counter() - t_start) * 1000.0, 3)

    prefix = [r for r in records if not r["receipt_missing"] and r["release_tick"] <= cutoff_tick]
    controller_payload = {
        "schema": "clipr-g04-controller/2",
        "node": "G04",
        "clipr_version": __version__,
        "defaults": {"policy": policies.DEFAULT, "style": policies.DEFAULT_STYLE},
        "authority_policy": {
            "declared_default_mode": DEFAULT_AUTHORITY_MODE,
            "effective_default_mode": path_audit["safety_gate"]["effective_mode"],
            "authority_restricted": path_audit["safety_gate"]["authority_restricted"],
            "restriction_reason": path_audit["safety_gate"]["restriction_reason"],
            "active_authority_promoted": False,
        },
        "server_identity": {
            "binary_name": "mcts_demo",
            "binary_sha256": binary_sha256,
            "server_info": server_info,
            "way": "cpu",
            "observer_kind": "stat",
            "external_observer_loaded": False,
        },
        "feature_schema": FEATURE_SCHEMA,
        "feature_names": list(FEATURE_NAMES),
        "arch_cfg": arch_cfg,
        "training": {
            **train_meta,
            "withdraw_label_base_rate": round(float(np.mean([r["audit_withdraw_label"] for r in records])), 6),
            "stop_label_base_rate": round(float(np.mean([r["audit_stop_label"] for r in records])), 6),
            "rollout_action_policy": "uniform_random_legal_off_policy",
            "outcome_frame": "player_to_move_at_issue",
            "actual_action_field": "chosen_move",
            "engine_proposal_field": "proposed_move",
            "proposal_not_played": sum(r["chosen_move"] != r["proposed_move"] for r in records),
            "prefix_proposal_not_played": sum(r["chosen_move"] != r["proposed_move"] for r in prefix),
            "rebuild_sha256_match": rebuild_match,
            "canonical_roundtrip_ok": roundtrip_ok,
            "no_pt_binary_committed": True,
        },
        "markov_control_training": {
            "weights_sha256": mk_meta["weights_sha256"],
            "param_count": mk_meta["param_count"],
            "final_loss": mk_meta["final_loss"],
            "used_samples": mk_meta["training_data"]["used_samples"],
        },
        "seeds": {
            "data_seed": SEED_DATA,
            "train_seed": SEED_TRAIN,
            "quartz_seed_base": SEED_QUARTZ,
            "reset_seed_base": SEED_RESET,
            "withdraw_seed_base": SEED_WITHDRAW,
        },
        "summary": {
            "total_collected_ticks": total_ticks,
            "cutoff_tick": cutoff_tick,
            "path_contaminated": path_audit["safety_gate"]["contaminated"],
            "active_decision_flips": path_audit["active_decision_flips"],
            "quartz_active_eval_flips": path_audit["quartz_active_eval_flips"],
            "markov_control_flips": path_audit["markov_control_flips"],
            "g01_pathless_aliasing_blocked": path_audit["g01_pathless_aliasing_blocked"],
            "new_game_reset_passed": reset_audit["passed"],
            "delayed_censoring_passed": censor_audit["passed"],
            "cpu_overrun_fallback_passed": overrun_det["passed"],
            "clean_wrongful_withdrawal_episode_rate": withdraw_audit["clean_regime"]["wrongful_withdrawal_episode_rate"],
            "fault_return_latency_ticks": withdraw_audit["transient_fault_regime"]["return_latency_ticks"],
        },
    }

    trace_payload = {
        "schema": "clipr-g04-cpu-trace/1",
        "node": "G04",
        "path_dependence": path_audit,
        "new_game_reset": reset_audit,
        "delayed_censoring": censor_audit,
        "withdrawal_and_return": withdraw_audit,
        "cpu_budget_overrun": overrun_det,
        "timed_measurements": {
            "quartz_cpu_wall_ms": _pcts([w * 1000.0 for w in live_walls_ms]),
            **overrun_timed,
            "total_study_wall_ms": total_wall_ms,
        },
    }
    # Relabel unit cleanly for quartz_cpu_wall_ms (values were multiplied to us for _pcts).
    q_us = trace_payload["timed_measurements"]["quartz_cpu_wall_ms"]
    trace_payload["timed_measurements"]["quartz_cpu_wall_ms"] = {
        "n": q_us["n"],
        "p50_ms": round(float(q_us["p50_us"]) / 1000.0, 4),
        "p95_ms": round(float(q_us["p95_us"]) / 1000.0, 4),
        "p99_ms": round(float(q_us["p99_us"]) / 1000.0, 4),
        "max_ms": round(float(q_us["max_us"]) / 1000.0, 4),
        "mean_ms": round(float(q_us["mean_us"]) / 1000.0, 4),
    }

    # Offline review data are never inputs to prediction. Preserve enough to replay
    # each game and independently derive the outcome and the training target matrix.
    raw = json.dumps(records, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    (out_dir / "rollouts.json").write_bytes(raw)
    controller_payload["rollouts_sha256"] = hashlib.sha256(raw).hexdigest()
    (out_dir / "controller.json").write_text(json.dumps(controller_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out_dir / "cpu_trace.json").write_text(json.dumps(trace_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "weights_sha256": train_meta["weights_sha256"],
        "rebuild_match": rebuild_match,
        "roundtrip_ok": roundtrip_ok,
        "path_contaminated": path_audit["safety_gate"]["contaminated"],
        "effective_mode": path_audit["safety_gate"]["effective_mode"],
        "restriction_reason": path_audit["safety_gate"]["restriction_reason"],
        "reset_ok": reset_audit["passed"],
        "censor_ok": censor_audit["passed"],
        "overrun_ok": overrun_det["passed"],
        "bytes": {
            "controller.json": (out_dir / "controller.json").stat().st_size,
            "cpu_trace.json": (out_dir / "cpu_trace.json").stat().st_size,
        },
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
