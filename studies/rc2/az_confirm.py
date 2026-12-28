"""RC2 A1 general-game self-play confirmation suite.

Runs all N=6 independent L1 CPU training seeds (and N=4 CUDA seeds strictly
when the two-step GPU-Idle Gate confirms exclusive idle hardware) charging
100% of self-play, training, encoding, caching, and PUCT search against both
``uniform_puct`` and ``heuristic_ab`` using paired identical openings and
alternating colors across:

- in-distribution: ``mnk_4x4_3``, ``ring_6``
- held-out unseen sizes/rules: ``mnk_4x4_3_blocked``, ``mnk_5x5_4``, ``ring_8``
- strictly excluded diagnostic control: ``mnk_3x3_3_diagnostic``

Reuses ``studies.games.az_general.WallBudget`` (F5 completed-pair-only
allocation, zero projected moves) and ``studies.rc2.budget_meter``
(``TotalComputeLedger`` covering all 14 Section 5 cost phases,
``evaluate_timing_ratio_gate``, ``collect_versions_and_defaults``,
``peak_rss_mib``). Out-of-band equal-wall-time runs outside ``[0.95, 1.05]``
are retained and labeled ``cost_curve_only`` /
``time_unmatched_invalid_for_superiority``.

Also reports fixed-simulation (``sims=32``) diagnostics, training-seed cluster
CIs with Holm-Bonferroni multiplicity correction, and value Brier/ECE
calibration. Writes replayable ``arena.jsonl`` (full opening and move lists)
plus compact ``summary.json`` under ``production/rc2/validation/A1/``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as scipy_stats

from clipr_net import policies
from clipr_net.game_contract import (
    ContractRegistry,
    GuardedGameEvaluator,
    PartitionedGameCache,
    SelfPlayStepSignal,
    canonical_rng_key,
)
from clipr_net.games import MNK, Ring, solve
from clipr_net.search import Search
from studies.followup.root_value import timed_players, attribute
from studies.games.az_general import (
    C_PUCT,
    EQ_WALL_CPU_PAIRS,
    EQ_WALL_CUDA_PAIRS,
    EQ_WALL_GAME_NAMES,
    EQ_WALL_MOVE_CAP_S,
    EVAL_NON_DIAG_NAMES,
    FIXED_SIMS_MAIN,
    MODEL_CHANNELS,
    REPLAY_BUFFER_GENS,
    SELFPLAY_DIRICHLET_ALPHA_MNK,
    SELFPLAY_DIRICHLET_ALPHA_RING,
    SELFPLAY_DIRICHLET_EPS,
    SELFPLAY_GAMES_PER_GEN,
    SELFPLAY_GENERATIONS,
    SELFPLAY_SIMS,
    SELFPLAY_TEMP_PLIES,
    SPEC_BY_NAME,
    TRAIN_BATCH_SIZE,
    TRAIN_EPOCHS_PER_GEN,
    TRAIN_GAME_NAMES,
    TRAIN_LR,
    TRAIN_WEIGHT_DECAY,
    WALL_TOLERANCE,
    WallBudget,
    _augment_mnk_d4,
    _augment_ring_cyclic,
    _build_guarded_eval,
    _make_net,
    _make_raw_net_fn,
    _mnk_heuristic,
    _net_weights_sha,
    _play_paired_matchup,
    _ring_heuristic,
    build_registry,
    calibration_metrics,
    encode_input,
    heuristic_ab_action,
    make_game,
    minimax_action,
    paired_stats,
    sample_paired_openings,
    uniform_eval_factory,
)
from studies.rc2.budget_meter import (
    INVALID_SUPERIORITY_STATUS,
    LOCK_RELPATH,
    REPO_ROOT,
    SECTION5_PHASES,
    TotalComputeLedger,
    collect_versions_and_defaults,
    evaluate_timing_ratio_gate,
    peak_rss_mib,
    probe_cuda_exclusivity,
    sha256_file,
    sha256_json,
)

NODE_ID = "A1"
ARENA_SCHEMA = "clipr-rc2-a1-arena/1"
SUMMARY_SCHEMA = "clipr-rc2-a1-summary/1"
DIAG_GAME_NAME = "mnk_3x3_3_diagnostic"
IN_DIST_GAMES: tuple[str, ...] = ("mnk_4x4_3", "ring_6")
HELD_OUT_GAMES: tuple[str, ...] = ("mnk_5x5_4", "mnk_4x4_3_blocked", "ring_8")
OPPONENTS: tuple[str, ...] = ("uniform_puct", "heuristic_ab")
FIXED_SIMS_PAIRS_PER_SEED = 6
DIAG_PAIRS_PER_SEED = 6
CUDA_DEFERRED_STATUS = "deferred_external_gpu_occupied"
COST_CURVE_ONLY_MODE = "cost_curve_only"
MATCHED_MODE = "matched_equal_wall_time"
DEFAULT_ARENA_PATH = REPO_ROOT / "production" / "rc2" / "validation" / "A1" / "arena.jsonl"
DEFAULT_SUMMARY_PATH = REPO_ROOT / "production" / "rc2" / "validation" / "A1" / "summary.json"
MAX_AB_DEPTH = 30
_CODE_FILES: tuple[str, ...] = (
    "studies/rc2/az_confirm.py",
    "studies/followup/root_value.py",
    "studies/games/az_general.py",
    "studies/rc2/budget_meter.py",
    "src/clipr_net/search.py",
    "src/clipr_net/games.py",
    "src/clipr_net/game_contract.py",
)


class _ABTimeout(Exception):
    """Internal control-flow signal when iterative-deepening alpha-beta hits deadline."""


def _sanitize_project_name(raw_proc: str) -> str:
    low = raw_proc.lower()
    for known in ("quartz_v13_20261220", "mosaic-ode", "mosaic_ode", "clipr_net"):
        if known in low:
            return known
    return Path(raw_proc).name if raw_proc else "unknown"


def probe_gpu_idle_gate(wait_s: float = 5.0, *, max_retries: int = 3) -> dict[str, Any]:
    """Run two nvidia-smi checks ``wait_s`` apart with passive retry for transient spikes."""
    for attempt in range(max_retries + 1):
        checks: list[dict[str, Any]] = []
        for idx in range(2):
            if idx > 0 and wait_s > 0.0:
                time.sleep(wait_s)
            entry: dict[str, Any] = {
                "check_index": idx + 1,
                "nvidia_smi_ok": False,
                "gpu_name": None,
                "utilization_gpu_pct": None,
                "memory_used_mib": None,
                "memory_total_mib": None,
                "compute_apps": [],
                "idle": False,
            }
            try:
                gproc = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                aproc = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-compute-apps=pid,process_name,used_memory",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                if gproc.returncode == 0 and gproc.stdout.strip() and aproc.returncode == 0:
                    cols = [c.strip() for c in gproc.stdout.strip().splitlines()[0].split(",")]
                    if len(cols) >= 4:
                        util = int(float(cols[1]))
                        mem_used = int(float(cols[2]))
                        mem_total = int(float(cols[3]))
                        apps: list[dict[str, Any]] = []
                        for line in aproc.stdout.splitlines():
                            s = line.strip()
                            if not s:
                                continue
                            ac = [c.strip() for c in s.split(",")]
                            if len(ac) >= 3:
                                apps.append(
                                    {
                                        "pid": int(float(ac[0])),
                                        "project": _sanitize_project_name(ac[1]),
                                        "process_basename": Path(ac[1]).name if ac[1] else "unknown",
                                        "used_memory_mib": int(float(ac[2])),
                                    }
                                )
                        entry.update(
                            {
                                "nvidia_smi_ok": True,
                                "gpu_name": cols[0],
                                "utilization_gpu_pct": util,
                                "memory_used_mib": mem_used,
                                "memory_total_mib": mem_total,
                                "compute_apps": apps,
                                "idle": (len(apps) == 0 and util <= 5 and mem_used < 500),
                            }
                        )
            except (OSError, subprocess.TimeoutExpired, ValueError):
                pass
            checks.append(entry)
        gate_passed = len(checks) == 2 and all(c["idle"] for c in checks)
        if gate_passed or attempt >= max_retries or wait_s <= 0.0:
            return {
                "checks": checks,
                "attempt": attempt + 1,
                "wait_seconds_between_checks": float(wait_s),
                "gate_passed": gate_passed,
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
                "external_jobs_interrupted": False,
            }
        time.sleep(wait_s)
    raise AssertionError("unreachable")


def load_a1_lock(lock_path: Path | None = None) -> dict[str, Any]:
    """Load and validate A1 seed pools and confirmatory thresholds from L1 lock."""
    path = lock_path if lock_path is not None else (REPO_ROOT / LOCK_RELPATH)
    lock = json.loads(path.read_text(encoding="utf-8"))
    a1_seeds = lock["seed_pools"][NODE_ID]
    proto = lock["protocol"]
    cpu_train = [int(x) for x in a1_seeds["cpu_train_seeds"]]
    cpu_eval = [int(x) for x in a1_seeds["cpu_eval_seeds"]]
    cuda_train = [int(x) for x in a1_seeds["cuda_train_seeds"]]
    cuda_eval = [int(x) for x in a1_seeds["cuda_eval_seeds"]]
    opening_seeds = [int(x) for x in a1_seeds["opening_sample_seeds"]]
    if len(cpu_train) != 6 or len(cpu_eval) != 6:
        raise ValueError("L1 lock requires 6 CPU train/eval seeds for A1")
    if len(cuda_train) != 4 or len(cuda_eval) != 4:
        raise ValueError("L1 lock requires 4 CUDA train/eval seeds for A1")
    if len(opening_seeds) != len(EVAL_NON_DIAG_NAMES):
        raise ValueError("L1 lock opening_sample_seeds count must match EVAL_NON_DIAG_NAMES")
    return {
        "lock_sha256": sha256_file(path),
        "cpu_train_seeds": cpu_train,
        "cpu_eval_seeds": cpu_eval,
        "cuda_train_seeds": cuda_train,
        "cuda_eval_seeds": cuda_eval,
        "opening_sample_seeds": opening_seeds,
        "diagnostic_excluded_seed": int(a1_seeds["diagnostic_excluded_seed"]),
        "bootstrap_seed": int(a1_seeds["bootstrap_seed"]),
        "bootstrap_resamples": int(proto["multiplicity"]["bootstrap_resamples"]),
        "holm_bonferroni_alpha": float(proto["multiplicity"]["holm_bonferroni_alpha"]),
        "simultaneous_ci_level": float(proto["multiplicity"]["simultaneous_ci_level"]),
        "delta_min_score_rate": float(proto["delta_min"][NODE_ID]["value"]),
        "median_ratio_max": float(proto["timing_validity_gates"]["median_ratio_max"]),
        "p90_ratio_max": float(proto["timing_validity_gates"]["p90_ratio_max"]),
    }


def _round_floats(val: Any, digits: int = 8) -> Any:
    if isinstance(val, float):
        return round(val, digits) if math.isfinite(val) else None
    if isinstance(val, dict):
        return {k: _round_floats(v, digits) for k, v in val.items()}
    if isinstance(val, list):
        return [_round_floats(v, digits) for v in val]
    return val


def _alphabeta_timed(
    game: MNK | Ring,
    state: tuple[int, ...],
    depth: int,
    alpha: float,
    beta: float,
    is_mnk: bool,
    deadline: float,
    cutoff_box: list[bool],
) -> float:
    if time.perf_counter() >= deadline:
        raise _ABTimeout()
    out = game.outcome(state)
    if out is not None:
        return float(out) * (10.0 + float(depth))
    if depth == 0:
        cutoff_box[0] = True
        return _mnk_heuristic(game, state) if is_mnk else _ring_heuristic(game, state)
    legal = np.flatnonzero(game.legal(state))
    best = -1e9
    for a_np in legal:
        nxt = game.play(state, int(a_np))
        val = -_alphabeta_timed(game, nxt, depth - 1, -beta, -alpha, is_mnk, deadline, cutoff_box)
        if val > best:
            best = val
        if best > alpha:
            alpha = best
        if alpha >= beta:
            break
    return best


def heuristic_ab_iterative_action(
    game: MNK | Ring,
    state: tuple[int, ...],
    seconds: float,
    max_depth: int = MAX_AB_DEPTH,
) -> tuple[int, int, bool]:
    """Productive iterative-deepening alpha-beta with a hard wall-time deadline.

    Never sleeps or spins: stops early if the entire subtree is solved to
    terminal outcomes without hitting any heuristic leaf cutoff.
    Returns ``(action, completed_depth, exact_subtree)``.
    """
    t0 = time.perf_counter()
    deadline = t0 + max(1e-6, float(seconds))
    is_mnk = isinstance(game, MNK)
    legal = [int(a) for a in np.flatnonzero(game.legal(state))]
    if not legal:
        raise RuntimeError("no legal actions available")
    if len(legal) == 1:
        return legal[0], 0, True
    for a in legal:
        if game.outcome(game.play(state, a)) == -1.0:
            return a, 1, True

    best_a = legal[0]
    ordered = list(legal)
    completed_depth = 0
    exact_solved = False

    for depth in range(1, max_depth + 1):
        if depth > 1 and time.perf_counter() >= deadline:
            break
        cutoff_box = [False]
        scored: list[tuple[float, int]] = []
        try:
            iter_best_a = ordered[0]
            iter_best_v = -1e9
            for a in ordered:
                nxt = game.play(state, a)
                val = -_alphabeta_timed(
                    game, nxt, depth - 1, -1e9, 1e9, is_mnk, deadline, cutoff_box
                )
                scored.append((val, a))
                if val > iter_best_v:
                    iter_best_v = val
                    iter_best_a = a
        except _ABTimeout:
            break
        best_a = iter_best_a
        completed_depth = depth
        ordered = [a for _, a in sorted(scored, key=lambda item: (-item[0], item[1]))]
        if not cutoff_box[0]:
            exact_solved = True
            break
    return best_a, completed_depth, exact_solved


def make_openings_for_seed(
    game_name: str,
    game: MNK | Ring,
    opening_seed: int,
    eval_seed: int,
    n_pairs: int,
) -> list[tuple[int, ...]]:
    """Derive independent paired openings from L1 opening and eval seeds."""
    ss = np.random.SeedSequence([int(opening_seed), int(eval_seed), sum(ord(c) for c in game_name)])
    return sample_paired_openings(game, np.random.default_rng(ss), n_pairs)


def _record_unused_phases(ledger: TotalComputeLedger) -> None:
    """Explicitly mark non-AZ Section 5 phases as zero-work without fake timing."""
    for phase_name in (
        "propose_align",
        "graph_attention",
        "interact_reconstruct",
        "crossfit_stat",
        "external_controller",
        "withdraw_switch_reentry",
    ):
        with ledger.phase(phase_name, rows=0, work_units=0):
            pass


def _wait_cuda_exclusivity(torch_mod: Any, device: Any, *, max_wait_s: float = 6.0) -> dict[str, Any]:
    """Wait briefly for nvidia-smi rolling util to decay after our own CUDA kernels."""
    torch_mod.cuda.synchronize(device)
    deadline = time.monotonic() + max_wait_s
    while True:
        info = probe_cuda_exclusivity()
        if info.get("exclusive_idle", False) or int(info.get("concurrent_app_count", 0)) > 0:
            return info
        if time.monotonic() >= deadline:
            return info
        time.sleep(1.0)


def train_one_seed_metered(
    seed: int,
    device_str: str,
    registry: ContractRegistry,
    *,
    record_games: bool = True,
) -> dict[str, Any]:
    """Train one independent AZ seed with full Section 5 B1 cost metering."""
    import torch

    if device_str == "cuda":
        torch.use_deterministic_algorithms(True)
    else:
        torch.set_num_threads(1)
    device = torch.device(device_str)
    cuda_excl = _wait_cuda_exclusivity(torch, device) if device.type == "cuda" else None
    ledger = TotalComputeLedger(
        device=device_str,
        gap_tolerance_ms=10.0,
        mandatory_phases=SECTION5_PHASES,
        use_cuda_events=(device.type == "cuda"),
        require_exclusive_cuda=(device.type == "cuda"),
        cuda_exclusivity=cuda_excl,
    )
    ledger.start()
    t_train_start = time.perf_counter()

    with ledger.phase("init_train", rows=1, work_units=1):
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        net = _make_net(torch, MODEL_CHANNELS).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=TRAIN_LR, weight_decay=TRAIN_WEIGHT_DECAY)
        np_rng = np.random.default_rng(seed)
        games = {name: make_game(name) for name in TRAIN_GAME_NAMES}
        buffers: dict[str, deque[list[tuple[np.ndarray, np.ndarray, float]]]] = {
            name: deque(maxlen=REPLAY_BUFFER_GENS) for name in TRAIN_GAME_NAMES
        }

    _record_unused_phases(ledger)

    gen_logs: list[dict[str, Any]] = []
    selfplay_records: list[dict[str, Any]] = []
    contract_steps = 0
    contract_violations = 0
    total_memo_hits = 0
    total_memo_misses = 0
    pure_checks_ok = 0
    pure_checks_total = 0

    for gen in range(SELFPLAY_GENERATIONS):
        with ledger.phase("init_train", rows=1, work_units=1):
            net.eval()
            wd = _net_weights_sha(net)
            gen_outcomes: dict[str, list[float]] = {}
            gen_positions: dict[str, int] = {}

        for name in TRAIN_GAME_NAMES:
            with ledger.phase("memory_cache", rows=1, work_units=1):
                game = games[name]
                spec = SPEC_BY_NAME[name]
                contract = registry.get_self_play(spec.contract_id)
                raw_fn = _make_raw_net_fn(torch, game, spec, net, device)
                cache = PartitionedGameCache(
                    capacity=32768,
                    enabled=True,
                    history_dependent=False,
                    expected_rule_id=spec.rule_id,
                    expected_weights_sha256=wd,
                    expected_generation=gen,
                    expected_evaluator_id="az_selfplay",
                )
                rk = canonical_rng_key(seed, f"sp_{name}", gen)
                gev = GuardedGameEvaluator(
                    game,
                    raw_fn,
                    contract=contract,
                    evaluator_id="az_selfplay",
                    weights_sha256=wd,
                    generation=gen,
                    rng_key=rk,
                    cache=cache,
                    pure_evaluator=raw_fn,
                )
                srch = Search(game, gev, c_puct=C_PUCT)
                gen_samples: list[tuple[np.ndarray, np.ndarray, float]] = []
                outcomes_list: list[float] = []
                alpha = SELFPLAY_DIRICHLET_ALPHA_MNK if spec.family == "mnk" else SELFPLAY_DIRICHLET_ALPHA_RING

            for g_idx in range(SELFPLAY_GAMES_PER_GEN):
                g_cpu0 = time.process_time_ns()
                g_t0 = time.perf_counter_ns()
                sp_exp_ns = 0
                sp_exp_cpu = 0
                sp_exp_rows = 0
                sp_ref_ns = 0
                sp_ref_cpu = 0
                sp_ref_work = 0
                sp_ref_rows = 0
                sp_enc_rows = 1
                sp_enc_work = 1
                sp_ev0 = None
                sp_ev1 = None
                if ledger.use_cuda_events:
                    sp_ev0 = torch.cuda.Event(enable_timing=True)
                    sp_ev1 = torch.cuda.Event(enable_timing=True)
                    sp_ev0.record()
                state = game.initial()
                traj: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, tuple[int, ...]]] = []
                moves: list[int] = []
                out = game.outcome(state)
                while True:
                    if out is not None:
                        sp_enc_rows += len(traj)
                        sp_enc_work += len(traj)
                        term_ply = len(moves)
                        first_result = float(out) if term_ply % 2 == 0 else -float(out)
                        outcomes_list.append(first_result)
                        for ply, (enc3, enc4, leg, pi, _act, obs_acts) in enumerate(traj):
                            z = first_result if ply % 2 == 0 else -first_result
                            sig = SelfPlayStepSignal(
                                game_id=f"s{seed}_g{gen}_{name}_{g_idx}",
                                ply=ply,
                                observation=enc3,
                                legal_mask=leg,
                                policy_target=pi,
                                outcome=z,
                                terminal_ply=term_ply,
                                observed_at_ply=term_ply,
                                observed_actions=obs_acts,
                            )
                            try:
                                contract.validate_step(sig)
                                contract_steps += 1
                            except Exception:
                                contract_violations += 1
                                raise
                            if spec.family == "mnk":
                                gen_samples.extend(_augment_mnk_d4(enc4, pi, z))
                            else:
                                gen_samples.extend(_augment_ring_cyclic(enc4, pi, z))
                        if record_games:
                            selfplay_records.append(
                                {
                                    "record_type": "selfplay_game",
                                    "phase": "selfplay",
                                    "device": device_str,
                                    "seed": int(seed),
                                    "gen": int(gen),
                                    "game": name,
                                    "game_idx": int(g_idx),
                                    "first_result": float(first_result),
                                    "plies": int(term_ply),
                                    "moves": list(moves),
                                }
                            )
                        break

                    c0 = time.process_time_ns()
                    t0 = time.perf_counter_ns()
                    prior_det, _ = gev(state)
                    leg = game.legal(state)
                    legal_idx = np.flatnonzero(leg)
                    noise = np_rng.dirichlet([alpha] * len(legal_idx))
                    noised = np.zeros_like(prior_det)
                    for pos_i, act_i in enumerate(legal_idx):
                        noised[act_i] = (
                            (1.0 - SELFPLAY_DIRICHLET_EPS) * prior_det[act_i]
                            + SELFPLAY_DIRICHLET_EPS * noise[pos_i]
                        )
                    noised = noised / noised.sum()
                    t1 = time.perf_counter_ns()
                    c1 = time.process_time_ns()
                    sp_exp_ns += max(0, t1 - t0)
                    sp_exp_cpu += max(0, c1 - c0)
                    sp_exp_rows += 1

                    res = srch.run(state, simulations=SELFPLAY_SIMS, prior=noised)
                    t2 = time.perf_counter_ns()
                    c2 = time.process_time_ns()
                    sp_ref_ns += max(0, t2 - t1)
                    sp_ref_cpu += max(0, c2 - c1)
                    sp_ref_rows += 1
                    sp_ref_work += SELFPLAY_SIMS

                    visits = np.asarray(res.visits, dtype=np.float64)
                    pi = visits / visits.sum()
                    if len(moves) < SELFPLAY_TEMP_PLIES:
                        action = int(np_rng.choice(game.actions, p=pi))
                    else:
                        action = int(res.action)
                    if not leg[action]:
                        raise RuntimeError(f"illegal self-play action {action} in {name}")
                    t3 = time.perf_counter_ns()
                    c3 = time.process_time_ns()
                    sp_exp_ns += max(0, t3 - t2)
                    sp_exp_cpu += max(0, c3 - c2)
                    sp_exp_rows += 1

                    enc3 = game.encode(state)
                    enc4 = encode_input(game, spec, state)
                    traj.append((enc3, enc4, leg.copy(), pi.copy(), action, tuple(moves)))
                    moves.append(action)
                    state = game.play(state, action)
                    out = game.outcome(state)
                    sp_enc_rows += 1
                    sp_enc_work += 1

                sp_gpu_ms = 0.0
                if sp_ev0 is not None and sp_ev1 is not None:
                    sp_ev1.record()
                    sp_ev1.synchronize()
                    sp_gpu_ms = max(0.0, float(sp_ev0.elapsed_time(sp_ev1)))
                    sp_ev0 = None
                    sp_ev1 = None
                g_t1 = max(g_t0, time.perf_counter_ns())
                g_cpu1 = max(g_cpu0, time.process_time_ns())
                g_cpu_tot = g_cpu1 - g_cpu0
                t_a = min(g_t1, g_t0 + sp_exp_ns)
                t_b = min(g_t1, t_a + sp_ref_ns)
                cpu_exp = min(g_cpu_tot, sp_exp_cpu)
                cpu_ref = min(g_cpu_tot - cpu_exp, sp_ref_cpu)
                cpu_enc = max(0, g_cpu_tot - cpu_exp - cpu_ref)
                ledger.record_interval(
                    "explore_random",
                    g_t0,
                    t_a,
                    stream="cpu",
                    cpu_ns=cpu_exp,
                    rows=sp_exp_rows,
                    work_units=sp_exp_rows,
                )
                ledger.record_interval(
                    "iterative_refine",
                    t_a,
                    t_b,
                    stream=device_str,
                    cpu_ns=cpu_ref,
                    gpu_event_ms=sp_gpu_ms,
                    rows=sp_ref_rows,
                    work_units=sp_ref_work,
                )
                ledger.record_interval(
                    "data_encode",
                    t_b,
                    g_t1,
                    stream="cpu",
                    cpu_ns=cpu_enc,
                    rows=sp_enc_rows,
                    work_units=sp_enc_work,
                )

            with ledger.phase("memory_cache", rows=1, work_units=int(cache.stats["hits"] + cache.stats["misses"])):
                chk = gev.cross_check_with_pure(game.initial())
                pure_checks_total += 1
                if chk["match"]:
                    pure_checks_ok += 1
                total_memo_hits += int(cache.stats["hits"])
                total_memo_misses += int(cache.stats["misses"])
                buffers[name].append(gen_samples)
                gen_outcomes[name] = outcomes_list
                gen_positions[name] = len(gen_samples)

        with ledger.phase("init_train", rows=0, work_units=1):
            net.train()
            loss_p_acc: list[float] = []
            loss_v_acc: list[float] = []
        for _epoch in range(TRAIN_EPOCHS_PER_GEN):
            for name in TRAIN_GAME_NAMES:
                with ledger.phase("data_encode", rows=len(buffers[name]), work_units=1):
                    flat: list[tuple[np.ndarray, np.ndarray, float]] = []
                    for chunk in buffers[name]:
                        flat.extend(chunk)
                    perm = np_rng.permutation(len(flat))
                    starts = list(range(0, len(flat), TRAIN_BATCH_SIZE))
                eg_cpu0 = time.process_time_ns()
                eg_t0 = time.perf_counter_ns()
                tr_ns = 0
                tr_cpu = 0
                tr_rows = 0
                bk_ns = 0
                bk_cpu = 0
                bk_rows = 0
                bk_work = 0
                eg_ev0 = None
                eg_ev1 = None
                if ledger.use_cuda_events:
                    eg_ev0 = torch.cuda.Event(enable_timing=True)
                    eg_ev1 = torch.cuda.Event(enable_timing=True)
                    eg_ev0.record()
                for start in starts:
                    c0 = time.process_time_ns()
                    t0 = time.perf_counter_ns()
                    idx = perm[start : start + TRAIN_BATCH_SIZE]
                    if len(idx) == 0:
                        continue
                    xs_np = np.stack([flat[int(i)][0] for i in idx], axis=0)
                    ps_np = np.stack([flat[int(i)][1] for i in idx], axis=0).astype(np.float32)
                    zs_np = np.asarray([flat[int(i)][2] for i in idx], dtype=np.float32)
                    xb = torch.from_numpy(xs_np).to(device)
                    pb = torch.from_numpy(ps_np).to(device)
                    zb = torch.from_numpy(zs_np).to(device)
                    t1 = time.perf_counter_ns()
                    c1 = time.process_time_ns()
                    tr_ns += max(0, t1 - t0)
                    tr_cpu += max(0, c1 - c0)
                    tr_rows += len(idx)

                    opt.zero_grad(set_to_none=True)
                    pol_logits, val_logits = net(xb)
                    log_p = torch.log_softmax(pol_logits, dim=1)
                    lp = -(pb * log_p).sum(dim=1).mean()
                    lv = torch.mean((torch.tanh(val_logits) - zb) ** 2)
                    loss = lp + lv
                    loss.backward()
                    opt.step()
                    t2 = time.perf_counter_ns()
                    c2 = time.process_time_ns()
                    bk_ns += max(0, t2 - t1)
                    bk_cpu += max(0, c2 - c1)
                    bk_rows += len(idx)
                    bk_work += 1

                    loss_p_acc.append(float(lp.item()))
                    loss_v_acc.append(float(lv.item()))
                    t3 = time.perf_counter_ns()
                    c3 = time.process_time_ns()
                    tr_ns += max(0, t3 - t2)
                    tr_cpu += max(0, c3 - c2)
                    tr_rows += 2

                eg_gpu_ms = 0.0
                if eg_ev0 is not None and eg_ev1 is not None:
                    eg_ev1.record()
                    eg_ev1.synchronize()
                    eg_gpu_ms = max(0.0, float(eg_ev0.elapsed_time(eg_ev1)))
                    eg_ev0 = None
                    eg_ev1 = None
                eg_t1 = max(eg_t0, time.perf_counter_ns())
                eg_cpu1 = max(eg_cpu0, time.process_time_ns())
                eg_cpu_tot = eg_cpu1 - eg_cpu0
                t_bk = min(eg_t1, eg_t0 + bk_ns)
                cpu_bk = min(eg_cpu_tot, bk_cpu)
                cpu_tr = max(0, eg_cpu_tot - cpu_bk)
                ledger.record_interval(
                    "backward_opt",
                    eg_t0,
                    t_bk,
                    stream=device_str,
                    cpu_ns=cpu_bk,
                    gpu_event_ms=eg_gpu_ms,
                    rows=bk_rows,
                    work_units=bk_work,
                )
                ledger.record_interval(
                    "device_transfer_sync",
                    t_bk,
                    eg_t1,
                    stream="cpu",
                    cpu_ns=cpu_tr,
                    rows=tr_rows,
                    work_units=tr_rows,
                )

        with ledger.phase("feedback_eval", rows=1, work_units=1):
            gen_logs.append(
                {
                    "gen": gen,
                    "weights_sha256_before": wd,
                    "augmented_samples": gen_positions,
                    "mean_policy_ce": round(float(np.mean(loss_p_acc)), 6),
                    "mean_value_mse": round(float(np.mean(loss_v_acc)), 6),
                    "mean_total_loss": round(float(np.mean(loss_p_acc) + np.mean(loss_v_acc)), 6),
                    "mean_first_outcome": {k: round(float(np.mean(v)), 4) for k, v in gen_outcomes.items()},
                }
            )

    with ledger.phase("feedback_eval", rows=1, work_units=1):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        net.eval()
        final_wd = _net_weights_sha(net)
    t_train_s = time.perf_counter() - t_train_start
    ledger.stop()

    return {
        "seed": int(seed),
        "device": device_str,
        "net": net,
        "param_count": int(sum(p.numel() for p in net.parameters())),
        "final_generation": SELFPLAY_GENERATIONS,
        "final_weights_sha256": final_wd,
        "train_wall_s": t_train_s,
        "gen_logs": gen_logs,
        "selfplay_records": selfplay_records,
        "contract_steps_validated": contract_steps,
        "contract_violations": contract_violations,
        "memo_hits": total_memo_hits,
        "memo_misses": total_memo_misses,
        "pure_checks_ok": pure_checks_ok,
        "pure_checks_total": pure_checks_total,
        "train_ledger_summary": ledger.summary(),
    }


def _make_opponent_timed_player(
    game: MNK | Ring,
    opponent_name: str,
    cap_s: float,
    unif_fn: Any,
    depth_sink: list[int] | None = None,
    exact_sink: list[bool] | None = None,
) -> Any:
    if opponent_name == "uniform_puct":
        return Search(game, unif_fn, c_puct=C_PUCT).player(seconds=cap_s)
    if opponent_name == "heuristic_ab":
        def _act(state: tuple[int, ...]) -> int:
            act, comp_d, is_exact = heuristic_ab_iterative_action(game, state, seconds=cap_s)
            if depth_sink is not None:
                depth_sink.append(comp_d)
            if exact_sink is not None:
                exact_sink.append(is_exact)
            return act
        return _act
    raise ValueError(f"unsupported opponent: {opponent_name!r}")


def _make_opponent_fixed_player(
    game: MNK | Ring,
    opponent_name: str,
    unif_fn: Any,
    sims: int,
) -> Any:
    if opponent_name == "uniform_puct":
        return Search(game, unif_fn, c_puct=C_PUCT).player(simulations=sims)
    if opponent_name == "heuristic_ab":
        return lambda s: heuristic_ab_action(game, s)
    raise ValueError(f"unsupported opponent: {opponent_name!r}")


def _play_wall_slice_for_opponent(
    *,
    torch_mod: Any,
    tr: dict[str, Any],
    registry: ContractRegistry,
    device: Any,
    opponent_name: str,
    eval_seed: int,
    openings_by_game: dict[str, list[tuple[int, ...]]],
    opening_seed_by_game: dict[str, int],
    arena_sink: list[dict[str, Any]],
    cal_by_game: dict[str, dict[str, list[float]]],
) -> dict[str, Any]:
    """Run F5 WallBudget equal-total-wall-time arena for one (seed, opponent)."""
    gpu = device.type == "cuda"
    pairs = EQ_WALL_CUDA_PAIRS if gpu else EQ_WALL_CPU_PAIRS
    horizon = len(EQ_WALL_GAME_NAMES) * 2 * pairs
    clock = WallBudget(tr["train_wall_s"], horizon)
    seed = tr["seed"]
    phase_label = f"wall_equal_{device.type}"
    cuda_excl = _wait_cuda_exclusivity(torch_mod, device) if gpu else None
    eval_ledger = TotalComputeLedger(
        device=device.type,
        gap_tolerance_ms=10.0,
        mandatory_phases=("init_train", "iterative_refine", "memory_cache", "feedback_eval"),
        use_cuda_events=gpu,
        require_exclusive_cuda=gpu,
        cuda_exclusivity=cuda_excl,
    )
    eval_ledger.start()

    per_game: dict[str, Any] = {}
    ab_depths_by_game: dict[str, list[int]] = {}
    ab_exact_by_game: dict[str, list[bool]] = {}
    raw_legal_mass_by_game: dict[str, list[float]] = {}
    pure_ok = 0
    pure_tot = 0
    memo_hits = 0
    memo_misses = 0

    for name in EQ_WALL_GAME_NAMES:
        game = make_game(name)
        spec = SPEC_BY_NAME[name]
        openings = openings_by_game[name][:pairs]
        mass_sink: list[float] = []

        t_az_setup = time.perf_counter()
        with eval_ledger.phase("init_train", rows=1, work_units=1):
            gev, cache = _build_guarded_eval(
                torch_mod,
                game,
                spec,
                registry,
                tr["net"],
                tr["final_weights_sha256"],
                tr["final_generation"],
                seed,
                f"az_a1_{device.type}_{opponent_name}",
                device,
                cache_enabled=True,
                raw_legal_mass_sink=mass_sink,
            )
            if gpu:
                torch_mod.cuda.synchronize(device)
        with eval_ledger.phase("memory_cache", rows=1, work_units=1):
            chk = gev.cross_check_with_pure(game.initial())
            pure_tot += 1
            if chk["match"]:
                pure_ok += 1

            # The integrity probe cannot prime the first decision for free.
            cache.drop_all()
        clock.az_s += time.perf_counter() - t_az_setup
        t_base_setup = time.perf_counter()
        unif_fn = uniform_eval_factory(game)
        clock.base_s += time.perf_counter() - t_base_setup

        pairs_done: list[dict[str, Any]] = []
        caps: list[float] = []
        d_sink: list[int] = []
        ex_sink: list[bool] = []
        local_sink: list[dict[str, Any]] = []
        with eval_ledger.phase("iterative_refine", rows=2 * pairs, work_units=2 * pairs):
            for i, opening in enumerate(openings):
                cap = clock.cap()
                caps.append(cap)
                t_setup = time.perf_counter()
                factory, captured = timed_players(game, gev, EQ_WALL_MOVE_CAP_S, C_PUCT)
                clock.az_s += time.perf_counter() - t_setup
                result = _play_paired_matchup(
                    game_name=name,
                    game=game,
                    openings=[opening],
                    pair_offset=i,
                    make_contender=factory,
                    make_opponent=lambda p, c, _cap=cap: _make_opponent_timed_player(
                        game, opponent_name, _cap, unif_fn, d_sink, ex_sink
                    ),
                    contender_name="az_net_puct",
                    opponent_name=opponent_name,
                    eval_mode=phase_label,
                    seed=seed,
                    eval_seed=eval_seed,
                    budget_label=f"az={EQ_WALL_MOVE_CAP_S},base={cap:.6f}",
                    record_sink=local_sink,
                    value_probe_fn=None,
                )
                t_record = time.perf_counter()
                attribute(captured, local_sink[-2:], cal_by_game[name])
                clock.az_s += time.perf_counter() - t_record
                clock.charge(result)
                pairs_done.append(result)

        for rec in local_sink:
            rec["record_type"] = "arena_game"
            rec["device"] = device.type
            rec["split"] = spec.split
            rec["diagnostic_only"] = False
            rec["opening_seed"] = int(opening_seed_by_game[name])
            arena_sink.append(rec)

        memo_hits += int(cache.stats["hits"])
        memo_misses += int(cache.stats["misses"])
        raw_legal_mass_by_game[name] = mass_sink
        if opponent_name == "heuristic_ab":
            ab_depths_by_game[name] = d_sink
            ab_exact_by_game[name] = ex_sink

        with eval_ledger.phase("feedback_eval", rows=len(pairs_done), work_units=len(pairs_done)):
            g_ps = paired_stats([r["pair_scores"][0] for r in pairs_done])
            per_game[name] = {
                **g_ps,
                "split": spec.split,
                "pair_scores": [float(r["pair_scores"][0]) for r in pairs_done],
                "wins": int(sum(r["wins"] for r in pairs_done)),
                "draws": int(sum(r["draws"] for r in pairs_done)),
                "losses": int(sum(r["losses"] for r in pairs_done)),
                "legal_moves": int(sum(r["legal_moves"] for r in pairs_done)),
                "total_moves": int(sum(r["total_moves"] for r in pairs_done)),
                "contender_moves": int(sum(r["contender_moves"] for r in pairs_done)),
                "opponent_moves": int(sum(r["opponent_moves"] for r in pairs_done)),
                "contender_wall_s": float(sum(r["contender_wall_s"] for r in pairs_done)),
                "opponent_wall_s": float(sum(r["opponent_wall_s"] for r in pairs_done)),
                "opponent_caps_s": [round(float(c), 6) for c in caps],
                "mean_raw_legal_mass": round(float(np.mean(mass_sink)), 6) if mass_sink else None,
                "ab_mean_depth": round(float(np.mean(d_sink)), 3) if d_sink else None,
                "ab_exact_subtree_frac": round(float(np.mean(ex_sink)), 4) if ex_sink else None,
            }

    eval_ledger.stop()
    wall_sum = clock.summary()
    matched = bool(wall_sum["matched_time"])
    reporting_mode = MATCHED_MODE if matched else COST_CURVE_ONLY_MODE
    status = "valid" if matched else INVALID_SUPERIORITY_STATUS

    all_pair_scores = [sc for g in EVAL_NON_DIAG_NAMES for sc in per_game[g]["pair_scores"]]
    in_dist_scores = [sc for g in IN_DIST_GAMES for sc in per_game[g]["pair_scores"]]
    held_out_scores = [sc for g in HELD_OUT_GAMES for sc in per_game[g]["pair_scores"]]
    wins_tot = sum(per_game[g]["wins"] for g in EVAL_NON_DIAG_NAMES)
    draws_tot = sum(per_game[g]["draws"] for g in EVAL_NON_DIAG_NAMES)
    losses_tot = sum(per_game[g]["losses"] for g in EVAL_NON_DIAG_NAMES)

    return {
        "seed": int(seed),
        "eval_seed": int(eval_seed),
        "device": device.type,
        "opponent": opponent_name,
        "final_weights_sha256": tr["final_weights_sha256"],
        **wall_sum,
        "reporting_mode": reporting_mode,
        "timing_status": status,
        "eligible_for_superiority": matched,
        "wins": wins_tot,
        "draws": draws_tot,
        "losses": losses_tot,
        "overall_mean_score": float(np.mean(all_pair_scores)),
        "overall_win_rate_half_draw": float((np.mean(all_pair_scores) + 1.0) / 2.0),
        "in_dist_win_rate_half_draw": float((np.mean(in_dist_scores) + 1.0) / 2.0),
        "held_out_win_rate_half_draw": float((np.mean(held_out_scores) + 1.0) / 2.0),
        "pure_checks_ok": pure_ok,
        "pure_checks_total": pure_tot,
        "memo_hits": memo_hits,
        "memo_misses": memo_misses,
        "games": per_game,
        "eval_ledger_summary": eval_ledger.summary(),
    }


def _cluster_bootstrap_and_tests(
    values_by_label: dict[str, list[float]],
    *,
    null_value: float,
    delta_min: float,
    bootstrap_seed: int,
    n_resamples: int,
    alpha: float,
) -> dict[str, Any]:
    """Compute training-seed cluster CIs with Bonferroni simultaneous bounds and Holm p-values."""
    labels = list(values_by_label.keys())
    k_fam = len(labels)
    if k_fam == 0:
        return {}
    rng = np.random.default_rng(int(bootstrap_seed))
    adj_alpha = alpha / float(k_fam)
    lo_q = 100.0 * (adj_alpha / 2.0)
    hi_q = 100.0 * (1.0 - adj_alpha / 2.0)

    raw_rows: list[tuple[str, float, dict[str, Any]]] = []
    for lbl in labels:
        arr = np.asarray(values_by_label[lbl], dtype=np.float64)
        n = int(arr.size)
        if n == 0:
            raw_rows.append((lbl, 1.0, {"n_clusters": 0}))
            continue
        mean_v = float(arr.mean())
        sd_v = float(arr.std(ddof=1)) if n >= 2 else 0.0
        se_v = sd_v / math.sqrt(n) if n >= 2 else 0.0
        # Cluster bootstrap on independent training-seed cluster means.
        idx = rng.integers(0, n, size=(n_resamples, n))
        boot_means = arr[idx].mean(axis=1)
        boot_lo = float(np.percentile(boot_means, lo_q))
        boot_hi = float(np.percentile(boot_means, hi_q))
        boot_marg_lo = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
        boot_marg_hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))

        if n >= 2 and se_v > 0.0:
            t_stat = (mean_v - null_value) / se_v
            p_two = float(2.0 * scipy_stats.t.sf(abs(t_stat), df=n - 1))
            t_crit_sim = float(scipy_stats.t.ppf(1.0 - adj_alpha / 2.0, df=n - 1))
            t_sim_lo = mean_v - t_crit_sim * se_v
            t_sim_hi = mean_v + t_crit_sim * se_v
        elif n >= 2:
            p_two = 0.0 if mean_v != null_value else 1.0
            t_sim_lo = t_sim_hi = mean_v
        else:
            p_two = 1.0
            t_sim_lo = t_sim_hi = mean_v

        row = {
            "n_clusters": n,
            "cluster_means": [round(float(x), 6) for x in arr.tolist()],
            "mean": round(mean_v, 6),
            "diff_vs_null": round(mean_v - null_value, 6),
            "sd_cluster": round(sd_v, 6),
            "se_cluster": round(se_v, 6),
            "marginal_95_boot_ci": [round(boot_marg_lo, 6), round(boot_marg_hi, 6)],
            "simultaneous_95_boot_ci": [round(boot_lo, 6), round(boot_hi, 6)],
            "simultaneous_95_boot_diff_ci": [round(boot_lo - null_value, 6), round(boot_hi - null_value, 6)],
            "simultaneous_95_t_ci": [round(t_sim_lo, 6), round(t_sim_hi, 6)],
            "simultaneous_95_t_diff_ci": [round(t_sim_lo - null_value, 6), round(t_sim_hi - null_value, 6)],
            "p_two_sided_vs_null": round(p_two, 8),
            "beats_delta_min_boot_sim": bool((boot_lo - null_value) > delta_min),
            "beats_delta_min_t_sim": bool((t_sim_lo - null_value) > delta_min),
        }
        raw_rows.append((lbl, p_two, row))

    # Holm-Bonferroni adjustment across the family.
    order = sorted(range(k_fam), key=lambda i: raw_rows[i][1])
    running_max = 0.0
    holm_p: dict[int, float] = {}
    for rank, idx in enumerate(order):
        adj = min(1.0, (k_fam - rank) * raw_rows[idx][1])
        running_max = max(running_max, adj)
        holm_p[idx] = running_max

    out: dict[str, Any] = {}
    for idx, (lbl, _p, row) in enumerate(raw_rows):
        row["p_holm_bonferroni"] = round(holm_p[idx], 8)
        row["holm_reject_alpha"] = bool(holm_p[idx] < alpha)
        out[lbl] = row
    return out


def run_device_slice(
    *,
    device_name: str,
    train_seeds: list[int],
    eval_seeds: list[int],
    opening_seeds: list[int],
    diag_seed: int,
    lock_info: dict[str, Any],
    arena_sink: list[dict[str, Any]],
) -> dict[str, Any]:
    """Execute full A1 confirmation slice for one device (cpu or cuda)."""
    import torch

    registry = build_registry()
    device = torch.device(device_name)
    if device.type == "cpu":
        torch.set_num_threads(1)

    t0_slice = time.perf_counter()
    trained_list: list[dict[str, Any]] = []
    wall_runs: dict[str, list[dict[str, Any]]] = {opp: [] for opp in OPPONENTS}
    cal_wall_by_opp_game: dict[str, dict[str, dict[str, list[float]]]] = {
        opp: {g: {"v": [], "z": []} for g in EVAL_NON_DIAG_NAMES} for opp in OPPONENTS
    }
    cal_fixed_by_opp_game: dict[str, dict[str, dict[str, list[float]]]] = {
        opp: {g: {"v": [], "z": []} for g in EVAL_NON_DIAG_NAMES} for opp in OPPONENTS
    }
    cal_diag: dict[str, dict[str, list[float]]] = {
        opp: {"v": [], "z": []} for opp in ("minimax_exact", "uniform_puct", "heuristic_ab")
    }
    fixed_seed_scores: dict[str, dict[str, list[float]]] = {
        opp: {g: [] for g in EVAL_NON_DIAG_NAMES} for opp in OPPONENTS
    }
    fixed_wdl: dict[str, dict[str, dict[str, int]]] = {
        opp: {g: {"wins": 0, "draws": 0, "losses": 0, "legal_moves": 0, "total_moves": 0} for g in EVAL_NON_DIAG_NAMES}
        for opp in OPPONENTS
    }
    diag_wdl: dict[str, dict[str, Any]] = {
        opp: {"wins": 0, "draws": 0, "losses": 0, "pair_scores": [], "legal_moves": 0, "total_moves": 0}
        for opp in ("minimax_exact", "uniform_puct", "heuristic_ab")
    }
    opening_seed_by_game = {
        name: opening_seeds[i] for i, name in enumerate(EVAL_NON_DIAG_NAMES)
    }

    g3 = make_game(DIAG_GAME_NAME)
    _, solve_table = solve(g3)
    spec3 = SPEC_BY_NAME[DIAG_GAME_NAME]

    total_contract_steps = 0
    total_contract_violations = 0
    total_pure_ok = 0
    total_pure_tot = 0
    total_memo_hits = 0
    total_memo_misses = 0

    for s_idx, (seed, eval_seed) in enumerate(zip(train_seeds, eval_seeds)):
        tr = train_one_seed_metered(seed, device_name, registry, record_games=True)
        trained_list.append(tr)
        arena_sink.extend(tr["selfplay_records"])
        total_contract_steps += tr["contract_steps_validated"]
        total_contract_violations += tr["contract_violations"]
        total_pure_ok += tr["pure_checks_ok"]
        total_pure_tot += tr["pure_checks_total"]
        total_memo_hits += tr["memo_hits"]
        total_memo_misses += tr["memo_misses"]

        openings_by_game = {
            name: make_openings_for_seed(
                name,
                make_game(name),
                opening_seed_by_game[name],
                eval_seed,
                max(EQ_WALL_CPU_PAIRS, FIXED_SIMS_PAIRS_PER_SEED),
            )
            for name in EVAL_NON_DIAG_NAMES
        }

        # 1. Equal-total-wall-time confirmation vs both opponents (100% train+eval charged).
        for opp in OPPONENTS:
            res = _play_wall_slice_for_opponent(
                torch_mod=torch,
                tr=tr,
                registry=registry,
                device=device,
                opponent_name=opp,
                eval_seed=eval_seed,
                openings_by_game=openings_by_game,
                opening_seed_by_game=opening_seed_by_game,
                arena_sink=arena_sink,
                cal_by_game=cal_wall_by_opp_game[opp],
            )
            wall_runs[opp].append(res)
            total_pure_ok += res["pure_checks_ok"]
            total_pure_tot += res["pure_checks_total"]
            total_memo_hits += res["memo_hits"]
            total_memo_misses += res["memo_misses"]

        # 2. Fixed-simulation (sims=32) diagnostic across the 5 non-diag games.
        for name in EVAL_NON_DIAG_NAMES:
            game = make_game(name)
            spec = SPEC_BY_NAME[name]
            openings = openings_by_game[name][:FIXED_SIMS_PAIRS_PER_SEED]
            gev, cache = _build_guarded_eval(
                torch,
                game,
                spec,
                registry,
                tr["net"],
                tr["final_weights_sha256"],
                tr["final_generation"],
                seed,
                f"az_fixed_{device_name}",
                device,
                cache_enabled=True,
            )
            unif_fn = uniform_eval_factory(game)
            for opp in OPPONENTS:
                local_sink: list[dict[str, Any]] = []
                res = _play_paired_matchup(
                    game_name=name,
                    game=game,
                    openings=openings,
                    make_contender=lambda p, c: Search(game, gev, c_puct=C_PUCT).player(simulations=FIXED_SIMS_MAIN),
                    make_opponent=lambda p, c, _o=opp: _make_opponent_fixed_player(
                        game, _o, unif_fn, FIXED_SIMS_MAIN
                    ),
                    contender_name="az_net_puct",
                    opponent_name=opp,
                    eval_mode=f"fixed_sims_{device_name}",
                    seed=seed,
                    eval_seed=eval_seed,
                    budget_label=f"sims_{FIXED_SIMS_MAIN}",
                    record_sink=local_sink,
                    capture_v_sink=cal_fixed_by_opp_game[opp][name]["v"],
                    capture_z_sink=cal_fixed_by_opp_game[opp][name]["z"],
                    value_probe_fn=gev,
                )
                for rec in local_sink:
                    rec["record_type"] = "arena_game"
                    rec["device"] = device_name
                    rec["split"] = spec.split
                    rec["diagnostic_only"] = False
                    rec["opening_seed"] = int(opening_seed_by_game[name])
                    arena_sink.append(rec)
                fixed_seed_scores[opp][name].append(float(np.mean(res["pair_scores"])))
                for k in ("wins", "draws", "losses", "legal_moves", "total_moves"):
                    fixed_wdl[opp][name][k] += int(res[k])
            total_memo_hits += int(cache.stats["hits"])
            total_memo_misses += int(cache.stats["misses"])

        # 3. Strictly excluded 3x3 exact minimax diagnostic control.
        openings_3 = sample_paired_openings(
            g3, np.random.default_rng(diag_seed + s_idx), DIAG_PAIRS_PER_SEED
        )
        gev3, cache3 = _build_guarded_eval(
            torch,
            g3,
            spec3,
            registry,
            tr["net"],
            tr["final_weights_sha256"],
            tr["final_generation"],
            seed,
            f"az_diag_{device_name}",
            device,
            cache_enabled=True,
        )
        unif3 = uniform_eval_factory(g3)
        diag_specs = [
            ("minimax_exact", lambda p, c: (lambda s: minimax_action(g3, solve_table, s))),
            ("uniform_puct", lambda p, c: Search(g3, unif3, c_puct=C_PUCT).player(simulations=FIXED_SIMS_MAIN)),
            ("heuristic_ab", lambda p, c: (lambda s: heuristic_ab_action(g3, s))),
        ]
        for opp, o_mk in diag_specs:
            local_sink = []
            res = _play_paired_matchup(
                game_name=DIAG_GAME_NAME,
                game=g3,
                openings=openings_3,
                make_contender=lambda p, c: Search(g3, gev3, c_puct=C_PUCT).player(simulations=FIXED_SIMS_MAIN),
                make_opponent=o_mk,
                contender_name="az_net_puct",
                opponent_name=opp,
                eval_mode=f"diagnostic_only_{device_name}",
                seed=seed,
                eval_seed=int(diag_seed + s_idx),
                budget_label=f"sims_{FIXED_SIMS_MAIN}",
                record_sink=local_sink,
                capture_v_sink=cal_diag[opp]["v"],
                capture_z_sink=cal_diag[opp]["z"],
                value_probe_fn=gev3,
            )
            for rec in local_sink:
                rec["record_type"] = "arena_game"
                rec["device"] = device_name
                rec["split"] = "diagnostic_only"
                rec["diagnostic_only"] = True
                rec["opening_seed"] = int(diag_seed + s_idx)
                arena_sink.append(rec)
            diag_wdl[opp]["pair_scores"].extend(res["pair_scores"])
            for k in ("wins", "draws", "losses", "legal_moves", "total_moves"):
                diag_wdl[opp][k] += int(res[k])
        total_memo_hits += int(cache3.stats["hits"])
        total_memo_misses += int(cache3.stats["misses"])

    # Aggregate equal-total-wall-time timing gates, cluster CIs, and calibration.
    timing_gates: dict[str, Any] = {}
    wall_primary_wr: dict[str, list[float]] = {}
    wall_primary_matched_only_wr: dict[str, list[float]] = {}
    wall_split_wr: dict[str, list[float]] = {}
    wall_game_wr: dict[str, list[float]] = {}
    wall_wdl_summary: dict[str, Any] = {}

    for opp in OPPONENTS:
        runs = wall_runs[opp]
        az_ms = [r["az_total_wall_s"] * 1000.0 for r in runs]
        op_ms = [r["base_total_wall_s"] * 1000.0 for r in runs]
        gate = evaluate_timing_ratio_gate(
            {"az_net_puct": az_ms, opp: op_ms},
            median_max=lock_info["median_ratio_max"],
            p90_max=lock_info["p90_ratio_max"],
        )
        per_seed_ratios = [round(r["actual_time_ratio"], 6) for r in runs]
        all_seeds_in_band = all(
            (1.0 - WALL_TOLERANCE) <= r["actual_time_ratio"] <= (1.0 + WALL_TOLERANCE)
            for r in runs
        )
        matched_runs = [r for r in runs if r["eligible_for_superiority"]]
        cost_curve_runs = [r for r in runs if not r["eligible_for_superiority"]]
        timing_gates[opp] = {
            **gate,
            "per_seed_ratios": per_seed_ratios,
            "all_seeds_in_095_105_band": all_seeds_in_band,
            "matched_seed_count": len(matched_runs),
            "cost_curve_only_seed_count": len(cost_curve_runs),
            "cost_curve_only_seeds": [r["seed"] for r in cost_curve_runs],
            "slice_reporting_mode": MATCHED_MODE if (gate["passed"] and all_seeds_in_band) else COST_CURVE_ONLY_MODE,
        }
        wall_primary_wr[f"vs_{opp}"] = [r["overall_win_rate_half_draw"] for r in runs]
        if matched_runs:
            wall_primary_matched_only_wr[f"vs_{opp}"] = [
                r["overall_win_rate_half_draw"] for r in matched_runs
            ]
        wall_split_wr[f"in_distribution_vs_{opp}"] = [r["in_dist_win_rate_half_draw"] for r in runs]
        wall_split_wr[f"held_out_vs_{opp}"] = [r["held_out_win_rate_half_draw"] for r in runs]
        per_game_agg: dict[str, Any] = {}
        for name in EVAL_NON_DIAG_NAMES:
            g_wrs = [float(r["games"][name]["win_rate_half_draw"]) for r in runs]
            wall_game_wr[f"{name}_vs_{opp}"] = g_wrs
            ab_depths = [r["games"][name]["ab_mean_depth"] for r in runs if r["games"][name]["ab_mean_depth"] is not None]
            ab_exacts = [r["games"][name]["ab_exact_subtree_frac"] for r in runs if r["games"][name]["ab_exact_subtree_frac"] is not None]
            per_game_agg[name] = {
                "split": SPEC_BY_NAME[name].split,
                "wins": int(sum(r["games"][name]["wins"] for r in runs)),
                "draws": int(sum(r["games"][name]["draws"] for r in runs)),
                "losses": int(sum(r["games"][name]["losses"] for r in runs)),
                "legal_moves": int(sum(r["games"][name]["legal_moves"] for r in runs)),
                "total_moves": int(sum(r["games"][name]["total_moves"] for r in runs)),
                "mean_win_rate_half_draw": round(float(np.mean(g_wrs)), 6),
                "mean_az_eval_wall_s": round(float(np.mean([r["games"][name]["contender_wall_s"] for r in runs])), 6),
                "mean_opp_eval_wall_s": round(float(np.mean([r["games"][name]["opponent_wall_s"] for r in runs])), 6),
                "ab_mean_depth": round(float(np.mean(ab_depths)), 3) if ab_depths else None,
                "ab_exact_subtree_frac": round(float(np.mean(ab_exacts)), 4) if ab_exacts else None,
            }
        wall_wdl_summary[opp] = {
            "wins": int(sum(r["wins"] for r in runs)),
            "draws": int(sum(r["draws"] for r in runs)),
            "losses": int(sum(r["losses"] for r in runs)),
            "total_games": int(sum(r["wins"] + r["draws"] + r["losses"] for r in runs)),
            "mean_train_wall_s": round(float(np.mean([r["train_wall_s"] for r in runs])), 6),
            "mean_az_total_wall_s": round(float(np.mean([r["az_total_wall_s"] for r in runs])), 6),
            "mean_base_total_wall_s": round(float(np.mean([r["base_total_wall_s"] for r in runs])), 6),
            "per_game": per_game_agg,
        }

    # Fixed-sim (sims=32) diagnostic summary (strictly non-diagnostic 5 games).
    fixed_primary_wr: dict[str, list[float]] = {}
    fixed_summary: dict[str, Any] = {}
    for opp in OPPONENTS:
        seed_means = [
            float((np.mean([fixed_seed_scores[opp][g][i] for g in EVAL_NON_DIAG_NAMES]) + 1.0) / 2.0)
            for i in range(len(train_seeds))
        ]
        fixed_primary_wr[f"fixed_sims32_vs_{opp}"] = seed_means
        in_dist_m = [
            float((np.mean([fixed_seed_scores[opp][g][i] for g in IN_DIST_GAMES]) + 1.0) / 2.0)
            for i in range(len(train_seeds))
        ]
        held_m = [
            float((np.mean([fixed_seed_scores[opp][g][i] for g in HELD_OUT_GAMES]) + 1.0) / 2.0)
            for i in range(len(train_seeds))
        ]
        fixed_summary[opp] = {
            "sims": FIXED_SIMS_MAIN,
            "mean_win_rate_half_draw": round(float(np.mean(seed_means)), 6),
            "in_dist_win_rate_half_draw": round(float(np.mean(in_dist_m)), 6),
            "held_out_win_rate_half_draw": round(float(np.mean(held_m)), 6),
            "per_game": {
                g: {
                    **fixed_wdl[opp][g],
                    "split": SPEC_BY_NAME[g].split,
                    "mean_win_rate_half_draw": round(
                        float((np.mean(fixed_seed_scores[opp][g]) + 1.0) / 2.0), 6
                    ),
                }
                for g in EVAL_NON_DIAG_NAMES
            },
        }

    # Cluster bootstrap simultaneous 95% CIs + Holm-Bonferroni.
    bs_seed = lock_info["bootstrap_seed"]
    n_boot = lock_info["bootstrap_resamples"]
    alpha = lock_info["holm_bonferroni_alpha"]
    delta_min = lock_info["delta_min_score_rate"]
    cluster_cis = {
        "null_win_rate_half_draw": 0.5,
        "delta_min_score_rate": delta_min,
        "bootstrap_resamples": n_boot,
        "bootstrap_seed": bs_seed,
        "primary_equal_wall_all_seeds": _cluster_bootstrap_and_tests(
            wall_primary_wr,
            null_value=0.5,
            delta_min=delta_min,
            bootstrap_seed=bs_seed,
            n_resamples=n_boot,
            alpha=alpha,
        ),
        "primary_equal_wall_matched_only": _cluster_bootstrap_and_tests(
            wall_primary_matched_only_wr,
            null_value=0.5,
            delta_min=delta_min,
            bootstrap_seed=bs_seed + 1,
            n_resamples=n_boot,
            alpha=alpha,
        )
        if wall_primary_matched_only_wr
        else {},
        "split_equal_wall_all_seeds": _cluster_bootstrap_and_tests(
            wall_split_wr,
            null_value=0.5,
            delta_min=delta_min,
            bootstrap_seed=bs_seed + 2,
            n_resamples=n_boot,
            alpha=alpha,
        ),
        "per_game_equal_wall_all_seeds": _cluster_bootstrap_and_tests(
            wall_game_wr,
            null_value=0.5,
            delta_min=delta_min,
            bootstrap_seed=bs_seed + 3,
            n_resamples=n_boot,
            alpha=alpha,
        ),
        "fixed_sims32_diagnostic_only": _cluster_bootstrap_and_tests(
            fixed_primary_wr,
            null_value=0.5,
            delta_min=delta_min,
            bootstrap_seed=bs_seed + 4,
            n_resamples=n_boot,
            alpha=alpha,
        ),
    }

    # Value Brier / ECE calibration (strictly separating 3x3 diagnostic!).
    def _pool_cal(cal_map: dict[str, dict[str, dict[str, list[float]]]], games_sel: tuple[str, ...]) -> dict[str, Any]:
        vs: list[float] = []
        zs: list[float] = []
        for opp in OPPONENTS:
            for g in games_sel:
                vs.extend(cal_map[opp][g]["v"])
                zs.extend(cal_map[opp][g]["z"])
        return calibration_metrics(vs, zs)

    value_calibration = {
        "equal_wall_non_diag_overall": _pool_cal(cal_wall_by_opp_game, EVAL_NON_DIAG_NAMES),
        "equal_wall_in_distribution": _pool_cal(cal_wall_by_opp_game, IN_DIST_GAMES),
        "equal_wall_held_out": _pool_cal(cal_wall_by_opp_game, HELD_OUT_GAMES),
        "equal_wall_per_opponent": {
            opp: calibration_metrics(
                [x for g in EVAL_NON_DIAG_NAMES for x in cal_wall_by_opp_game[opp][g]["v"]],
                [x for g in EVAL_NON_DIAG_NAMES for x in cal_wall_by_opp_game[opp][g]["z"]],
            )
            for opp in OPPONENTS
        },
        "equal_wall_per_game": {
            g: calibration_metrics(
                [x for opp in OPPONENTS for x in cal_wall_by_opp_game[opp][g]["v"]],
                [x for opp in OPPONENTS for x in cal_wall_by_opp_game[opp][g]["z"]],
            )
            for g in EVAL_NON_DIAG_NAMES
        },
        "fixed_sims32_non_diag_overall": _pool_cal(cal_fixed_by_opp_game, EVAL_NON_DIAG_NAMES),
        "diagnostic_3x3_excluded": {
            opp: calibration_metrics(cal_diag[opp]["v"], cal_diag[opp]["z"])
            for opp in ("minimax_exact", "uniform_puct", "heuristic_ab")
        },
    }

    diag_summary = {
        "game": DIAG_GAME_NAME,
        "diagnostic_only": True,
        "included_in_transfer_metrics": False,
        "matchups": {
            opp: {
                "wins": diag_wdl[opp]["wins"],
                "draws": diag_wdl[opp]["draws"],
                "losses": diag_wdl[opp]["losses"],
                "legal_moves": diag_wdl[opp]["legal_moves"],
                "total_moves": diag_wdl[opp]["total_moves"],
                **paired_stats(diag_wdl[opp]["pair_scores"]),
            }
            for opp in ("minimax_exact", "uniform_puct", "heuristic_ab")
        },
    }

    per_seed_records: list[dict[str, Any]] = []
    for s_idx, tr in enumerate(trained_list):
        sd = tr["seed"]
        seed_rec = {
            "seed": sd,
            "eval_seed": eval_seeds[s_idx],
            "param_count": tr["param_count"],
            "final_weights_sha256": tr["final_weights_sha256"],
            "train_wall_s": round(tr["train_wall_s"], 6),
            "contract_steps_validated": tr["contract_steps_validated"],
            "contract_violations": tr["contract_violations"],
            "train_ledger_valid": bool(tr["train_ledger_summary"]["eligible_for_superiority"]),
            "train_ledger_status": tr["train_ledger_summary"]["status"],
            "train_ledger_unaccounted_gap_ms": tr["train_ledger_summary"]["unaccounted_gap_ms"],
            "train_ledger_reasons": list(tr["train_ledger_summary"]["reasons"]),
            "train_ledger_missing_phases": tr["train_ledger_summary"]["missing_phases"],
            "train_ledger_union_wall_ms": tr["train_ledger_summary"]["wall_union_ms"],
            "train_phase_wall_ms": {
                k: v["wall_ms"] for k, v in tr["train_ledger_summary"]["phases"].items()
            },
            "gen_logs": tr["gen_logs"],
            "wall_opponents": {
                opp: {
                    "az_total_wall_s": round(wall_runs[opp][s_idx]["az_total_wall_s"], 6),
                    "az_eval_wall_s": round(wall_runs[opp][s_idx]["az_eval_wall_s"], 6),
                    "base_total_wall_s": round(wall_runs[opp][s_idx]["base_total_wall_s"], 6),
                    "az_moves": wall_runs[opp][s_idx]["az_moves"],
                    "base_moves": wall_runs[opp][s_idx]["base_moves"],
                    "actual_time_ratio": round(wall_runs[opp][s_idx]["actual_time_ratio"], 6),
                    "matched_time": wall_runs[opp][s_idx]["matched_time"],
                    "reporting_mode": wall_runs[opp][s_idx]["reporting_mode"],
                    "timing_status": wall_runs[opp][s_idx]["timing_status"],
                    "wins": wall_runs[opp][s_idx]["wins"],
                    "draws": wall_runs[opp][s_idx]["draws"],
                    "losses": wall_runs[opp][s_idx]["losses"],
                    "overall_win_rate_half_draw": round(wall_runs[opp][s_idx]["overall_win_rate_half_draw"], 6),
                    "in_dist_win_rate_half_draw": round(wall_runs[opp][s_idx]["in_dist_win_rate_half_draw"], 6),
                    "held_out_win_rate_half_draw": round(wall_runs[opp][s_idx]["held_out_win_rate_half_draw"], 6),
                    "eval_ledger_valid": bool(wall_runs[opp][s_idx]["eval_ledger_summary"]["eligible_for_superiority"]),
                    "eval_ledger_status": wall_runs[opp][s_idx]["eval_ledger_summary"]["status"],
                    "eval_ledger_unaccounted_gap_ms": wall_runs[opp][s_idx]["eval_ledger_summary"]["unaccounted_gap_ms"],
                    "eval_ledger_reasons": list(wall_runs[opp][s_idx]["eval_ledger_summary"]["reasons"]),
                    "eval_ledger_union_wall_ms": wall_runs[opp][s_idx]["eval_ledger_summary"]["wall_union_ms"],
                }
                for opp in OPPONENTS
            },
        }
        per_seed_records.append(seed_rec)

    all_train_ledgers_valid = all(
        bool(tr["train_ledger_summary"]["eligible_for_superiority"]) for tr in trained_list
    )
    all_eval_ledgers_valid = all(
        bool(r["eval_ledger_summary"]["eligible_for_superiority"])
        for opp in OPPONENTS
        for r in wall_runs[opp]
    )
    all_14_covered = all(
        len(tr["train_ledger_summary"]["missing_phases"]) == 0 for tr in trained_list
    )

    return {
        "device": device_name,
        "n_train_seeds": len(train_seeds),
        "train_seeds": train_seeds,
        "eval_seeds": eval_seeds,
        "opening_seeds": opening_seeds,
        "slice_wall_s": round(time.perf_counter() - t0_slice, 3),
        "peak_rss_mib": round(peak_rss_mib(), 3),
        "all_train_ledgers_valid": all_train_ledgers_valid,
        "all_eval_ledgers_valid": all_eval_ledgers_valid,
        "all_14_section5_phases_covered": all_14_covered,
        "contract_audit": {
            "selfplay_contract_steps_validated": total_contract_steps,
            "selfplay_contract_violations": total_contract_violations,
            "pure_checks_ok": total_pure_ok,
            "pure_checks_total": total_pure_tot,
            "memo_hits": total_memo_hits,
            "memo_misses": total_memo_misses,
        },
        "timing_gates": timing_gates,
        "equal_wall_time_summary": wall_wdl_summary,
        "fixed_sims32_diagnostic": fixed_summary,
        "cluster_bootstrap_cis": cluster_cis,
        "value_calibration": value_calibration,
        "diagnostic_3x3_excluded": diag_summary,
        "per_seed": per_seed_records,
    }


def run_a1_confirmation(
    *,
    arena_path: Path = REPO_ROOT / "results/followup/arena.jsonl",
    summary_path: Path = REPO_ROOT / "results/followup/summary.json",
    gpu_wait_s: float = 5.0,
    allow_cuda: bool = True,
) -> dict[str, Any]:
    """Execute RC2 A1 confirmation and write arena.jsonl + summary.json."""
    lock_info = load_a1_lock()
    gpu_gate = probe_gpu_idle_gate(wait_s=gpu_wait_s)
    versions = collect_versions_and_defaults()
    code_sha256 = {rel: sha256_file(REPO_ROOT / rel) for rel in _CODE_FILES}
    input_sha256 = {
        LOCK_RELPATH: lock_info["lock_sha256"],
        "production/rc2/plan.json": sha256_file(REPO_ROOT / "production/rc2/plan.json"),
    }
    config = {
        "node": NODE_ID,
        "model_channels": MODEL_CHANNELS,
        "selfplay_generations": SELFPLAY_GENERATIONS,
        "selfplay_games_per_gen": SELFPLAY_GAMES_PER_GEN,
        "selfplay_sims": SELFPLAY_SIMS,
        "selfplay_temp_plies": SELFPLAY_TEMP_PLIES,
        "selfplay_dirichlet_eps": SELFPLAY_DIRICHLET_EPS,
        "selfplay_dirichlet_alpha_mnk": SELFPLAY_DIRICHLET_ALPHA_MNK,
        "selfplay_dirichlet_alpha_ring": SELFPLAY_DIRICHLET_ALPHA_RING,
        "replay_buffer_gens": REPLAY_BUFFER_GENS,
        "train_epochs_per_gen": TRAIN_EPOCHS_PER_GEN,
        "train_batch_size": TRAIN_BATCH_SIZE,
        "train_lr": TRAIN_LR,
        "train_weight_decay": TRAIN_WEIGHT_DECAY,
        "c_puct": C_PUCT,
        "eq_wall_move_cap_s": EQ_WALL_MOVE_CAP_S,
        "eq_wall_cpu_pairs_per_game": EQ_WALL_CPU_PAIRS,
        "eq_wall_cuda_pairs_per_game": EQ_WALL_CUDA_PAIRS,
        "fixed_sims_main": FIXED_SIMS_MAIN,
        "fixed_sims_pairs_per_game": FIXED_SIMS_PAIRS_PER_SEED,
        "diag_pairs_per_seed": DIAG_PAIRS_PER_SEED,
        "wall_tolerance": WALL_TOLERANCE,
        "train_games": list(TRAIN_GAME_NAMES),
        "in_distribution_games": list(IN_DIST_GAMES),
        "held_out_games": list(HELD_OUT_GAMES),
        "diagnostic_excluded_game": DIAG_GAME_NAME,
        "opponents": list(OPPONENTS),
        "cpu_train_seeds": lock_info["cpu_train_seeds"],
        "cpu_eval_seeds": lock_info["cpu_eval_seeds"],
        "cuda_train_seeds": lock_info["cuda_train_seeds"],
        "cuda_eval_seeds": lock_info["cuda_eval_seeds"],
        "opening_sample_seeds": lock_info["opening_sample_seeds"],
        "diagnostic_excluded_seed": lock_info["diagnostic_excluded_seed"],
        "bootstrap_seed": lock_info["bootstrap_seed"],
        "bootstrap_resamples": lock_info["bootstrap_resamples"],
        "delta_min_score_rate": lock_info["delta_min_score_rate"],
        "holm_bonferroni_alpha": lock_info["holm_bonferroni_alpha"],
        "wall_budget_policy": "F5_completed_pairs_only_zero_projected_moves",
        "heuristic_ab_equal_wall_policy": "iterative_deepening_hard_deadline_exact_early_stop",
    }
    config_sha = sha256_json(config)

    arena_sink: list[dict[str, Any]] = []
    cpu_slice = run_device_slice(
        device_name="cpu",
        train_seeds=lock_info["cpu_train_seeds"],
        eval_seeds=lock_info["cpu_eval_seeds"],
        opening_seeds=lock_info["opening_sample_seeds"],
        diag_seed=lock_info["diagnostic_excluded_seed"],
        lock_info=lock_info,
        arena_sink=arena_sink,
    )

    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    cuda_slice: dict[str, Any] | None = None
    if allow_cuda and gpu_gate["gate_passed"] and (cuda_visible is None or cuda_visible.strip() != ""):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch as _torch_chk

        if _torch_chk.cuda.is_available():
            cuda_slice = run_device_slice(
                device_name="cuda",
                train_seeds=lock_info["cuda_train_seeds"],
                eval_seeds=lock_info["cuda_eval_seeds"],
                opening_seeds=lock_info["opening_sample_seeds"],
                diag_seed=lock_info["diagnostic_excluded_seed"],
                lock_info=lock_info,
                arena_sink=arena_sink,
            )
            cuda_slice_status = "completed"
        else:
            cuda_slice_status = CUDA_DEFERRED_STATUS
    else:
        cuda_slice_status = CUDA_DEFERRED_STATUS

    meta_record = {
        "record_type": "meta",
        "schema": ARENA_SCHEMA,
        "node": NODE_ID,
        "publication": "held_before_tag",
        "default_promotion_allowed": False,
        "environment": versions,
        "gpu_idle_gate": gpu_gate,
        "cuda_slice_status": cuda_slice_status,
        "config_sha256": config_sha,
        "input_sha256": input_sha256,
        "code_sha256": code_sha256,
        "cpu_slice_wall_s": cpu_slice["slice_wall_s"],
        "cpu_peak_rss_mib": cpu_slice["peak_rss_mib"],
        "cuda_slice_wall_s": cuda_slice["slice_wall_s"] if cuda_slice else None,
        "total_selfplay_games": sum(1 for r in arena_sink if r.get("record_type") == "selfplay_game"),
        "total_arena_games": sum(1 for r in arena_sink if r.get("record_type") == "arena_game"),
        "non_diag_arena_games": sum(
            1
            for r in arena_sink
            if r.get("record_type") == "arena_game" and not r.get("diagnostic_only")
        ),
        "diag_arena_games": sum(
            1
            for r in arena_sink
            if r.get("record_type") == "arena_game" and r.get("diagnostic_only")
        ),
    }

    arena_path.parent.mkdir(parents=True, exist_ok=True)
    with arena_path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(_round_floats(meta_record), separators=(",", ":"), sort_keys=True) + "\n")
        for rec in arena_sink:
            fh.write(json.dumps(_round_floats(rec), separators=(",", ":"), sort_keys=True) + "\n")

    arena_sha = sha256_file(arena_path)
    arena_bytes = arena_path.stat().st_size

    cpu_prim_all = cpu_slice["cluster_bootstrap_cis"]["primary_equal_wall_all_seeds"]
    cpu_beats_all_matched = all(
        cpu_slice["timing_gates"][opp]["slice_reporting_mode"] == MATCHED_MODE
        and cpu_prim_all[f"vs_{opp}"]["beats_delta_min_boot_sim"]
        and cpu_prim_all[f"vs_{opp}"]["beats_delta_min_t_sim"]
        for opp in OPPONENTS
    )
    cpu_all_timing_passed = all(
        cpu_slice["timing_gates"][opp]["passed"]
        and cpu_slice["timing_gates"][opp]["all_seeds_in_095_105_band"]
        for opp in OPPONENTS
    )

    if cuda_slice is None:
        honest_verdict = (
            "cpu_equal_wall_beats_both_above_delta_min_cuda_deferred"
            if cpu_beats_all_matched
            else "cpu_does_not_establish_superiority_above_delta_min_cuda_deferred"
        )
    else:
        cuda_prim = cuda_slice["cluster_bootstrap_cis"]["primary_equal_wall_all_seeds"]
        cuda_beats = all(
            cuda_slice["timing_gates"][opp]["slice_reporting_mode"] == MATCHED_MODE
            and cuda_prim[f"vs_{opp}"]["beats_delta_min_boot_sim"]
            and cuda_prim[f"vs_{opp}"]["beats_delta_min_t_sim"]
            for opp in OPPONENTS
        )
        honest_verdict = (
            "both_devices_beat_delta_min"
            if (cpu_beats_all_matched and cuda_beats)
            else "superiority_not_established_on_all_devices_and_controls"
        )

    assert policies.DEFAULT == "direct"
    assert policies.DEFAULT_STYLE == "mlp"

    summary = {
        "schema": SUMMARY_SCHEMA,
        "node": NODE_ID,
        "publication": "held_before_tag",
        "default_promotion_allowed": False,
        "honest_verdict": honest_verdict,
        "cpu_slice_status": "completed",
        "cpu_all_timing_gates_passed": cpu_all_timing_passed,
        "cuda_slice_status": cuda_slice_status,
        "environment": versions,
        "gpu_idle_gate": gpu_gate,
        "config": config,
        "config_sha256": config_sha,
        "input_sha256": input_sha256,
        "code_sha256": code_sha256,
        "arena_jsonl_path": (
            str(arena_path.relative_to(REPO_ROOT))
            if arena_path.is_relative_to(REPO_ROOT)
            else arena_path.name
        ),
        "arena_jsonl_sha256": arena_sha,
        "arena_jsonl_bytes": arena_bytes,
        "arena_record_counts": {
            "meta": 1,
            "selfplay_game": meta_record["total_selfplay_games"],
            "arena_game_non_diag": meta_record["non_diag_arena_games"],
            "arena_game_diag_excluded": meta_record["diag_arena_games"],
            "total_lines": 1 + len(arena_sink),
        },
        "cpu_slice": cpu_slice,
        "cuda_slice": cuda_slice,
        "limitations": [
            "CPU equal-wall-time runs use 6 independent L1 training seeds; fixed-sim (sims=32) results are diagnostic only and cannot replace equal-wall-time gating.",
            "mnk_3x3_3_diagnostic is strictly excluded from all transfer metrics, CIs, and timing gates.",
            "Out-of-band equal-wall-time seeds outside [0.95, 1.05] are retained as cost_curve_only / time_unmatched_invalid_for_superiority.",
            "Iterative-deepening heuristic_ab terminates early without sleeping once a full subtree is solved to terminal outcomes (notably ring_6).",
            "CUDA slice is deferred whenever external GPU compute jobs fail the two-step GPU-Idle Gate.",
        ],
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="RC2 A1 general-game self-play confirmation")
    parser.add_argument("--arena-out", type=Path, default=REPO_ROOT / "results/followup/arena.jsonl")
    parser.add_argument("--summary-out", type=Path, default=REPO_ROOT / "results/followup/summary.json")
    parser.add_argument("--gpu-wait-s", type=float, default=5.0)
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    summary = run_a1_confirmation(
        arena_path=args.arena_out,
        summary_path=args.summary_out,
        gpu_wait_s=args.gpu_wait_s,
        allow_cuda=not args.cpu_only,
    )
    print(
        json.dumps(
            {
                "node": summary["node"],
                "honest_verdict": summary["honest_verdict"],
                "cpu_all_timing_gates_passed": summary["cpu_all_timing_gates_passed"],
                "cuda_slice_status": summary["cuda_slice_status"],
                "arena_jsonl_bytes": summary["arena_jsonl_bytes"],
                "arena_record_counts": summary["arena_record_counts"],
                "cpu_slice_wall_s": summary["cpu_slice"]["slice_wall_s"],
                "cpu_contract_violations": summary["cpu_slice"]["contract_audit"]["selfplay_contract_violations"],
                "cpu_timing_gates": {
                    opp: {
                        "passed": summary["cpu_slice"]["timing_gates"][opp]["passed"],
                        "median_ratio": summary["cpu_slice"]["timing_gates"][opp]["median_ratio"],
                        "p90_ratio": summary["cpu_slice"]["timing_gates"][opp]["p90_ratio"],
                        "per_seed_ratios": summary["cpu_slice"]["timing_gates"][opp]["per_seed_ratios"],
                        "slice_reporting_mode": summary["cpu_slice"]["timing_gates"][opp]["slice_reporting_mode"],
                    }
                    for opp in OPPONENTS
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
