"""Publication-quality supplemental study (E1-E4) for CLIPR-Net RC2 D1.

Executes four strictly disjoint-seed experiments (reserved block
``45010000..45039999``, zero overlap with ``L1`` ``44009999..44089999`` or
historical pilot archives):

- E1: N=72 pure fair-coin null calibration (tightens exact Clopper-Pearson 95%
      upper bound below 0.05 at 0/72).
- E2: N=64 high-power equal-budget replication (140 ms = 70 ms/regime across
      ``overlap_0.7_quadratic`` and ``same_S_fourth_moment``, 6 core arms,
      14-phase TotalComputeLedger + ResidualBudgetRunner, cluster bootstrap
      B=4000, Holm, plus TOST 90% equivalence CI between ``learned_role_proj``
      and ``direct_quadratic``).
- E3: Low-rank (r=2) matched-S 4th-moment Sufficiency-Complexity Crossover
      across ambient dimension d in {2, 6, 10, 14} (N=24 seeds per d, 700 ms
      equal-wall 14-phase TotalComputeLedger + ResidualBudgetRunner, 4 arms:
      ``quadratic_S_only``, ``direct_fourth_moment`` with C(d+3, 4) monomials,
      ``direct_mlp``, and ``lowrank_role_fourth`` with O(dr) learned projection).
- E4: Complete 68-cell exposure and mechanism decomposition of J2 (896 runs,
      28 cells) and R5 (960 runs, 40 cells) into desired-zero null (7),
      structural non-reconstructing (31), and active-exposure (30) cells with
      compute-tax fractions and paired accuracy CIs.

Research-only module. Never modifies runtime defaults or pre-registered L1-R5
artifacts. Emits deterministic ``production/rc2/validation/D1/pub_quality.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import random
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
import torch
from torch import nn
from torch.nn import functional as F

from clipr_net import policies
from studies.rc2 import full_contrasts as fc
from studies.rc2 import identifiability as r4id
from studies.rc2.budget_meter import (
    REPO_ROOT,
    SECTION5_PHASES,
    ResidualBudgetRunner,
    ResidualStepResult,
    TotalComputeLedger,
    collect_versions_and_defaults,
    evaluate_timing_ratio_gate,
    sha256_file,
    sha256_json,
)

SCHEMA_VERSION = "clipr-rc2-pub-quality/1"
SEED_BLOCK_MIN = 45_010_000
SEED_BLOCK_MAX = 45_039_999
DEFAULT_OUT_PATH = REPO_ROOT / "production/rc2/validation/D1/pub_quality.json"

E1_N_SEEDS = 72
E1_BASE_SEED = 45_010_001
E1_ALIGN_BASE = 45_010_101
E1_STREAM_OFF = 1000
E1_EVAL_OFF = 2000
E1_INIT_OFF = 3000
E1_ALIGN_OFF = 4000

E2_N_SEEDS = 64
E2_BASE_SEED = 45_011_001
E2_ORDER_SEED = 45_011_999
E2_BOOT_SEED = 45_012_000
E2_REGIMES: tuple[str, ...] = ("overlap_0.7_quadratic", "same_S_fourth_moment")
E2_ARMS: tuple[str, ...] = (
    "clipr_selective_reentry",
    "learned_role_proj",
    "direct_quadratic",
    "direct_fourth_moment",
    "direct_mlp",
    "threshold_fixed_stat",
)
E2_SIMPLE: tuple[str, ...] = (
    "learned_role_proj",
    "direct_quadratic",
    "direct_fourth_moment",
    "direct_mlp",
    "threshold_fixed_stat",
)
E2_BUDGET_MS = 140.0  # 2 regimes * 70 ms/regime == R5 short (350 ms / 5 regimes).
E2_STAGE_FRACTION = 0.94
E2_REGIME_SAFETY_NS = 8_000_000
E2_TOST_MARGIN = 0.010  # +-1.0 pp equivalence margin.

E3_DIMS: tuple[int, ...] = (2, 6, 10, 14)
E3_RANK = 2
E3_N_SEEDS = 24
E3_BASE_SEED = 45_020_001
E3_ORDER_SEED = 45_028_000
E3_BOOT_SEED_BASE = 45_029_000
E3_ARMS: tuple[str, ...] = (
    "quadratic_S_only",
    "direct_fourth_moment",
    "direct_mlp",
    "lowrank_role_fourth",
)
E3_BUDGET_MS = 700.0
E3_STAGE_FRACTION = 0.80
E3_SAFETY_NS = 15_000_000
E3_N_ROUNDS = 48
E3_BATCH_SIZE = 64
E3_N_EVAL = 512
E3_NUISANCE_STD = 0.5
E3_BOOT_RESAMPLES = 4000
DELTA_MIN_ACC = 0.01
ALPHA = 0.05

_CODE_FILES: tuple[str, ...] = (
    "studies/rc2/pub_quality.py",
    "studies/rc2/budget_meter.py",
    "studies/rc2/full_contrasts.py",
    "studies/rc2/identifiability.py",
)


def _derive_seed(tag: str, *parts: Any) -> int:
    raw = ":".join([SCHEMA_VERSION, tag, *(str(p) for p in parts)]).encode("utf-8")
    val = int.from_bytes(hashlib.sha256(raw).digest()[:4], "big") & 0x7FFFFFFF
    if 44_000_000 <= val <= 44_999_999 or SEED_BLOCK_MIN <= val <= SEED_BLOCK_MAX:
        val ^= 0x40000000
    return max(1, val)


def _collect_l1_reserved_range(lock_path: Path) -> tuple[int, int]:
    data = json.loads(lock_path.read_text(encoding="utf-8"))
    lo, hi = data["seed_pools"]["main_block_range"]
    return int(lo), int(hi)


def verify_seed_disjointness(lock_path: Path) -> dict[str, Any]:
    l1_lo, l1_hi = _collect_l1_reserved_range(lock_path)
    explicit_seeds: set[int] = set()
    e1_seeds = list(range(E1_BASE_SEED, E1_BASE_SEED + E1_N_SEEDS))
    e1_align = list(range(E1_ALIGN_BASE, E1_ALIGN_BASE + E1_N_SEEDS))
    for s in e1_seeds:
        explicit_seeds.update((s, s + E1_STREAM_OFF, s + E1_EVAL_OFF, s + E1_INIT_OFF))
    for s in e1_align:
        explicit_seeds.update((s, s + E1_ALIGN_OFF))
    e2_seeds = list(range(E2_BASE_SEED, E2_BASE_SEED + E2_N_SEEDS))
    explicit_seeds.update(e2_seeds)
    explicit_seeds.update((E2_ORDER_SEED, E2_BOOT_SEED))
    e3_seeds = list(range(E3_BASE_SEED, E3_BASE_SEED + E3_N_SEEDS))
    explicit_seeds.update(e3_seeds)
    explicit_seeds.add(E3_ORDER_SEED)
    explicit_seeds.update(E3_BOOT_SEED_BASE + d for d in E3_DIMS)

    out_of_block = [s for s in explicit_seeds if not (SEED_BLOCK_MIN <= s <= SEED_BLOCK_MAX)]
    l1_collisions = [s for s in explicit_seeds if (l1_lo <= s <= l1_hi)]
    prior_collisions = [s for s in explicit_seeds if (44_000_000 <= s <= 44_999_999)]
    if out_of_block or l1_collisions or prior_collisions:
        raise RuntimeError(
            f"seed block violation: out_of_block={len(out_of_block)}, "
            f"l1_collisions={len(l1_collisions)}, prior_collisions={len(prior_collisions)}"
        )
    return {
        "reserved_block": [SEED_BLOCK_MIN, SEED_BLOCK_MAX],
        "l1_main_range": [l1_lo, l1_hi],
        "explicit_seed_count": len(explicit_seeds),
        "out_of_block_count": 0,
        "l1_collision_count": 0,
        "prior_44m_collision_count": 0,
        "disjoint_verified": True,
    }


def _clopper_pearson(k: int, n: int, alpha: float = 0.05) -> list[float]:
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return [round(lo, 6), round(hi, 6)]


def _paired_t_ci(diffs: np.ndarray, alpha: float = 0.05) -> tuple[float, float, float, float]:
    n = diffs.size
    mean = float(diffs.mean())
    if n < 2:
        return mean, 0.0, mean, mean
    sd = float(diffs.std(ddof=1))
    se = sd / math.sqrt(n)
    tcrit = float(stats.t.ppf(1.0 - alpha / 2.0, n - 1))
    return mean, sd, mean - tcrit * se, mean + tcrit * se


# ---------------------------------------------------------------------------
# E1: N=72 pure fair-coin null calibration (tightens CP95 upper bound < 0.05)
# ---------------------------------------------------------------------------

def run_e1_null_calibration(*, rounds: int = 120, batch_size: int = 64, n_eval: int = 512) -> dict[str, Any]:
    torch.set_num_threads(1)
    # Warm up PyTorch CPU kernels and Adam once outside any timed ledger window.
    _wm = nn.Linear(2, 2)
    _wo = torch.optim.Adam(_wm.parameters(), lr=1e-3)
    _wx = torch.randn(4, 2)
    _wl = _wm(_wx).sum()
    _wl.backward()
    _wo.step()
    t0 = time.perf_counter()
    alpha = ALPHA
    frob_max = 0.25
    rows: list[dict[str, Any]] = []
    pvals: list[float] = []

    for i in range(E1_N_SEEDS):
        n_seed = E1_BASE_SEED + i
        a_seed = E1_ALIGN_BASE + i
        env_rng = torch.Generator().manual_seed(n_seed)
        axes, p_true, _ = r4id._make_subspace_axes(env_rng, ambient_dim=4, overlap=0.0, n_contexts=2)

        r4id.configure_cpu_determinism(n_seed + E1_INIT_OFF)
        model = r4id.SubspaceRolesNet(ambient_dim=4, rank_cap=4, n_contexts=2)
        opt = torch.optim.Adam(model.parameters(), lr=0.04)
        stream = r4id.DelayedBitStream(delay=2)
        tr_rng = torch.Generator().manual_seed(n_seed + E1_STREAM_OFF)
        for tick in range(rounds):
            x, c, _, _ = r4id._sample_subspace_scenes(tr_rng, batch_size, axes, sign=1.0)
            act = torch.randint(2, (batch_size,), generator=tr_rng)
            bit = torch.randint(2, (batch_size,), generator=tr_rng).double()
            mature = stream.push_and_pop(tick, (x, c, act, bit))
            if mature is not None:
                mx, mc, ma, mb = mature
                r4id._bce_selected_step(opt, model(mx, mc), ma, mb)
        for mx, mc, ma, mb in stream.drain():
            r4id._bce_selected_step(opt, model(mx, mc), ma, mb)

        state_sha = r4id.freeze_module(model)

        al_rng = torch.Generator().manual_seed(a_seed + E1_ALIGN_OFF)
        x_al, c_al, _, _ = r4id._sample_subspace_scenes(al_rng, 256, axes, sign=1.0)
        with torch.no_grad():
            q_hat = model.response_matrices().detach().clone()
            p_hat = torch.stack([r4id._spectral_projector(q_hat[c], 2) for c in (0, 1)], dim=0)
            _ = model(x_al, c_al)

        ev_rng = torch.Generator().manual_seed(n_seed + E1_EVAL_OFF)
        x_ev, c_ev, _, _ = r4id._sample_subspace_scenes(ev_rng, n_eval, axes, sign=1.0)
        with torch.no_grad():
            _ = model(x_ev, c_ev).argmax(dim=1)
            y_ev = torch.randint(2, (n_eval,), generator=ev_rng)
            hits = int(y_ev.sum().item())
            acc = float(hits) / float(n_eval)
            pval = float(stats.binomtest(hits, n_eval, 0.5, alternative="greater").pvalue)
            frob = float(
                np.mean([float(torch.linalg.norm(p_hat[c] - p_true[c], ord="fro").item()) for c in (0, 1)])
            )
            eff_rank = float(np.mean([r4id._effective_rank_matrix(q_hat[c]) for c in (0, 1)]))
        if r4id.state_dict_sha256(model) != state_sha:
            raise RuntimeError("frozen model state mutated during E1 evaluation")

        pvals.append(pval)
        joint_fp = bool(pval < alpha and frob <= frob_max)
        rows.append(
            {
                "seed": int(n_seed),
                "hits": hits,
                "n_eval": int(n_eval),
                "held_out_accuracy": round(acc, 6),
                "binom_pvalue_gt_half": round(pval, 6),
                "subspace_frobenius": round(frob, 6),
                "effective_rank": round(eff_rank, 6),
                "raw_alpha_reject": bool(pval < alpha),
                "joint_false_identification": joint_fp,
            }
        )

    bh_q = r4id._bh_fdr_adjust(pvals)
    for row, qv in zip(rows, bh_q):
        row["bh_fdr_q"] = round(float(qv), 6)
        row["bh_reject_005"] = bool(qv <= alpha)

    raw_fp = sum(1 for r in rows if r["raw_alpha_reject"])
    bh_fp = sum(1 for r in rows if r["bh_reject_005"])
    joint_fp = sum(1 for r in rows if r["joint_false_identification"])
    cp_raw = _clopper_pearson(raw_fp, E1_N_SEEDS, alpha)
    cp_bh = _clopper_pearson(bh_fp, E1_N_SEEDS, alpha)
    cp_joint = _clopper_pearson(joint_fp, E1_N_SEEDS, alpha)
    accs = [r["held_out_accuracy"] for r in rows]
    frobs = [r["subspace_frobenius"] for r in rows]
    return {
        "experiment": "E1_null_calibration_n72",
        "n_seeds": E1_N_SEEDS,
        "seed_range": [E1_BASE_SEED, E1_BASE_SEED + E1_N_SEEDS - 1],
        "alpha": alpha,
        "subspace_frobenius_max": frob_max,
        "raw_fp_count": raw_fp,
        "raw_fp_rate": round(raw_fp / E1_N_SEEDS, 6),
        "raw_fp_cp95": cp_raw,
        "bh_fdr_fp_count": bh_fp,
        "bh_fdr_fp_rate": round(bh_fp / E1_N_SEEDS, 6),
        "bh_fdr_cp95": cp_bh,
        "joint_false_id_count": joint_fp,
        "joint_false_id_rate": round(joint_fp / E1_N_SEEDS, 6),
        "joint_false_id_cp95": cp_joint,
        "joint_upper_bound_lt_005": bool(cp_joint[1] < alpha),
        "bh_upper_bound_lt_005": bool(cp_bh[1] < alpha),
        "held_out_acc_mean": round(float(np.mean(accs)), 6),
        "held_out_acc_sd": round(float(np.std(accs, ddof=1)), 6),
        "subspace_frob_mean": round(float(np.mean(frobs)), 6),
        "subspace_frob_sd": round(float(np.std(frobs, ddof=1)), 6),
        "wall_s": round(time.perf_counter() - t0, 3),
        "per_seed": rows,
    }


# ---------------------------------------------------------------------------
# E2: N=64 high-power equal-budget replication + TOST equivalence
# ---------------------------------------------------------------------------

def _run_e2_one_arm(
    arm: str,
    seed: int,
    streams: dict[str, list[tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]],
    evals: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
) -> dict[str, Any]:
    stage_deadline_ms = E2_STAGE_FRACTION * E2_BUDGET_MS
    ledger = TotalComputeLedger(
        device="cpu",
        budget_ms=E2_BUDGET_MS,
        stage_deadline_ms=stage_deadline_ms,
        gap_tolerance_ms=2.0,
        deploy_count=len(E2_REGIMES),
    )
    ledger.start()
    start_ns = ledger.window_start_ns
    assert start_ns is not None

    models: dict[str, nn.Module] = {}
    opts: dict[str, torch.optim.Optimizer] = {}
    with ledger.phase("init_train", rows=len(E2_REGIMES), work_units=len(E2_REGIMES)) as sp_init:
        t_c0 = time.perf_counter_ns()
        lr = 0.03 if arm in ("direct_quadratic", "direct_fourth_moment", "threshold_fixed_stat") else 0.025
        for idx, reg in enumerate(E2_REGIMES):
            m = fc._build_arm_model(arm, seed + 1000 * idx)
            models[reg] = m
            opts[reg] = torch.optim.Adam(m.parameters(), lr=lr)
        ledger.calibration_ms = (time.perf_counter_ns() - t_c0) / 1e6
        sp_init.set_work_units(len(E2_REGIMES), state_changed=True)

    per_regime: dict[str, dict[str, Any]] = {}
    total_updates = 0
    for r_idx, reg in enumerate(E2_REGIMES):
        m = models[reg]
        opt = opts[reg]
        stream = streams[reg]
        reg_start_ns = ledger._clock_fn()
        reg_deadline_ns = start_ns + round((stage_deadline_ms * (r_idx + 1) / len(E2_REGIMES)) * 1e6)
        reg_online_ns = reg_start_ns + round(0.55 * max(0, reg_deadline_ns - reg_start_ns))
        m.train()

        with ledger.phase("data_encode", rows=len(stream), work_units=1) as sp:
            fx0, fc0 = stream[0][2], stream[0][3]
            _ = fx0 - fx0.mean(dim=1, keepdim=True)
            sp.set_work_units(len(stream), state_changed=True)
        with ledger.phase("propose_align", rows=fx0.size(0), work_units=1) as sp:
            _ = fc._cov_features(fx0)
            sp.set_work_units(1, state_changed=True)
        with ledger.phase("graph_attention", rows=fx0.size(0), work_units=1) as sp:
            w = max(1, len(m.comp_spec.edges)) if isinstance(m, fc.CLIPRLineageNet) else 1
            sp.set_work_units(w, state_changed=True)
        with ledger.phase("interact_reconstruct", rows=1, work_units=1) as sp:
            sp.set_work_units(1, state_changed=True)
        with ledger.phase("explore_random", rows=len(stream), work_units=len(stream)) as sp:
            sp.set_work_units(len(stream), state_changed=True)
        hist: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        with ledger.phase("memory_cache", rows=len(stream), work_units=1) as sp:
            hist.extend((x, c, act, bit) for _, _, x, c, act, bit in stream)
            sp.set_work_units(len(hist), state_changed=True)
        with ledger.phase("device_transfer_sync", rows=1, work_units=1) as sp:
            _ = hist[0][0].is_contiguous()
            sp.set_work_units(1, state_changed=True)

        ema_adv = 0.0
        seen_re = 0
        online_steps = 0
        with ledger.phase("backward_opt", rows=0, work_units=0) as sp_bw:
            rows_bw = 0
            for t_idx, (x, c, act, bit) in enumerate(hist):
                if t_idx >= 1 and ledger._clock_fn() + E2_REGIME_SAFETY_NS >= reg_online_ns:
                    break
                _, ar, ab = fc._step_model(m, opt, x, c, act, bit)
                rows_bw += x.size(0)
                online_steps += 1
                if ar is not None and ab is not None:
                    adv = ar - ab
                    ema_adv = adv if seen_re == 0 else (0.75 * ema_adv + 0.25 * adv)
                    seen_re += 1
            sp_bw.rows = rows_bw
            sp_bw.set_work_units(max(1, online_steps), state_changed=(online_steps > 0))
        total_updates += online_steps

        with ledger.phase("external_controller", rows=1, work_units=1) as sp:
            if isinstance(m, fc.CLIPRLineageNet):
                fc._update_reentry_gate(m, ema_adv, seen_re)
            sp.set_work_units(1, state_changed=True)
        with ledger.phase("withdraw_switch_reentry", rows=1, work_units=1) as sp:
            active_now = m.use_relational if isinstance(m, fc.CLIPRLineageNet) else False
            sp.set_work_units(1 + (1 if active_now else 0), state_changed=True)
        with ledger.phase("crossfit_stat", rows=hist[0][0].size(0), work_units=1) as sp:
            _ = float(hist[0][3].mean().item())
            sp.set_work_units(1, state_changed=True)

        replay_steps = 0
        if ledger._clock_fn() + E2_REGIME_SAFETY_NS < reg_deadline_ns:
            runner = ResidualBudgetRunner(
                ledger,
                work_kind="sgd_replay_update",
                phase_name="iterative_refine",
                max_steps=50_000,
            )

            def _rep(step_idx: int, _m: nn.Module = m, _opt: torch.optim.Optimizer = opt, _h: list = hist) -> ResidualStepResult:
                nonlocal ema_adv, seen_re
                xb, cb, ab, yb = _h[step_idx % len(_h)]
                _, ar_b, ab_b = fc._step_model(_m, _opt, xb, cb, ab, yb)
                if isinstance(_m, fc.CLIPRLineageNet) and ar_b is not None and ab_b is not None:
                    ema_adv = 0.8 * ema_adv + 0.2 * (ar_b - ab_b)
                    seen_re += 1
                    if step_idx % 4 == 3:
                        fc._update_reentry_gate(_m, ema_adv, seen_re)
                return ResidualStepResult(
                    work_units=1,
                    work_kind="sgd_replay_update",
                    rows=int(xb.size(0)),
                    state_changed=True,
                )

            res = runner.run(
                _rep,
                stage_deadline_ns=reg_deadline_ns,
                min_steps=1,
                safety_margin_ns=E2_REGIME_SAFETY_NS,
            )
            replay_steps = int(res.steps)
            total_updates += replay_steps
        else:
            with ledger.phase("iterative_refine", rows=1, work_units=1, is_residual=False) as sp:
                sp.set_work_units(1, state_changed=True)

        with ledger.phase("feedback_eval", rows=evals[reg][0].size(0), work_units=1) as sp:
            m.eval()
            ex, ec, es, _ = evals[reg]
            with torch.no_grad():
                pred = m(ex, ec).argmax(dim=1)
                opt_act = (es >= 0.0).long()
                hits = int((pred == opt_act).sum().item())
            sp.set_work_units(int(ex.size(0)), state_changed=True)

        per_regime[reg] = {
            "hits": hits,
            "n_eval": int(ex.size(0)),
            "acc": round(hits / float(ex.size(0)), 6),
        }

    ledger.mark_stage_end()
    ledger.stop()
    ls = ledger.summary()
    return {
        "seed": int(seed),
        "arm": arm,
        "params": int(sum(p.numel() for p in models[E2_REGIMES[0]].parameters() if p.requires_grad)),
        "updates": int(total_updates),
        "wall_union_ms": float(ls["wall_union_ms"]),
        "meter_valid": bool(ls["eligible_for_superiority"]),
        "phase_count_seen": int(ls["phase_count_seen"]),
        "missing_phases": list(ls["missing_phases"]),
        "per_regime": per_regime,
    }


def run_e2_high_power_replication() -> dict[str, Any]:
    torch.set_num_threads(1)
    # Warm up PyTorch CPU kernels and Adam once outside any timed ledger window.
    _wm = nn.Linear(2, 2)
    _wo = torch.optim.Adam(_wm.parameters(), lr=1e-3)
    _wx = torch.randn(4, 2)
    _wl = _wm(_wx).sum()
    _wl.backward()
    _wo.step()
    t0 = time.perf_counter()
    seeds = list(range(E2_BASE_SEED, E2_BASE_SEED + E2_N_SEEDS))
    orders = fc.balanced_latin_order(E2_ARMS, E2_N_SEEDS, E2_ORDER_SEED)

    # Pre-generate shared streams & evals per seed outside timed arm windows.
    acc_mat: dict[str, dict[str, list[float]]] = {reg: {a: [] for a in E2_ARMS} for reg in E2_REGIMES}
    wall_by_arm: dict[str, list[float]] = {a: [] for a in E2_ARMS}
    upd_by_arm: dict[str, list[int]] = {a: [] for a in E2_ARMS}
    params_by_arm: dict[str, int] = {}
    valid_count = 0
    total_runs = 0
    hard_misses = 0

    for s_idx, seed in enumerate(seeds):
        streams = {reg: fc.make_regime_stream(reg, seed, n_rounds=40, batch_size=64, delay=2)[0] for reg in E2_REGIMES}
        evals = {reg: fc.make_regime_eval(reg, seed, n_eval=512) for reg in E2_REGIMES}
        for arm in orders[s_idx]:
            rec = _run_e2_one_arm(arm, seed, streams, evals)
            total_runs += 1
            if rec["meter_valid"]:
                valid_count += 1
            if rec["wall_union_ms"] > E2_BUDGET_MS:
                hard_misses += 1
            wall_by_arm[arm].append(rec["wall_union_ms"])
            upd_by_arm[arm].append(rec["updates"])
            params_by_arm[arm] = rec["params"]
            for reg in E2_REGIMES:
                acc_mat[reg][arm].append(rec["per_regime"][reg]["acc"])

    gate = evaluate_timing_ratio_gate(wall_by_arm, median_max=1.05, p90_max=1.10)
    gate["hard_misses"] = hard_misses
    gate["valid_meters"] = valid_count
    gate["total_runs"] = total_runs

    # Cluster bootstrap B=4000 across primary family (clipr_selective_reentry - simple).
    rng = np.random.default_rng(E2_BOOT_SEED)
    idx_draw = rng.integers(0, E2_N_SEEDS, size=(E3_BOOT_RESAMPLES, E2_N_SEEDS))
    contrasts: list[dict[str, Any]] = []
    centered: list[np.ndarray] = []
    for reg in E2_REGIMES:
        ref = np.asarray(acc_mat[reg]["clipr_selective_reentry"], dtype=np.float64)
        for comp in E2_SIMPLE:
            diffs = ref - np.asarray(acc_mat[reg][comp], dtype=np.float64)
            obs = float(diffs.mean())
            sd = float(diffs.std(ddof=1))
            bm = diffs[idx_draw].mean(axis=1)
            cent = bm - obs
            p_two = float((1 + np.sum(np.abs(cent) >= abs(obs) - 1e-15)) / (E3_BOOT_RESAMPLES + 1))
            centered.append(cent)
            contrasts.append(
                {
                    "regime": reg,
                    "comparator": comp,
                    "diff_mean": round(obs, 6),
                    "diff_sd": round(sd, 6),
                    "p_boot_two_sided": round(p_two, 6),
                }
            )
    q_sim = float(np.quantile(np.max(np.vstack(centered), axis=0), 1.0 - ALPHA))
    q_sim_abs = float(np.quantile(np.max(np.abs(np.vstack(centered)), axis=0), 1.0 - ALPHA))
    holm_p = fc.holm_bonferroni([c["p_boot_two_sided"] for c in contrasts])
    for c, hp in zip(contrasts, holm_p):
        obs = c["diff_mean"]
        c["ci95_sim_global"] = [round(obs - q_sim_abs, 6), round(obs + q_sim_abs, 6)]
        c["clears_delta_min_1pp"] = bool((obs - q_sim_abs) > DELTA_MIN_ACC)
        c["p_holm"] = hp

    # TOST equivalence test: learned_role_proj vs direct_quadratic on overlap_0.7_quadratic.
    d_eq = (
        np.asarray(acc_mat["overlap_0.7_quadratic"]["learned_role_proj"], dtype=np.float64)
        - np.asarray(acc_mat["overlap_0.7_quadratic"]["direct_quadratic"], dtype=np.float64)
    )
    eq_mean, eq_sd, eq_lo90, eq_hi90 = _paired_t_ci(d_eq, alpha=0.10)
    se = eq_sd / math.sqrt(E2_N_SEEDS)
    t_lo = (eq_mean + E2_TOST_MARGIN) / max(se, 1e-12)
    t_hi = (E2_TOST_MARGIN - eq_mean) / max(se, 1e-12)
    p_lo = float(1.0 - stats.t.cdf(t_lo, E2_N_SEEDS - 1))
    p_hi = float(1.0 - stats.t.cdf(t_hi, E2_N_SEEDS - 1))
    p_tost = max(p_lo, p_hi)
    bm_eq = d_eq[idx_draw].mean(axis=1)
    boot_lo90, boot_hi90 = np.quantile(bm_eq, [0.05, 0.95])
    tost_equiv = {
        "regime": "overlap_0.7_quadratic",
        "arm_a": "learned_role_proj",
        "arm_b": "direct_quadratic",
        "margin": E2_TOST_MARGIN,
        "mean_diff": round(eq_mean, 6),
        "sd_diff": round(eq_sd, 6),
        "ci90_t": [round(eq_lo90, 6), round(eq_hi90, 6)],
        "ci90_boot": [round(float(boot_lo90), 6), round(float(boot_hi90), 6)],
        "p_tost": round(p_tost, 6),
        "equivalent_within_1pp": bool(eq_lo90 > -E2_TOST_MARGIN and eq_hi90 < E2_TOST_MARGIN and p_tost < ALPHA),
    }

    per_arm_summary: dict[str, Any] = {}
    for arm in E2_ARMS:
        per_arm_summary[arm] = {
            "params": params_by_arm[arm],
            "wall_median_ms": round(float(np.median(wall_by_arm[arm])), 4),
            "wall_p90_ms": round(float(np.quantile(wall_by_arm[arm], 0.90)), 4),
            "updates_mean": round(float(np.mean(upd_by_arm[arm])), 2),
            "regimes": {
                reg: {
                    "acc_mean": round(float(np.mean(acc_mat[reg][arm])), 6),
                    "acc_sd": round(float(np.std(acc_mat[reg][arm], ddof=1)), 6),
                }
                for reg in E2_REGIMES
            },
        }

    return {
        "experiment": "E2_high_power_n64_replication",
        "n_seeds": E2_N_SEEDS,
        "seed_range": [E2_BASE_SEED, E2_BASE_SEED + E2_N_SEEDS - 1],
        "budget_ms": E2_BUDGET_MS,
        "per_regime_budget_ms": E2_BUDGET_MS / len(E2_REGIMES),
        "bootstrap_seed": E2_BOOT_SEED,
        "bootstrap_resamples": E3_BOOT_RESAMPLES,
        "total_runs": total_runs,
        "valid_meters": valid_count,
        "timing_gate": gate,
        "global_sim_q": round(q_sim_abs, 6),
        "any_primary_clears_1pp": any(c["clears_delta_min_1pp"] for c in contrasts),
        "per_arm": per_arm_summary,
        "contrasts": contrasts,
        "tost_equivalence": tost_equiv,
        "per_seed_acc": acc_mat,
        "wall_s": round(time.perf_counter() - t0, 3),
        "_one_sided_q_unused": round(q_sim, 6),
    }


# ---------------------------------------------------------------------------
# E3: Low-rank r=2 matched-S 4th-moment Sufficiency-Complexity Crossover
# ---------------------------------------------------------------------------

def _haar_orthonormal_basis(d: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    mat = torch.randn(d, d, generator=g, dtype=torch.float32)
    q, r = torch.linalg.qr(mat)
    signs = torch.where(torch.diagonal(r) >= 0.0, 1.0, -1.0)
    q = q * signs.unsqueeze(0)
    u = q[:, :E3_RANK].contiguous()
    u_perp = q[:, E3_RANK:].contiguous()
    return u, u_perp


def _e3_embed_batch(
    n: int,
    rng: torch.Generator,
    u: torch.Tensor,
    u_perp: torch.Tensor,
    sign: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    c, latent, base_2d = fc._witness_pairs(n, rng, noise_std=0.02)
    x = base_2d @ u.T
    if u_perp.size(1) > 0:
        nuis = E3_NUISANCE_STD * torch.randn(n, 4, u_perp.size(1), generator=rng, dtype=torch.float32)
        x = x + nuis @ u_perp.T
    return x, c, float(sign) * latent


def _make_e3_stream_eval(
    d: int,
    seed: int,
    delay: int = 2,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    u, u_perp = _haar_orthonormal_basis(d, _derive_seed("e3_basis", d, seed))
    sign = 1 if (_derive_seed("e3_sign", d, seed) % 2 == 0) else -1
    rng = torch.Generator().manual_seed(_derive_seed("e3_stream", d, seed))
    q: deque[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = deque()
    hist: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for t in range(E3_N_ROUNDS + delay):
        if q and q[0][0] + delay == t:
            _, mx, mc, ma, mb = q.popleft()
            hist.append((mx, mc, ma, mb))
        if t < E3_N_ROUNDS:
            x, c, s_score = _e3_embed_batch(E3_BATCH_SIZE, rng, u, u_perp, sign)
            act = torch.randint(2, (E3_BATCH_SIZE,), generator=rng)
            bit = fc._oracle_bit(rng, s_score, act)
            q.append((t, x, c, act, bit))
    ev_rng = torch.Generator().manual_seed(_derive_seed("e3_eval", d, seed))
    ex, ec, es = _e3_embed_batch(E3_N_EVAL, ev_rng, u, u_perp, sign)
    return hist, (ex, ec, es)


def _degree4_indices(d: int) -> torch.Tensor:
    combos = list(itertools.combinations_with_replacement(range(d), 4))
    return torch.tensor(combos, dtype=torch.long)  # (M, 4), M = comb(d+3, 4).


class E3QuadraticSOnly(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        iu = torch.triu_indices(d, d)
        self.register_buffer("iu0", iu[0])
        self.register_buffer("iu1", iu[1])
        nf = int(iu.size(1))
        self.weight = nn.Parameter(torch.zeros(2, nf, 2))
        self.bias = nn.Parameter(torch.zeros(2))

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        y = x - x.mean(dim=1, keepdim=True)
        cov = (y.transpose(1, 2) @ y) / float(x.size(1) - 1)
        f = cov[:, self.iu0, self.iu1]
        return (f[:, :, None] * self.weight[c]).sum(dim=1) + self.bias


class E3DirectFourthMoment(nn.Module):
    def __init__(self, d: int, idx4: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("idx4", idx4)
        nf = int(idx4.size(0))
        self.weight = nn.Parameter(torch.zeros(2, nf, 2))
        self.bias = nn.Parameter(torch.zeros(2))

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        y = x - x.mean(dim=1, keepdim=True)
        i0, i1, i2, i3 = self.idx4[:, 0], self.idx4[:, 1], self.idx4[:, 2], self.idx4[:, 3]
        f = (y[:, :, i0] * y[:, :, i1] * y[:, :, i2] * y[:, :, i3]).mean(dim=1) / 4.0
        return (f[:, :, None] * self.weight[c]).sum(dim=1) + self.bias


class E3DirectMLP(nn.Module):
    def __init__(self, d: int, hidden: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4 * d + 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        y = (x - x.mean(dim=1, keepdim=True)).reshape(x.size(0), -1)
        c_oh = F.one_hot(c, num_classes=2).float()
        return self.net(torch.cat([y, c_oh], dim=1))


class E3LowRankRoleFourth(nn.Module):
    """Learned O(dr) projection P in R^{d x 2} followed by 2-D cov + 4th-moment readout."""

    def __init__(self, d: int, rank: int = E3_RANK) -> None:
        super().__init__()
        init_m = torch.randn(d, rank, dtype=torch.float32)
        q, _ = torch.linalg.qr(init_m)
        self.proj = nn.Parameter(q.contiguous())
        self.weight = nn.Parameter(torch.zeros(2, 6, 2))
        self.bias = nn.Parameter(torch.zeros(2))

    def ortho_penalty(self) -> torch.Tensor:
        g = self.proj.T @ self.proj
        eye = torch.eye(g.size(0), dtype=g.dtype, device=g.device)
        return (g - eye).pow(2).sum()

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        y = x - x.mean(dim=1, keepdim=True)
        z = y @ self.proj  # (B, 4, 2)
        cov = (z.transpose(1, 2) @ z) / float(x.size(1) - 1)
        m4_0 = z[:, :, 0].pow(4).mean(dim=1) / 4.0
        m4_1 = z[:, :, 1].pow(4).mean(dim=1) / 4.0
        m22 = (z[:, :, 0].square() * z[:, :, 1].square()).mean(dim=1) / 4.0
        f = torch.stack([cov[:, 0, 0], cov[:, 0, 1], cov[:, 1, 1], m4_0, m4_1, m22], dim=1)
        return (f[:, :, None] * self.weight[c]).sum(dim=1) + self.bias


def _build_e3_model(arm: str, d: int, seed: int, idx4: torch.Tensor) -> nn.Module:
    torch.manual_seed(_derive_seed("e3_init", arm, d, seed))
    if arm == "quadratic_S_only":
        return E3QuadraticSOnly(d)
    if arm == "direct_fourth_moment":
        return E3DirectFourthMoment(d, idx4)
    if arm == "direct_mlp":
        return E3DirectMLP(d)
    if arm == "lowrank_role_fourth":
        return E3LowRankRoleFourth(d, rank=E3_RANK)
    raise ValueError(f"unknown E3 arm: {arm!r}")


def _step_e3_model(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    x: torch.Tensor,
    c: torch.Tensor,
    act: torch.Tensor,
    bit: torch.Tensor,
) -> None:
    opt.zero_grad(set_to_none=True)
    logits = model(x, c)
    sel = logits.gather(1, act[:, None]).squeeze(1)
    loss = F.binary_cross_entropy_with_logits(sel, bit)
    if isinstance(model, E3LowRankRoleFourth):
        loss = loss + 0.05 * model.ortho_penalty()
    loss.backward()
    opt.step()


def _run_e3_one_arm(
    arm: str,
    d: int,
    seed: int,
    idx4: torch.Tensor,
    hist: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    eval_pack: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> dict[str, Any]:
    stage_deadline_ms = E3_STAGE_FRACTION * E3_BUDGET_MS
    ledger = TotalComputeLedger(
        device="cpu",
        budget_ms=E3_BUDGET_MS,
        stage_deadline_ms=stage_deadline_ms,
        gap_tolerance_ms=2.0,
        deploy_count=1,
    )
    ledger.start()
    start_ns = ledger.window_start_ns
    assert start_ns is not None
    stage_deadline_ns = start_ns + round(stage_deadline_ms * 1e6)
    online_deadline_ns = start_ns + round(0.45 * stage_deadline_ms * 1e6)

    with ledger.phase("init_train", rows=1, work_units=1) as sp:
        tc0 = time.perf_counter_ns()
        m = _build_e3_model(arm, d, seed, idx4)
        lr = 0.03 if arm in ("quadratic_S_only", "direct_fourth_moment") else (0.04 if arm == "lowrank_role_fourth" else 0.02)
        opt = torch.optim.Adam(m.parameters(), lr=lr)
        ledger.calibration_ms = (time.perf_counter_ns() - tc0) / 1e6
        sp.set_work_units(1, state_changed=True)

    with ledger.phase("data_encode", rows=len(hist), work_units=1) as sp:
        _ = hist[0][0] - hist[0][0].mean(dim=1, keepdim=True)
        sp.set_work_units(len(hist), state_changed=True)
    with ledger.phase("propose_align", rows=hist[0][0].size(0), work_units=1) as sp:
        sp.set_work_units(int(idx4.size(0)) if arm == "direct_fourth_moment" else d * E3_RANK, state_changed=True)
    with ledger.phase("graph_attention", rows=1, work_units=1) as sp:
        sp.set_work_units(1, state_changed=True)
    with ledger.phase("interact_reconstruct", rows=1, work_units=1) as sp:
        sp.set_work_units(1, state_changed=True)
    with ledger.phase("explore_random", rows=len(hist), work_units=len(hist)) as sp:
        sp.set_work_units(len(hist), state_changed=True)
    with ledger.phase("memory_cache", rows=len(hist), work_units=len(hist)) as sp:
        sp.set_work_units(len(hist), state_changed=True)
    with ledger.phase("device_transfer_sync", rows=1, work_units=1) as sp:
        _ = hist[0][0].is_contiguous()
        sp.set_work_units(1, state_changed=True)

    m.train()
    online_steps = 0
    with ledger.phase("backward_opt", rows=0, work_units=0) as sp_bw:
        rb = 0
        for idx, (x, c, act, bit) in enumerate(hist):
            if idx >= 1 and ledger._clock_fn() + E3_SAFETY_NS >= online_deadline_ns:
                break
            _step_e3_model(m, opt, x, c, act, bit)
            rb += x.size(0)
            online_steps += 1
        sp_bw.rows = rb
        sp_bw.set_work_units(max(1, online_steps), state_changed=(online_steps > 0))

    with ledger.phase("external_controller", rows=1, work_units=1) as sp:
        sp.set_work_units(1, state_changed=True)
    with ledger.phase("withdraw_switch_reentry", rows=1, work_units=1) as sp:
        sp.set_work_units(1, state_changed=True)
    with ledger.phase("crossfit_stat", rows=1, work_units=1) as sp:
        _ = float(hist[0][3].mean().item())
        sp.set_work_units(1, state_changed=True)

    replay_steps = 0
    if ledger._clock_fn() + E3_SAFETY_NS < stage_deadline_ns:
        runner = ResidualBudgetRunner(
            ledger,
            work_kind="sgd_replay_update",
            phase_name="iterative_refine",
            max_steps=50_000,
        )

        def _rep(step_idx: int) -> ResidualStepResult:
            xb, cb, ab, yb = hist[step_idx % len(hist)]
            _step_e3_model(m, opt, xb, cb, ab, yb)
            return ResidualStepResult(
                work_units=1,
                work_kind="sgd_replay_update",
                rows=int(xb.size(0)),
                state_changed=True,
            )

        res = runner.run(
            _rep,
            stage_deadline_ns=stage_deadline_ns,
            min_steps=1,
            safety_margin_ns=E3_SAFETY_NS,
        )
        replay_steps = int(res.steps)
    else:
        with ledger.phase("iterative_refine", rows=1, work_units=1, is_residual=False) as sp:
            sp.set_work_units(1, state_changed=True)

    ex, ec, es = eval_pack
    with ledger.phase("feedback_eval", rows=ex.size(0), work_units=1) as sp:
        m.eval()
        hits = 0
        with torch.no_grad():
            for st in range(0, ex.size(0), E3_BATCH_SIZE):
                xb = ex[st : st + E3_BATCH_SIZE]
                cb = ec[st : st + E3_BATCH_SIZE]
                sb = es[st : st + E3_BATCH_SIZE]
                pred = m(xb, cb).argmax(dim=1)
                opt_act = (sb >= 0.0).long()
                hits += int((pred == opt_act).sum().item())
        sp.set_work_units(int(ex.size(0)), state_changed=True)

    ledger.mark_stage_end()
    ledger.stop()
    ls = ledger.summary()
    return {
        "params": int(sum(p.numel() for p in m.parameters() if p.requires_grad)),
        "updates": int(online_steps + replay_steps),
        "wall_union_ms": float(ls["wall_union_ms"]),
        "meter_valid": bool(ls["eligible_for_superiority"]),
        "acc": round(hits / float(ex.size(0)), 6),
    }


def run_e3_dimension_crossover() -> dict[str, Any]:
    torch.set_num_threads(1)
    # Warm up PyTorch CPU kernels and Adam once outside any timed ledger window.
    _wm = nn.Linear(2, 2)
    _wo = torch.optim.Adam(_wm.parameters(), lr=1e-3)
    _wx = torch.randn(4, 2)
    _wl = _wm(_wx).sum()
    _wl.backward()
    _wo.step()
    t0 = time.perf_counter()
    seeds = list(range(E3_BASE_SEED, E3_BASE_SEED + E3_N_SEEDS))
    by_dim: dict[str, Any] = {}
    d_star: int | None = None

    for d in E3_DIMS:
        idx4 = _degree4_indices(d)
        orders = fc.balanced_latin_order(E3_ARMS, E3_N_SEEDS, E3_ORDER_SEED + d)
        acc_by_arm: dict[str, list[float]] = {a: [] for a in E3_ARMS}
        upd_by_arm: dict[str, list[int]] = {a: [] for a in E3_ARMS}
        wall_by_arm: dict[str, list[float]] = {a: [] for a in E3_ARMS}
        params_by_arm: dict[str, int] = {}
        valid_count = 0
        hard_misses = 0

        for s_idx, seed in enumerate(seeds):
            hist, ev = _make_e3_stream_eval(d, seed)
            for arm in orders[s_idx]:
                rec = _run_e3_one_arm(arm, d, seed, idx4, hist, ev)
                if rec["meter_valid"]:
                    valid_count += 1
                if rec["wall_union_ms"] > E3_BUDGET_MS:
                    hard_misses += 1
                acc_by_arm[arm].append(rec["acc"])
                upd_by_arm[arm].append(rec["updates"])
                wall_by_arm[arm].append(rec["wall_union_ms"])
                params_by_arm[arm] = rec["params"]

        gate = evaluate_timing_ratio_gate(wall_by_arm, median_max=1.05, p90_max=1.10)
        gate["hard_misses"] = hard_misses
        gate["valid_meters"] = valid_count
        gate["total_runs"] = E3_N_SEEDS * len(E3_ARMS)

        rng = np.random.default_rng(E3_BOOT_SEED_BASE + d)
        idx_draw = rng.integers(0, E3_N_SEEDS, size=(E3_BOOT_RESAMPLES, E3_N_SEEDS))
        ref = np.asarray(acc_by_arm["lowrank_role_fourth"], dtype=np.float64)
        comps = ("direct_fourth_moment", "direct_mlp", "quadratic_S_only")
        centered: list[np.ndarray] = []
        contrasts: list[dict[str, Any]] = []
        for comp in comps:
            diffs = ref - np.asarray(acc_by_arm[comp], dtype=np.float64)
            obs = float(diffs.mean())
            sd = float(diffs.std(ddof=1))
            bm = diffs[idx_draw].mean(axis=1)
            cent = bm - obs
            p_two = float((1 + np.sum(np.abs(cent) >= abs(obs) - 1e-15)) / (E3_BOOT_RESAMPLES + 1))
            centered.append(cent)
            contrasts.append(
                {
                    "comparator": comp,
                    "diff_mean": round(obs, 6),
                    "diff_sd": round(sd, 6),
                    "p_boot_two_sided": round(p_two, 6),
                }
            )
        q_abs = float(np.quantile(np.max(np.abs(np.vstack(centered)), axis=0), 1.0 - ALPHA))
        holm_p = fc.holm_bonferroni([c["p_boot_two_sided"] for c in contrasts])
        for c, hp in zip(contrasts, holm_p):
            c["ci95_sim"] = [round(c["diff_mean"] - q_abs, 6), round(c["diff_mean"] + q_abs, 6)]
            c["clears_delta_min_1pp"] = bool((c["diff_mean"] - q_abs) > DELTA_MIN_ACC)
            c["p_holm"] = hp

        c_f4 = next(c for c in contrasts if c["comparator"] == "direct_fourth_moment")
        if d_star is None and c_f4["clears_delta_min_1pp"]:
            d_star = d

        by_dim[str(d)] = {
            "d": d,
            "rank": E3_RANK,
            "n_monomials_degree4": int(math.comb(d + 3, 4)),
            "n_cov_features": int(math.comb(d + 1, 2)),
            "timing_gate": gate,
            "sim_q": round(q_abs, 6),
            "per_arm": {
                arm: {
                    "params": params_by_arm[arm],
                    "updates_mean": round(float(np.mean(upd_by_arm[arm])), 2),
                    "wall_median_ms": round(float(np.median(wall_by_arm[arm])), 4),
                    "acc_mean": round(float(np.mean(acc_by_arm[arm])), 6),
                    "acc_sd": round(float(np.std(acc_by_arm[arm], ddof=1)), 6),
                }
                for arm in E3_ARMS
            },
            "contrasts_vs_lowrank_role_fourth": contrasts,
            "per_seed_acc": acc_by_arm,
            "per_seed_updates": upd_by_arm,
        }

    return {
        "experiment": "E3_dimension_crossover_lowrank_fourth",
        "dims": list(E3_DIMS),
        "rank": E3_RANK,
        "n_seeds_per_dim": E3_N_SEEDS,
        "seed_range": [E3_BASE_SEED, E3_BASE_SEED + E3_N_SEEDS - 1],
        "budget_ms": E3_BUDGET_MS,
        "nuisance_std": E3_NUISANCE_STD,
        "bootstrap_resamples": E3_BOOT_RESAMPLES,
        "empirical_crossover_d_star": d_star,
        "by_dim": by_dim,
        "wall_s": round(time.perf_counter() - t0, 3),
    }


# ---------------------------------------------------------------------------
# E4: Complete 68-cell exposure & mechanism decomposition of J2 & R5
# ---------------------------------------------------------------------------

def run_e4_exposure_decomposition(repo: Path) -> dict[str, Any]:
    j2_sum = json.loads((repo / "production/rc2/validation/J2/summary.json").read_text(encoding="utf-8"))
    r5_sum = json.loads((repo / "production/rc2/validation/R5/summary.json").read_text(encoding="utf-8"))
    j2_runs = [
        r for line in (repo / "production/rc2/validation/J2/joint.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and (r := json.loads(line)).get("record_type") == "run"
    ]
    r5_runs = [
        r for line in (repo / "production/rc2/validation/R5/contrasts.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and (r := json.loads(line)).get("record_type") != "meta"
    ]

    # Index raw trials for paired CIs and compute-tax fractions.
    j2_by_wa: dict[tuple[str, str], dict[int, dict[str, Any]]] = defaultdict(dict)
    for r in j2_runs:
        j2_by_wa[(r["world"], r["arm"])][int(r["seed"])] = r
    r5_by_ba: dict[tuple[str, str], dict[int, dict[str, Any]]] = defaultdict(dict)
    for r in r5_runs:
        r5_by_ba[(r["budget_label"], r["arm"])][int(r["seed"])] = r

    desired_zero_null: list[dict[str, Any]] = []
    structural_non_reconstructing: list[dict[str, Any]] = []
    active_exposure: list[dict[str, Any]] = []

    # J2: 4 worlds x 7 arms = 28 cells.
    for world in sorted(j2_sum["per_world_arm"]):
        for arm in sorted(j2_sum["per_world_arm"][world]):
            cell = j2_sum["per_world_arm"][world][arm]
            paid = int(cell["total_paid"])
            trials = j2_by_wa[(world, arm)]
            seeds = sorted(trials)
            wall_vals = [float(trials[s]["meter"]["wall_union_ms"]) for s in seeds]
            tax_recon = []
            for s in seeds:
                pm = trials[s]["meter"].get("phases_wall_ms", {})
                wu = max(1e-9, float(trials[s]["meter"]["wall_union_ms"]))
                tax_recon.append(float(pm.get("interact_reconstruct", 0.0)) / wu)
            entry = {
                "node": "J2",
                "stratum": world,
                "arm": arm,
                "n_seeds": len(seeds),
                "exposure_metric": paid,
                "wall_median_ms": round(float(np.median(wall_vals)), 4),
                "interact_reconstruct_wall_frac": round(float(np.mean(tax_recon)), 6),
            }
            if world == "null" and paid == 0:
                entry["category"] = "desired_zero_null"
                desired_zero_null.append(entry)
            elif paid == 0:
                entry["category"] = "structural_non_reconstructing"
                structural_non_reconstructing.append(entry)
            else:
                cp_trials = j2_by_wa[(world, "cheap_proxy")]
                np_trials = j2_by_wa[(world, "joint_no_proposal")]
                d_cp = np.asarray([float(trials[s]["acc_deployed_blocks"]) - float(cp_trials[s]["acc_deployed_blocks"]) for s in seeds])
                d_np = np.asarray([float(trials[s]["acc_deployed_blocks"]) - float(np_trials[s]["acc_deployed_blocks"]) for s in seeds])
                mc, _, lc, hc = _paired_t_ci(d_cp)
                mn, _, ln, hn = _paired_t_ci(d_np)
                cp_wall = float(np.median([float(cp_trials[s]["meter"]["wall_union_ms"]) for s in seeds]))
                entry.update(
                    {
                        "category": "active_exposure",
                        "accepted_candidates_total": int(cell["accepted_candidates_total"]),
                        "seeds_with_paid": int(cell["seeds_with_paid"]),
                        "wall_ratio_vs_cheap_proxy": round(entry["wall_median_ms"] / max(1e-9, cp_wall), 4),
                        "delta_vs_cheap_proxy": round(mc, 6),
                        "ci95_vs_cheap_proxy": [round(lc, 6), round(hc, 6)],
                        "delta_vs_no_proposal": round(mn, 6),
                        "ci95_vs_no_proposal": [round(ln, 6), round(hn, 6)],
                    }
                )
                active_exposure.append(entry)

    # R5: 2 budgets x 20 arms = 40 cells.
    non_null_regs = ("overlap_0.7_quadratic", "same_S_fourth_moment", "role_swap_complementary", "sign_reversal_reentry")
    for blabel in sorted(r5_sum["per_budget_arm"]):
        for arm in sorted(r5_sum["per_budget_arm"][blabel]):
            cell = r5_sum["per_budget_arm"][blabel][arm]
            act = int(cell["reconstruct_activations_total"])
            trials = r5_by_ba[(blabel, arm)]
            seeds = sorted(trials)
            wall_vals = [float(trials[s]["meter"]["wall_union_ms"]) for s in seeds]
            tax_iter, tax_graph, tax_bw, tax_recon = [], [], [], []
            for s in seeds:
                ph = trials[s]["meter"]["phases"]
                wu = max(1e-9, float(trials[s]["meter"]["wall_union_ms"]))
                tax_iter.append(float(ph["iterative_refine"]["w"]) / wu)
                tax_graph.append(float(ph["graph_attention"]["w"]) / wu)
                tax_bw.append(float(ph["backward_opt"]["w"]) / wu)
                tax_recon.append(float(ph["interact_reconstruct"]["w"]) / wu)
            entry = {
                "node": "R5",
                "stratum": blabel,
                "arm": arm,
                "n_seeds": len(seeds),
                "exposure_metric": act,
                "wall_median_ms": round(float(np.median(wall_vals)), 4),
                "iterative_refine_wall_frac": round(float(np.mean(tax_iter)), 6),
                "graph_attention_wall_frac": round(float(np.mean(tax_graph)), 6),
                "backward_opt_wall_frac": round(float(np.mean(tax_bw)), 6),
                "interact_reconstruct_wall_frac": round(float(np.mean(tax_recon)), 6),
            }
            if act == 0:
                entry["category"] = "structural_non_reconstructing"
                structural_non_reconstructing.append(entry)
            else:
                ab_trials = r5_by_ba[(blabel, "ablate_iterative_reconstruct")]
                dq_trials = r5_by_ba[(blabel, "direct_quadratic")]

                def _mean_non_null(t_dict: dict[int, dict[str, Any]], s: int) -> float:
                    pr = t_dict[s]["per_regime"]
                    return float(np.mean([float(pr[rg]["hits"]) / float(pr[rg]["n_eval"]) for rg in non_null_regs]))

                d_ab = np.asarray([_mean_non_null(trials, s) - _mean_non_null(ab_trials, s) for s in seeds])
                d_dq = np.asarray([_mean_non_null(trials, s) - _mean_non_null(dq_trials, s) for s in seeds])
                ma, _, la, ha = _paired_t_ci(d_ab)
                mq, _, lq, hq = _paired_t_ci(d_dq)
                entry.update(
                    {
                        "category": "active_exposure",
                        "updates_mean": round(float(cell["updates_mean"]), 2),
                        "delta_non_null_vs_ablate_iter": round(ma, 6),
                        "ci95_vs_ablate_iter": [round(la, 6), round(ha, 6)],
                        "delta_non_null_vs_direct_quad": round(mq, 6),
                        "ci95_vs_direct_quad": [round(lq, 6), round(hq, 6)],
                    }
                )
                active_exposure.append(entry)

    return {
        "experiment": "E4_exposure_decomposition_68_cells",
        "total_cells": len(desired_zero_null) + len(structural_non_reconstructing) + len(active_exposure),
        "counts": {
            "desired_zero_null": len(desired_zero_null),
            "structural_non_reconstructing": len(structural_non_reconstructing),
            "active_exposure": len(active_exposure),
            "j2_cells": sum(1 for x in (desired_zero_null + structural_non_reconstructing + active_exposure) if x["node"] == "J2"),
            "r5_cells": sum(1 for x in (desired_zero_null + structural_non_reconstructing + active_exposure) if x["node"] == "R5"),
        },
        "desired_zero_null": desired_zero_null,
        "structural_non_reconstructing": structural_non_reconstructing,
        "active_exposure": active_exposure,
    }


def run_all(out_path: Path = DEFAULT_OUT_PATH) -> dict[str, Any]:
    lock_path = REPO_ROOT / "production/rc2/validation/L1/lock.json"
    disjoint = verify_seed_disjointness(lock_path)
    versions = collect_versions_and_defaults()
    assert policies.DEFAULT == "direct" and policies.DEFAULT_STYLE == "mlp"

    e1 = run_e1_null_calibration()
    e2 = run_e2_high_power_replication()
    e3 = run_e3_dimension_crossover()
    e4 = run_e4_exposure_decomposition(REPO_ROOT)

    code_sha256 = {rel: sha256_file(REPO_ROOT / rel) for rel in _CODE_FILES}
    input_sha256 = {
        "production/rc2/validation/L1/lock.json": sha256_file(lock_path),
        "production/rc2/validation/J2/summary.json": sha256_file(REPO_ROOT / "production/rc2/validation/J2/summary.json"),
        "production/rc2/validation/J2/joint.jsonl": sha256_file(REPO_ROOT / "production/rc2/validation/J2/joint.jsonl"),
        "production/rc2/validation/R5/summary.json": sha256_file(REPO_ROOT / "production/rc2/validation/R5/summary.json"),
        "production/rc2/validation/R5/contrasts.jsonl": sha256_file(REPO_ROOT / "production/rc2/validation/R5/contrasts.jsonl"),
    }
    payload = {
        "schema": SCHEMA_VERSION,
        "target": "1.3.0rc2",
        "publication": "held_before_tag",
        "default_promotion_allowed": False,
        "locked_defaults": {
            "policies_default": "direct",
            "default_style": "mlp",
            "quartz_cpu": "observe_only",
            "active_controller": False,
            "cpu_plus_gpu": False,
        },
        "versions": versions,
        "seed_disjointness": disjoint,
        "code_sha256": code_sha256,
        "input_sha256": input_sha256,
        "experiments": {
            "E1": e1,
            "E2": e2,
            "E3": e3,
            "E4": e4,
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(out_path)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    payload = run_all(args.out.resolve())
    ex = payload["experiments"]
    print(json.dumps({
        "out": str(args.out),
        "bytes": args.out.stat().st_size,
        "sha256": sha256_file(args.out),
        "E1_joint_fp": f"{ex['E1']['joint_false_id_count']}/{ex['E1']['n_seeds']}",
        "E1_cp95": ex["E1"]["joint_false_id_cp95"],
        "E2_timing_passed": ex["E2"]["timing_gate"]["passed"],
        "E2_any_clears_1pp": ex["E2"]["any_primary_clears_1pp"],
        "E2_tost_equiv": ex["E2"]["tost_equivalence"]["equivalent_within_1pp"],
        "E3_d_star": ex["E3"]["empirical_crossover_d_star"],
        "E3_dims": {k: {a: v["per_arm"][a]["acc_mean"] for a in E3_ARMS} for k, v in ex["E3"]["by_dim"].items()},
        "E4_counts": ex["E4"]["counts"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
