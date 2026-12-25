"""Research-only J06 PyTorch pilot, power analysis, and locked J07 protocol.

Runs strictly on J06 pilot-only disjoint seeds (scope tag 1106) and reserves an
unopened J07 confirmation seed pool (scope tag 1107) without ever instantiating
or executing any J07 confirmation seed.

Key components:
  1. Disjoint 5-word SeedSequence registries for J06 pilot and unopened J07
     confirmation pools, audited against J01-J05 and v1.0.0 excluded ranges.
  2. Pilot tuning over sparse proposal cap (bundle_m), exploration propensity pi
     (retaining fixed pi=1/2 baseline plus sensitivity), feedback delay ticks,
     and net-gain cost parameters (r_bar, lam_tau, throughput lam_ms).
  3. J05 hardening: explicit outcome-blind equal-compute bisection calibration
     plus local integer polish for all 12 adjustable arms on J06 pilot seeds,
     honestly disclosing any non-matching arm as cost_curve_only.
  4. Paired seed-level variance across 12 balanced J06 pilot seeds x 15 arms,
     within-seed block ICC/DEFF and between-stratum ICC/DEFF cluster checks,
     exact noncentral-t Holm-adjusted power analysis anchored to J01 MEI, and
     honest underpowered exploratory flagging when n_confirm exceeds budget.
  5. Locked confirmation contract (lock.json) recording code/artifact SHA-256
     digests, canonical analyzer spec hash for studies/joint/confirm.py,
     calibrated configs, contrasts, delta_min, non-inferiority margin, Holm
     alpha, stopping/missing rules, and unopened J07 confirmation seed IDs.

Nothing in the default ``direct``/``mlp`` path imports or enables this module.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import stats as scipy_stats

from clipr_net import joint, policies, reentry
from clipr_net.decision import ARMS, BASE, BITS, N, action
from clipr_net.reuse import Bank, conditional
from clipr_net.world import T, X, block, world
from studies.joint import bench
from studies.joint import screen as jscreen

J06_PILOT_ROOTS: dict[str, int] = {
    "dev": 117430709,
    "theory": 117430723,
}
J07_CONFIRM_ROOTS: dict[str, int] = {
    "confirm": 117430811,
    "confirm_cuda": 117430829,
}
_J06_SCOPE_TAG = 1106
_J07_SCOPE_TAG = 1107
_SPLIT_CODES = {"dev": 1, "confirm": 2, "theory": 3, "confirm_cuda": 4}

J06_PILOT_MAIN_COUNT = 12
J06_TUNE_SUBSET = 6
J06_CALIB_SEEDS = 6
J07_CONFIRM_MAIN_COUNT = 128
J07_CONFIRM_CUDA_COUNT = 32
J07_MAIN_SEED_START = 11072001
J07_CUDA_SEED_START = 11072201

BLOCKS = bench.DEFAULT_BLOCKS
EVAL_READS = BLOCKS * T
DEFAULT_STEPS = bench.DEFAULT_STEPS
DEFAULT_PI = 0.5
DEFAULT_BUNDLE_G = 4
DEFAULT_BUNDLE_M = 2
DEFAULT_DELAY_TICKS = 8
DEFAULT_R_BAR = 0.5
DEFAULT_LAM_TAU = 0.0
DEFAULT_NI_MARGIN_PCT = 0.25
HOLM_ALPHA = 0.05
SAFETY_ALPHA = 0.05
TARGET_POWER = 0.80
MAX_POWER_N = 100000
MAX_SUPPORT_CONTEXT_FRACTION = 0.125  # 1/8 active contexts for stream-wide J01 MEI mapping

J05_UNMATCHED_ARMS: tuple[str, ...] = (
    "direct_mlp",
    "direct_reinvest_earlystop",
    "random_same_unique_keys",
    "always_reconstruct",
    "reuse",
    "cross_fitted_predictor",
)

PRIMARY_CONTRASTS: tuple[dict[str, Any], ...] = (
    {
        "name": "joint_reentry_vs_best_unary",
        "family": "primary",
        "arm_a": "joint_discovery_reentry",
        "arm_b": "best_unary",
        "direction": "greater",
        "strata": ["mixed", "mux", "reverse"],
        "metric": "net_gain_pct",
        "rationale": "Joint discovery + reentry vs best unary Walsh plug-in (equal-compute).",
    },
    {
        "name": "joint_reentry_vs_direct_reinvest",
        "family": "primary",
        "arm_a": "joint_discovery_reentry",
        "arm_b": "direct_reinvest_steps",
        "direction": "greater",
        "strata": ["mixed", "mux", "reverse"],
        "metric": "net_gain_pct",
        "rationale": "Joint discovery + reentry vs strongest equal-compute direct MLP.",
    },
    {
        "name": "joint_reentry_vs_cheap_proxy",
        "family": "primary",
        "arm_a": "joint_discovery_reentry",
        "arm_b": "cheap_proxy",
        "direction": "greater",
        "strata": ["mixed", "mux", "reverse"],
        "metric": "net_gain_pct",
        "rationale": "Joint discovery + reentry vs low-cost proxy baseline (equal-compute).",
    },
)

SAFETY_CONTRASTS: tuple[dict[str, Any], ...] = (
    {
        "name": "joint_reentry_vs_direct_mlp_safety",
        "family": "safety_non_inferiority",
        "arm_a": "joint_discovery_reentry",
        "arm_b": "direct_mlp",
        "direction": "non_inferior",
        "margin_pct": DEFAULT_NI_MARGIN_PCT,
        "strata": ["mux"],
        "metric": "net_gain_pct",
        "rationale": "Co-primary safety non-inferiority on mux vs unadjusted direct/mlp.",
    },
)

SECONDARY_CONTRASTS: tuple[dict[str, Any], ...] = (
    {
        "name": "joint_reentry_vs_direct_mlp",
        "family": "secondary",
        "arm_a": "joint_discovery_reentry",
        "arm_b": "direct_mlp",
        "direction": "two_sided",
        "strata": ["mixed", "mux", "reverse"],
        "metric": "net_gain_pct",
    },
    {
        "name": "joint_reentry_vs_joint_no_reentry",
        "family": "secondary",
        "arm_a": "joint_discovery_reentry",
        "arm_b": "joint_discovery",
        "direction": "two_sided",
        "strata": ["mixed", "mux", "reverse"],
        "metric": "net_gain_pct",
    },
    {
        "name": "joint_reentry_vs_random_same_contexts",
        "family": "secondary",
        "arm_a": "joint_discovery_reentry",
        "arm_b": "random_same_contexts",
        "direction": "two_sided",
        "strata": ["mixed", "mux", "reverse"],
        "metric": "net_gain_pct",
    },
    {
        "name": "joint_reentry_vs_random_same_unique_keys",
        "family": "secondary",
        "arm_a": "joint_discovery_reentry",
        "arm_b": "random_same_unique_keys",
        "direction": "two_sided",
        "strata": ["mixed", "mux", "reverse"],
        "metric": "net_gain_pct",
    },
    {
        "name": "joint_reentry_vs_fixed_threshold",
        "family": "secondary",
        "arm_a": "joint_discovery_reentry",
        "arm_b": "fixed_threshold",
        "direction": "two_sided",
        "strata": ["mixed", "mux", "reverse"],
        "metric": "net_gain_pct",
    },
    {
        "name": "joint_reentry_vs_always_reconstruct",
        "family": "secondary",
        "arm_a": "joint_discovery_reentry",
        "arm_b": "always_reconstruct",
        "direction": "two_sided",
        "strata": ["mixed", "mux", "reverse"],
        "metric": "net_gain_pct",
    },
    {
        "name": "joint_reentry_vs_reuse",
        "family": "secondary",
        "arm_a": "joint_discovery_reentry",
        "arm_b": "reuse",
        "direction": "two_sided",
        "strata": ["mixed", "mux", "reverse"],
        "metric": "net_gain_pct",
    },
    {
        "name": "joint_reentry_vs_cross_fitted_predictor",
        "family": "secondary",
        "arm_a": "joint_discovery_reentry",
        "arm_b": "cross_fitted_predictor",
        "direction": "two_sided",
        "strata": ["mixed", "mux", "reverse"],
        "metric": "net_gain_pct",
    },
    {
        "name": "joint_reentry_vs_guard",
        "family": "secondary",
        "arm_a": "joint_discovery_reentry",
        "arm_b": "guard",
        "direction": "two_sided",
        "strata": ["mixed", "mux", "reverse"],
        "metric": "net_gain_pct",
    },
)

LOCKED_CODE_PATHS: tuple[str, ...] = (
    "src/clipr_net/joint.py",
    "src/clipr_net/reentry.py",
    "src/clipr_net/policies.py",
    "src/clipr_net/model.py",
    "src/clipr_net/world.py",
    "studies/joint/generators.py",
    "studies/joint/screen.py",
    "studies/joint/identifiability.py",
    "studies/joint/lease.py",
    "studies/joint/bench.py",
    "studies/joint/pilot.py",
    "production/evidence/J01/protocol.json",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _stream_kind_for_idx(idx: int) -> str:
    return ("mixed", "mux", "reverse")[idx % 3]


def _make_entry(
    eid: str,
    roots: dict[str, int],
    scope_tag: int,
    split: str,
    idx: int,
    stream_seed: int,
    consumer: str,
    consumer_sha: str,
    *,
    kind: str | None = None,
    status: str = "pilot_runnable",
    opened_in_j06: bool = True,
) -> dict[str, Any]:
    entropy = [roots[split], scope_tag, idx, _SPLIT_CODES[split], 1]
    row: dict[str, Any] = {
        "id": eid,
        "split": split,
        "scope_tag": scope_tag,
        "entropy": entropy,
        "stream_seed": int(stream_seed),
        "derivation": "np.random.default_rng(np.random.SeedSequence(entropy))",
        "consumer": consumer,
        "consumer_sha256": consumer_sha,
        "status": status,
        "opened_in_j06": bool(opened_in_j06),
    }
    if kind is not None:
        row["kind"] = kind
    return row


def build_j06_pilot_registry(consumer_sha: str | None = None) -> dict[str, Any]:
    """Build J06 pilot-only disjoint 5-word SeedSequence registry (scope 1106)."""
    sha = _sha256_file(Path(__file__).resolve()) if consumer_sha is None else consumer_sha
    entries = []
    for idx in range(1, J06_PILOT_MAIN_COUNT + 1):
        entries.append(
            _make_entry(
                f"J06-dev-pilot-{idx:02d}",
                J06_PILOT_ROOTS,
                _J06_SCOPE_TAG,
                "dev",
                idx,
                11061000 + idx,
                "studies/joint/pilot.py",
                sha,
                kind=_stream_kind_for_idx(idx - 1),
                status="pilot_executed",
                opened_in_j06=True,
            )
        )
    entries.append(
        _make_entry(
            "J06-theory-power-01",
            J06_PILOT_ROOTS,
            _J06_SCOPE_TAG,
            "theory",
            1,
            11063001,
            "studies/joint/pilot.py",
            sha,
            status="analytic_check",
            opened_in_j06=True,
        )
    )
    return {
        "format": "clipr-seed-registration/1",
        "numpy_version": np.__version__,
        "bit_generator": "PCG64",
        "root_seeds": dict(J06_PILOT_ROOTS),
        "scope_tag": _J06_SCOPE_TAG,
        "derivation_rule": "explicit_5word_entropy_[root,1106,idx,split_code,1]",
        "entries": entries,
    }


def build_j07_unopened_confirm_pool(confirm_spec_sha: str | None = None) -> dict[str, Any]:
    """Reserve unopened J07 confirmation seed pool metadata (NEVER opened in J06)."""
    sha = "" if confirm_spec_sha is None else confirm_spec_sha
    entries = []
    for idx in range(1, J07_CONFIRM_MAIN_COUNT + 1):
        entries.append(
            _make_entry(
                f"J07-confirm-main-{idx:03d}",
                J07_CONFIRM_ROOTS,
                _J07_SCOPE_TAG,
                "confirm",
                idx,
                J07_MAIN_SEED_START + idx - 1,
                "studies/joint/confirm.py",
                sha,
                kind=_stream_kind_for_idx(idx - 1),
                status="unopened",
                opened_in_j06=False,
            )
        )
    for idx in range(1, J07_CONFIRM_CUDA_COUNT + 1):
        entries.append(
            _make_entry(
                f"J07-confirm-cuda-{idx:03d}",
                J07_CONFIRM_ROOTS,
                _J07_SCOPE_TAG,
                "confirm_cuda",
                idx,
                J07_CUDA_SEED_START + idx - 1,
                "studies/joint/confirm.py",
                sha,
                kind=_stream_kind_for_idx(idx - 1),
                status="unopened",
                opened_in_j06=False,
            )
        )
    return {
        "format": "clipr-seed-registration/1",
        "numpy_version": np.__version__,
        "bit_generator": "PCG64",
        "root_seeds": dict(J07_CONFIRM_ROOTS),
        "scope_tag": _J07_SCOPE_TAG,
        "derivation_rule": "explicit_5word_entropy_[root,1107,idx,split_code,1]",
        "status": "unopened",
        "opened_in_j06": False,
        "executed_in_j06": 0,
        "n_main_slots": J07_CONFIRM_MAIN_COUNT,
        "n_cuda_slots": J07_CONFIRM_CUDA_COUNT,
        "entries": entries,
    }


def _j07_reserved_seed_set() -> set[int]:
    main_seeds = set(range(J07_MAIN_SEED_START, J07_MAIN_SEED_START + J07_CONFIRM_MAIN_COUNT))
    cuda_seeds = set(range(J07_CUDA_SEED_START, J07_CUDA_SEED_START + J07_CONFIRM_CUDA_COUNT))
    return main_seeds | cuda_seeds


def assert_not_j07_seed(seed: int) -> None:
    """Hard runtime guard refusing any reserved J07 confirmation seed in J06."""
    s = int(seed)
    if s in _j07_reserved_seed_set() or s in J07_CONFIRM_ROOTS.values():
        raise ValueError(f"forbidden J07 confirmation seed {s} accessed during J06 pilot")


def verify_j06_j07_disjoint(
    pilot_registry: dict[str, Any],
    j07_pool: dict[str, Any],
    *,
    prior_json_paths: tuple[Path, ...] = (),
) -> dict[str, Any]:
    """Audit uniqueness and strict disjointness across J06, J07, J01-J05, and v1.0.0."""
    p_entries = pilot_registry["entries"]
    c_entries = j07_pool["entries"]

    p_ent = [tuple(int(v) for v in e["entropy"]) for e in p_entries]
    c_ent = [tuple(int(v) for v in e["entropy"]) for e in c_entries]
    p_seeds = [int(e["stream_seed"]) for e in p_entries]
    c_seeds = [int(e["stream_seed"]) for e in c_entries]

    if len(set(p_ent)) != len(p_ent) or len(set(p_seeds)) != len(p_seeds):
        raise ValueError("duplicate entropy or stream seed inside J06 pilot registry")
    if len(set(c_ent)) != len(c_ent) or len(set(c_seeds)) != len(c_seeds):
        raise ValueError("duplicate entropy or stream seed inside J07 confirm pool")
    if any(e.get("opened_in_j06") or e.get("status") != "unopened" for e in c_entries):
        raise ValueError("J07 confirmation pool contains opened entry in J06")

    p_roots = {e[0] for e in p_ent}
    c_roots = {e[0] for e in c_ent}
    if (p_roots & c_roots) or (set(p_ent) & set(c_ent)) or (set(p_seeds) & set(c_seeds)):
        raise ValueError("collision between J06 pilot registry and J07 confirm pool")

    prior_ent: set[tuple[int, ...]] = set()
    prior_roots: set[int] = set()
    prior_seeds: set[int] = set()
    excl_values: set[int] = set()
    excl_ranges: list[tuple[int, int]] = []
    checked = 0
    for path in prior_json_paths:
        if not path.is_file():
            continue
        checked += 1
        data = json.loads(path.read_text(encoding="utf-8"))
        sr = data.get("seed_registry", {})
        for e in sr.get("entries", []):
            ent = tuple(int(v) for v in e["entropy"])
            prior_ent.add(ent)
            prior_roots.add(ent[0])
            if "stream_seed" in e:
                prior_seeds.add(int(e["stream_seed"]))
        for item in sr.get("excluded_ranges", []):
            if "values" in item:
                excl_values.update(int(v) for v in item["values"])
            elif "start" in item and "end" in item:
                excl_ranges.append((int(item["start"]), int(item["end"])))

    def _check_excl(seeds: list[int]) -> list[int]:
        bad = []
        for s in seeds:
            if s in excl_values or s in prior_seeds or any(lo <= s <= hi for lo, hi in excl_ranges):
                bad.append(s)
        return bad

    overlap_roots = (p_roots | c_roots) & prior_roots
    overlap_ent = (set(p_ent) | set(c_ent)) & prior_ent
    excl_hits = _check_excl(p_seeds + c_seeds)
    if overlap_roots or overlap_ent or excl_hits:
        raise ValueError(
            f"prior seed collision: roots={overlap_roots}, ent={len(overlap_ent)}, seeds={excl_hits}"
        )

    return {
        "ok": True,
        "j06_pilot_entries": len(p_entries),
        "j07_unopened_entries": len(c_entries),
        "checked_prior_files": checked,
        "pilot_vs_confirm_root_overlap": 0,
        "pilot_vs_confirm_entropy_overlap": 0,
        "pilot_vs_confirm_seed_overlap": 0,
        "prior_root_overlap": 0,
        "prior_entropy_overlap": 0,
        "excluded_seed_collision": 0,
        "all_j07_unopened": True,
    }


def net_gain_pct(
    hits: int,
    reads: int,
    paid_calls: int,
    *,
    r_bar: float = DEFAULT_R_BAR,
    lam_tau: float = DEFAULT_LAM_TAU,
) -> float:
    """Cost-charged accuracy in percentage points: 100 * (hits - (r_bar + lam_tau) * paid) / reads."""
    return 100.0 * (float(hits) - (float(r_bar) + float(lam_tau)) * float(paid_calls)) / float(reads)


def _run_tuned_joint_pilot_stream(
    seed: int,
    kind: str,
    *,
    bundle_m: int = DEFAULT_BUNDLE_M,
    pi: float = DEFAULT_PI,
    delay_ticks: int = DEFAULT_DELAY_TICKS,
    blocks: int = BLOCKS,
    steps: int = DEFAULT_STEPS,
) -> dict[str, Any]:
    """Run one pilot-only joint_discovery_reentry stream with tunable J06 knobs."""
    assert_not_j07_seed(seed)
    dev = torch.device("cpu")
    p_true, cuts = world(seed, kind)
    grid_dev = torch.from_numpy(X.reshape(N, 1, 2, 3)).to(dev)
    table = np.zeros(N, dtype=np.int64)
    bank = Bank()
    lease_sm = reentry.LeaseStateMachine(
        tolerance=0.10, lam=0.4, window=32, alarm=7, initial_n_star=150, initial_alpha=0.05
    )
    audit_rng = np.random.default_rng([seed, 919])
    probe_rng = np.random.default_rng([seed, 1106, int(round(pi * 1000))])

    prev_direct: np.ndarray | None = None
    prev_deployed: np.ndarray | None = None
    prev_x: np.ndarray | None = None
    prev_y: np.ndarray | None = None
    total_hits = 0
    total_paid = 0
    total_proposed = 0
    total_censored = 0
    total_matured = 0
    total_screen_ms = 0.0
    ht_pseudo_sq: list[float] = []

    for b in range(blocks):
        x, y, hits = block(seed, b, table, p_true, cuts)
        total_hits += int(hits)
        if b == blocks - 1:
            break

        # Delay maturation filter: mimic tail censoring when feedback delay > world D.
        n_arm_probes = x.shape[1]
        if delay_ticks <= 0:
            matured_len = n_arm_probes
        else:
            frac = max(0.25, float(T - delay_ticks) / float(T))
            matured_len = max(16, int(round(n_arm_probes * frac)))
        total_matured += matured_len * ARMS
        total_censored += (n_arm_probes - matured_len) * ARMS
        xm = x[:, :matured_len]
        ym = y[:, :matured_len]

        # Exploration propensity sensitivity on centered two-arm IPW pseudo-outcomes.
        # Keep learner path strictly seeded and free of any J07 data.
        coin_a = (probe_rng.random(matured_len) < pi).astype(np.int64)
        obs_y = np.where(coin_a == 1, ym[1], ym[0]).astype(np.float64)
        prop_used = np.where(coin_a == 1, pi, 1.0 - pi)
        # Centered HT pseudo-outcome with fixed target mean 0.5 per arm.
        ht_val = ((coin_a == 1).astype(np.float64) / prop_used) * (obs_y - 0.5) - (
            (coin_a == 0).astype(np.float64) / prop_used
        ) * (obs_y - 0.5)
        ht_pseudo_sq.append(float(np.var(ht_val, ddof=1)))

        fit_key = seed * 1000 + 10 * b + 2
        scores, _, _ = bench._fit_mlp(xm, ym, grid_dev, dev, fit_key, steps, None)
        d_tbl = action(scores)
        chosen = d_tbl.copy()

        t_scr0 = time.perf_counter_ns()
        cand_raw, ask_raw, now_raw, horizon, _ = bank.screen(xm, ym, d_tbl)
        reqs = list(bench.requests(cand_raw, ask_raw, now_raw))
        bits_a0 = BITS[xm[0]]
        w_a0 = np.where(ym[0] == 1, 1, -1).astype(np.int64)
        bundle_res = jscreen.random_bundle_propose(
            bits_a0, w_a0, g=DEFAULT_BUNDLE_G, m=int(bundle_m), order=2, seed=seed * 100 + b + 1
        )
        n_prop = len(bundle_res.get("proposed_masks", []))
        total_proposed += n_prop
        total_screen_ms += (time.perf_counter_ns() - t_scr0) / 1e6

        m_hyp = max(1, len(reqs) + n_prop)
        _, fold_b = joint.chronological_two_fold_split(xm.shape[1], mode="prefix_only")
        approved = []
        for arm, signed, value, rows in reqs:
            mask = abs(signed)
            sel = (xm[arm, fold_b] & mask) == value
            nb = int(sel.sum())
            if nb == 0:
                continue
            sb = abs(int(np.where(ym[arm, fold_b][sel] == 1, 1, -1).sum()))
            if joint.exact_binomial_bonferroni_p(sb, nb, m_hyp) <= 0.15:
                approved.append((arm, signed, value, rows))

        tick_base = b * T
        if lease_sm.state == "withdrawn":
            idx_ep = lease_sm.epoch + 1
            alpha_e = reentry.global_index_alpha(0.05, idx_ep)
            lease_sm.begin_epoch(
                tick=tick_base,
                n_star_e=reentry.n_star_for_alpha(alpha_e),
                alpha_e=alpha_e,
                pilot_p0=0.005,
                is_reactivation=(lease_sm.epoch > 0),
            )
        if prev_direct is not None and prev_deployed is not None and prev_x is not None and prev_y is not None:
            for a in range(ARMS):
                mask_audit = audit_rng.random(prev_x.shape[1]) < 0.25
                for pos in np.flatnonzero(mask_audit):
                    if lease_sm.state == "withdrawn":
                        break
                    ctx = int(prev_x[a, pos])
                    rew = int(prev_y[a, pos])
                    lease_sm.observe_audit(bool(prev_deployed[ctx] != prev_direct[ctx] and rew == 0), tick=tick_base + int(pos))

        if lease_sm.ordinary_paid_allowed:
            for arm, signed, value, rows in approved:
                mask = abs(signed)
                key = (arm, signed, value)
                entry = bank.memory.get(key)
                if entry is not None and entry[0] <= (b + 1) <= entry[1]:
                    accept = entry[2]
                else:
                    accept = conditional(scores[arm], mask, value) > BASE
                    total_paid += 1
                    if int(horizon[arm]) > 0:
                        bank.memory[key] = (b + 1, b + 1 + int(horizon[arm]), accept)
                lease_sm.ordinary_decision(tick=tick_base + b + 1, paid=True, stale_harm=0.0)
                if accept:
                    chosen[rows] = arm + 1

        bank.memory = {k: v for k, v in bank.memory.items() if v[1] > (b + 1)}
        prev_direct = d_tbl
        prev_deployed = chosen.copy()
        prev_x, prev_y = xm, ym
        table = chosen

    reads = blocks * T
    return {
        "seed": int(seed),
        "kind": kind,
        "hits": int(total_hits),
        "reads": int(reads),
        "paid_calls": int(total_paid),
        "hit_rate_pct": round(100.0 * total_hits / reads, 6),
        "net_gain_pct": round(net_gain_pct(total_hits, reads, total_paid), 6),
        "proposed_bundles": int(total_proposed),
        "screen_ms": round(total_screen_ms, 4),
        "matured_probes": int(total_matured),
        "censored_probes": int(total_censored),
        "matured_fraction": round(total_matured / max(1, total_matured + total_censored), 6),
        "empirical_ht_var": round(float(np.mean(ht_pseudo_sq)), 6),
        "theoretical_pi_var_factor": round(1.0 / (pi * (1.0 - pi)), 6),
    }


def _run_tuning_sweeps(tune_entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Tune sparse proposal cap, exploration pi, delay, and net-gain cost params on pilot only."""
    bundle_rows = []
    for bm in (1, 2, 4, 8):
        runs = [
            _run_tuned_joint_pilot_stream(int(e["stream_seed"]), e["kind"], bundle_m=bm, pi=DEFAULT_PI, delay_ticks=DEFAULT_DELAY_TICKS)
            for e in tune_entries
        ]
        bundle_rows.append({
            "bundle_g": DEFAULT_BUNDLE_G,
            "bundle_m": int(bm),
            "mean_proposed_bundles": round(float(np.mean([r["proposed_bundles"] for r in runs])), 3),
            "mean_screen_ms": round(float(np.mean([r["screen_ms"] for r in runs])), 4),
            "mean_paid_calls": round(float(np.mean([r["paid_calls"] for r in runs])), 3),
            "mean_net_gain_pct": round(float(np.mean([r["net_gain_pct"] for r in runs])), 6),
            "sd_net_gain_pct": round(float(np.std([r["net_gain_pct"] for r in runs], ddof=1)), 6),
        })
    selected_bm = max(bundle_rows, key=lambda r: (r["mean_net_gain_pct"], -r["mean_screen_ms"]))["bundle_m"]

    pi_rows = []
    for pi in (0.25, 0.50, 0.75):
        runs = [
            _run_tuned_joint_pilot_stream(int(e["stream_seed"]), e["kind"], bundle_m=selected_bm, pi=pi, delay_ticks=DEFAULT_DELAY_TICKS)
            for e in tune_entries
        ]
        v_fac = 1.0 / (pi * (1.0 - pi))
        pi_rows.append({
            "pi": float(pi),
            "is_baseline_locked": bool(abs(pi - DEFAULT_PI) < 1e-12),
            "theoretical_var_factor": round(v_fac, 6),
            "sample_size_inflation_vs_half": round(v_fac / 4.0, 6),
            "ess_fraction_vs_half": round(4.0 * pi * (1.0 - pi), 6),
            "empirical_ht_var": round(float(np.mean([r["empirical_ht_var"] for r in runs])), 6),
            "mean_net_gain_pct": round(float(np.mean([r["net_gain_pct"] for r in runs])), 6),
            "sd_net_gain_pct": round(float(np.std([r["net_gain_pct"] for r in runs], ddof=1)), 6),
        })

    delay_rows = []
    for delay in (0, 8, 24, 64):
        runs = [
            _run_tuned_joint_pilot_stream(int(e["stream_seed"]), e["kind"], bundle_m=selected_bm, pi=DEFAULT_PI, delay_ticks=delay)
            for e in tune_entries
        ]
        delay_rows.append({
            "delay_ticks": int(delay),
            "is_world_default": bool(delay == DEFAULT_DELAY_TICKS),
            "mean_matured_fraction": round(float(np.mean([r["matured_fraction"] for r in runs])), 6),
            "total_censored_probes": int(sum(r["censored_probes"] for r in runs)),
            "mean_paid_calls": round(float(np.mean([r["paid_calls"] for r in runs])), 3),
            "mean_net_gain_pct": round(float(np.mean([r["net_gain_pct"] for r in runs])), 6),
            "sd_net_gain_pct": round(float(np.std([r["net_gain_pct"] for r in runs], ddof=1)), 6),
        })

    base_delay_runs = [
        _run_tuned_joint_pilot_stream(int(e["stream_seed"]), e["kind"], bundle_m=selected_bm, pi=DEFAULT_PI, delay_ticks=DEFAULT_DELAY_TICKS)
        for e in tune_entries
    ]
    net_gain_rows = []
    for r_bar in (0.25, 0.50, 1.00):
        for lam_tau in (0.0, 0.10):
            vals = [net_gain_pct(r["hits"], r["reads"], r["paid_calls"], r_bar=r_bar, lam_tau=lam_tau) for r in base_delay_runs]
            net_gain_rows.append({
                "r_bar": float(r_bar),
                "lam_tau": float(lam_tau),
                "is_j01_default": bool(r_bar == DEFAULT_R_BAR and lam_tau == DEFAULT_LAM_TAU),
                "mean_net_gain_pct": round(float(np.mean(vals)), 6),
                "sd_net_gain_pct": round(float(np.std(vals, ddof=1)), 6),
            })

    return {
        "n_tune_seeds": len(tune_entries),
        "sparse_proposal_cap_sweep": bundle_rows,
        "selected_bundle_m": int(selected_bm),
        "exploration_pi_sensitivity": pi_rows,
        "locked_pi": DEFAULT_PI,
        "delay_sensitivity": delay_rows,
        "locked_delay_ticks": DEFAULT_DELAY_TICKS,
        "net_gain_cost_grid": net_gain_rows,
        "locked_r_bar": DEFAULT_R_BAR,
        "locked_lam_tau": DEFAULT_LAM_TAU,
        "throughput_lambda_ref_per_ms": 0.008272,
    }


def _polish_knob_cpu(
    arm: str,
    calib_entries: list[dict[str, Any]],
    target_cpu_ms: float,
    *,
    lo: int = 1,
    hi: int = 96,
    iters: int = 7,
) -> dict[str, Any]:
    """Outcome-blind bisection + local integer polish on J06 pilot seeds (J05 hardening)."""
    for e in calib_entries:
        assert_not_j07_seed(int(e["stream_seed"]))

    def _eval(theta: int) -> tuple[float, float]:
        vals = [
            bench.run_arm_stream(
                arm, int(e["stream_seed"]), e["kind"],
                knob=int(theta), blocks=BLOCKS, device="cpu", instrumented=True,
            )["timing"]["outer_cpu_ms"]
            for e in calib_entries
        ]
        return bench._median(vals), bench._q90(vals)

    theta_bi, _, curve = bench._bisect_knob_cpu(
        arm, calib_entries, target_cpu_ms, blocks=BLOCKS, lo=lo, hi=hi, iters=iters
    )
    candidates = sorted({max(lo, min(hi, theta_bi + d)) for d in (-2, -1, 0, 1, 2)})
    best_row = None
    best_score = float("inf")
    for th in candidates:
        med, q90 = _eval(th)
        err_med = bench._rel_err(med, target_cpu_ms)
        err_q90 = bench._rel_err(q90, target_cpu_ms)
        score = err_med + 0.5 * err_q90
        if score < best_score:
            best_score = score
            best_row = (th, med, q90, err_med, err_q90)
    assert best_row is not None
    th, med, q90, err_med, err_q90 = best_row
    ok_med = err_med <= bench.TOL_MED
    ok_q90 = err_q90 <= bench.TOL_Q90
    matched = bool(ok_med and ok_q90)
    return {
        "arm": arm,
        "knob_name": bench.ARM_BY_NAME[arm]["knob"],
        "adjustable": True,
        "calibrated_knob": int(th),
        "pilot_median_cpu_ms": round(med, 4),
        "pilot_q90_cpu_ms": round(q90, 4),
        "rel_med_err_cpu": round(err_med, 4),
        "rel_q90_err_cpu": round(err_q90, 4),
        "within_5pct_med": bool(ok_med),
        "within_10pct_q90": bool(ok_q90),
        "matched_cpu": matched,
        "reporting_mode": "matched" if matched else "cost_curve_only",
        "j05_was_unmatched": arm in J05_UNMATCHED_ARMS,
        "bisection_evals": len(curve),
    }


def _calibrate_equal_compute_knobs(calib_entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Explicit J05-hardening calibration of equal-compute knobs on J06 pilot seeds."""
    for e in calib_entries:
        assert_not_j07_seed(int(e["stream_seed"]))

    ref_vals = [
        bench.run_arm_stream(
            "joint_discovery_reentry", int(e["stream_seed"]), e["kind"],
            knob=DEFAULT_STEPS, blocks=BLOCKS, device="cpu", instrumented=True,
        )["timing"]["outer_cpu_ms"]
        for e in calib_entries
    ]
    target_cpu = bench._median(ref_vals)
    target_q90 = bench._q90(ref_vals)

    rows: dict[str, Any] = {}
    for spec in bench.ARMS_SPEC:
        arm = spec["arm"]
        if not spec["adjustable"]:
            vals = [
                bench.run_arm_stream(
                    arm, int(e["stream_seed"]), e["kind"],
                    knob=DEFAULT_STEPS, blocks=BLOCKS, device="cpu", instrumented=True,
                )["timing"]["outer_cpu_ms"]
                for e in calib_entries
            ]
            med, q90 = bench._median(vals), bench._q90(vals)
            err_med = bench._rel_err(med, target_cpu)
            err_q90 = bench._rel_err(q90, target_cpu)
            ok = bool(err_med <= bench.TOL_MED and err_q90 <= bench.TOL_Q90)
            rows[arm] = {
                "arm": arm,
                "knob_name": spec["knob"],
                "adjustable": False,
                "calibrated_knob": int(DEFAULT_STEPS),
                "pilot_median_cpu_ms": round(med, 4),
                "pilot_q90_cpu_ms": round(q90, 4),
                "rel_med_err_cpu": round(err_med, 4),
                "rel_q90_err_cpu": round(err_q90, 4),
                "within_5pct_med": bool(err_med <= bench.TOL_MED),
                "within_10pct_q90": bool(err_q90 <= bench.TOL_Q90),
                "matched_cpu": ok,
                "reporting_mode": "matched" if ok else "cost_curve_only",
                "j05_was_unmatched": arm in J05_UNMATCHED_ARMS,
                "bisection_evals": 0,
            }
        else:
            hi = 192 if arm in ("direct_reinvest_earlystop", "best_unary") else 64
            rows[arm] = _polish_knob_cpu(arm, calib_entries, target_cpu, lo=1, hi=hi, iters=7)

    unmatched = [a for a, r in rows.items() if not r["matched_cpu"]]
    return {
        "n_calib_seeds": len(calib_entries),
        "reference_arm": "joint_discovery_reentry",
        "pilot_b_cpu_median_ms": round(target_cpu, 4),
        "pilot_b_cpu_q90_ms": round(target_q90, 4),
        "tolerance_median": bench.TOL_MED,
        "tolerance_q90": bench.TOL_Q90,
        "arms": rows,
        "matched_count": len(rows) - len(unmatched),
        "unmatched_arms": unmatched,
        "all_adjustable_matched": all(r["matched_cpu"] for r in rows.values() if r["adjustable"]),
    }


def paired_nct_power(n: int, delta: float, sd_diff: float, alpha: float) -> float:
    """Exact one-sided upper paired Student-t power via noncentral t CDF."""
    if n < 2:
        return 0.0
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    if sd_diff <= 0.0:
        return 1.0 if delta > 0.0 else 0.0
    if delta <= 0.0:
        return float(alpha) if delta == 0.0 else 0.0
    df = n - 1
    t_crit = float(scipy_stats.t.ppf(1.0 - alpha, df=df))
    ncp = float(delta) * math.sqrt(float(n)) / float(sd_diff)
    return float(1.0 - scipy_stats.nct.cdf(t_crit, df=df, nc=ncp))


def required_n_paired(
    delta: float,
    sd_diff: float,
    alpha: float,
    *,
    target_power: float = TARGET_POWER,
    max_n: int = MAX_POWER_N,
) -> tuple[int | None, float]:
    """Smallest integer sample size n >= 2 achieving >= target_power (one-sided paired t)."""
    if delta <= 0.0:
        return None, 0.0
    if sd_diff <= 0.0:
        return 2, 1.0
    # Fast exponential bracket then binary search (power is strictly increasing in n for delta > 0).
    if paired_nct_power(2, delta, sd_diff, alpha) >= target_power:
        return 2, paired_nct_power(2, delta, sd_diff, alpha)
    hi = 4
    while hi < max_n and paired_nct_power(hi, delta, sd_diff, alpha) < target_power:
        hi *= 2
    if hi >= max_n:
        pw_cap = paired_nct_power(max_n, delta, sd_diff, alpha)
        if pw_cap < target_power:
            return None, pw_cap
        hi = max_n
    lo = max(2, hi // 2)
    while lo < hi:
        mid = (lo + hi) // 2
        if paired_nct_power(mid, delta, sd_diff, alpha) >= target_power:
            hi = mid
        else:
            lo = mid + 1
    return int(lo), paired_nct_power(lo, delta, sd_diff, alpha)


def one_way_icc1(groups: list[list[float]]) -> dict[str, Any]:
    """Compute balanced/unbalanced one-way random-effects ICC(1) and Kish/ANOVA DEFF."""
    clean = [np.asarray(g, dtype=np.float64) for g in groups if len(g) >= 2]
    k = len(clean)
    if k < 2:
        return {"k_clusters": k, "mean_cluster_size": 0.0, "icc_raw": 0.0, "icc_clamped": 0.0, "deff": 1.0}
    ns = np.array([len(g) for g in clean], dtype=np.float64)
    n_tot = float(ns.sum())
    grand_mean = float(np.concatenate(clean).mean())
    ss_between = float(sum(len(g) * (float(g.mean()) - grand_mean) ** 2 for g in clean))
    ss_within = float(sum(((g - float(g.mean())) ** 2).sum() for g in clean))
    ms_between = ss_between / max(1, k - 1)
    ms_within = ss_within / max(1.0, n_tot - k)
    n0 = (n_tot - float((ns ** 2).sum()) / n_tot) / (k - 1)
    denom = ms_between + (n0 - 1.0) * ms_within
    if ms_within == 0.0 and ms_between == 0.0:
        icc_raw = 0.0
    elif denom <= 0.0:
        icc_raw = 0.0
    else:
        icc_raw = (ms_between - ms_within) / denom
    icc_clamped = max(0.0, min(1.0, icc_raw))
    deff = 1.0 + max(0.0, n0 - 1.0) * icc_clamped
    return {
        "k_clusters": int(k),
        "total_obs": int(n_tot),
        "mean_cluster_size": round(float(n0), 4),
        "ms_between": round(float(ms_between), 6),
        "ms_within": round(float(ms_within), 6),
        "icc_raw": round(float(icc_raw), 6),
        "icc_clamped": round(float(icc_clamped), 6),
        "deff": round(float(deff), 6),
        "n_eff": round(float(n_tot / deff), 4),
    }


def _summarize_contrast(
    spec: dict[str, Any],
    by_seed_arm: dict[tuple[int, str], dict[str, Any]],
    pilot_entries: list[dict[str, Any]],
) -> dict[str, Any]:
    strata = set(spec["strata"])
    selected = [e for e in pilot_entries if e["kind"] in strata]
    diffs_net = []
    diffs_hit = []
    blk_groups: list[list[float]] = []
    stratum_groups: dict[str, list[float]] = {}
    for e in selected:
        s = int(e["stream_seed"])
        ra = by_seed_arm[(s, spec["arm_a"])]
        rb = by_seed_arm[(s, spec["arm_b"])]
        dn = float(ra["net_gain_pct"]) - float(rb["net_gain_pct"])
        dh = float(ra["hit_rate_pct"]) - float(rb["hit_rate_pct"])
        diffs_net.append(dn)
        diffs_hit.append(dh)
        stratum_groups.setdefault(e["kind"], []).append(dn)
        ba = ra["block_traces"]
        bb = rb["block_traces"]
        b_diffs = [
            100.0 * (float(xa["hits"]) - DEFAULT_R_BAR * float(xa["paid_calls"])) / float(T)
            - 100.0 * (float(xb["hits"]) - DEFAULT_R_BAR * float(xb["paid_calls"])) / float(T)
            for xa, xb in zip(ba, bb)
        ]
        blk_groups.append(b_diffs)

    arr = np.asarray(diffs_net, dtype=np.float64)
    arr_h = np.asarray(diffs_hit, dtype=np.float64)
    sd = float(arr.std(ddof=1)) if arr.size >= 2 else 0.0
    mean = float(arr.mean()) if arr.size else 0.0
    se = sd / math.sqrt(arr.size) if arr.size else 0.0
    q25, q50, q75 = (float(v) for v in np.quantile(arr, [0.25, 0.5, 0.75])) if arr.size else (0.0, 0.0, 0.0)
    return {
        "name": spec["name"],
        "family": spec["family"],
        "arm_a": spec["arm_a"],
        "arm_b": spec["arm_b"],
        "direction": spec["direction"],
        "strata": list(spec["strata"]),
        "n_pilot_seeds": int(arr.size),
        "mean_net_gain_diff_pct": round(mean, 6),
        "sd_net_gain_diff_pct": round(sd, 6),
        "se_net_gain_diff_pct": round(se, 6),
        "median_net_gain_diff_pct": round(q50, 6),
        "iqr_net_gain_diff_pct": round(q75 - q25, 6),
        "min_net_gain_diff_pct": round(float(arr.min()), 6) if arr.size else 0.0,
        "max_net_gain_diff_pct": round(float(arr.max()), 6) if arr.size else 0.0,
        "cohen_dz": round(mean / sd, 6) if sd > 0.0 else 0.0,
        "mean_hit_rate_diff_pct": round(float(arr_h.mean()), 6) if arr_h.size else 0.0,
        "sd_hit_rate_diff_pct": round(float(arr_h.std(ddof=1)), 6) if arr_h.size >= 2 else 0.0,
        "by_stratum": {
            k: {
                "n": len(v),
                "mean_pct": round(float(np.mean(v)), 6),
                "sd_pct": round(float(np.std(v, ddof=1)), 6) if len(v) >= 2 else 0.0,
            }
            for k, v in sorted(stratum_groups.items())
        },
        "block_cluster_icc": one_way_icc1(blk_groups),
        "stratum_cluster_icc": one_way_icc1(list(stratum_groups.values())),
    }


def compute_power_report(
    j01_mei: dict[str, Any],
    contrast_summaries: list[dict[str, Any]],
    *,
    budget_cap_main: int = J07_CONFIRM_MAIN_COUNT,
    holm_alpha: float = HOLM_ALPHA,
    safety_alpha: float = SAFETY_ALPHA,
    ni_margin_pct: float = DEFAULT_NI_MARGIN_PCT,
    target_power: float = TARGET_POWER,
) -> dict[str, Any]:
    """Compute exact deterministic Holm-adjusted noncentral-t power and n_confirm."""
    k_primary = sum(1 for c in contrast_summaries if c["family"] == "primary")
    alpha_step1 = float(holm_alpha) / max(1, k_primary)

    c_4096_pct = round(100.0 * float(j01_mei["H_4096_M_57_rbar_0.5"]["threshold"]), 4)
    c_4096_net_pct = round(100.0 * float(j01_mei["H_4096_net_M_57_rbar_0.5"]["threshold"]), 4)
    c_65536_pct = round(100.0 * float(j01_mei["H_65536_M_57_rbar_0.5"]["threshold"]), 4)
    locked_delta_min_pct = round(c_65536_pct * MAX_SUPPORT_CONTEXT_FRACTION, 4)

    delta_grid = [
        {"label": "j01_mei_H4096_cell_pct", "delta_pct": c_4096_pct},
        {"label": "j01_mei_H4096_net_cell_pct", "delta_pct": c_4096_net_pct},
        {"label": "j01_mei_H65536_cell_pct", "delta_pct": c_65536_pct},
        {"label": "j01_mei_H65536_support_q125_pct", "delta_pct": locked_delta_min_pct},
        {"label": "practical_1_00_pp", "delta_pct": 1.00},
        {"label": "practical_0_50_pp", "delta_pct": 0.50},
        {"label": "practical_0_25_pp", "delta_pct": 0.25},
    ]

    primary_results = []
    for c in contrast_summaries:
        if c["family"] != "primary":
            continue
        sd = float(c["sd_net_gain_diff_pct"])
        deff_stratum = max(1.0, float(c["stratum_cluster_icc"]["deff"]))
        n_req, pw_req = required_n_paired(
            locked_delta_min_pct, sd, alpha_step1, target_power=target_power
        )
        n_adj = int(math.ceil(n_req * deff_stratum)) if n_req is not None else None
        pw_at_cap = paired_nct_power(budget_cap_main, locked_delta_min_pct, sd, alpha_step1)
        powered_within_cap = n_adj is not None and n_adj <= budget_cap_main
        # Sensitivity over delta_grid + power curve.
        sens = []
        for dg in delta_grid:
            dn, dpw = required_n_paired(dg["delta_pct"], sd, alpha_step1, target_power=target_power)
            sens.append({
                "label": dg["label"],
                "delta_pct": dg["delta_pct"],
                "n_confirm_paired": dn,
                "n_confirm_cluster_adjusted": int(math.ceil(dn * deff_stratum)) if dn is not None else None,
                "achieved_power": round(dpw, 6),
                "within_budget_cap": bool(dn is not None and math.ceil(dn * deff_stratum) <= budget_cap_main),
            })
        curve = [
            {"n": n_val, "power": round(paired_nct_power(n_val, locked_delta_min_pct, sd, alpha_step1), 6)}
            for n_val in (6, 12, 24, 32, 48, 64, 96, 128, 256, 512)
        ]
        primary_results.append({
            "name": c["name"],
            "arm_a": c["arm_a"],
            "arm_b": c["arm_b"],
            "sd_pilot_pct": sd,
            "mean_pilot_pct": c["mean_net_gain_diff_pct"],
            "deff_stratum": deff_stratum,
            "alpha_holm_step1": round(alpha_step1, 8),
            "delta_min_pct": locked_delta_min_pct,
            "n_confirm_paired": n_req,
            "achieved_power_at_n_confirm": round(pw_req, 6),
            "n_confirm_cluster_adjusted": n_adj,
            "power_at_budget_cap": round(pw_at_cap, 6),
            "powered_within_budget_cap": bool(powered_within_cap),
            "delta_sensitivity": sens,
            "power_curve": curve,
        })

    safety_results = []
    for c in contrast_summaries:
        if c["family"] != "safety_non_inferiority":
            continue
        sd = float(c["sd_net_gain_diff_pct"])
        # Non-inferiority under H1: true mean == 0 (margin = ni_margin_pct).
        n_ni, pw_ni = required_n_paired(ni_margin_pct, sd, safety_alpha, target_power=target_power)
        pw_at_cap = paired_nct_power(budget_cap_main, ni_margin_pct, sd, safety_alpha)
        safety_results.append({
            "name": c["name"],
            "margin_ni_pct": ni_margin_pct,
            "safety_alpha": safety_alpha,
            "sd_pilot_pct": sd,
            "mean_pilot_pct": c["mean_net_gain_diff_pct"],
            "n_confirm_ni_paired": n_ni,
            "achieved_power_at_n_confirm": round(pw_ni, 6),
            "power_at_budget_cap": round(pw_at_cap, 6),
            "powered_within_budget_cap": bool(n_ni is not None and n_ni <= budget_cap_main),
        })

    max_primary_paired = max((r["n_confirm_paired"] for r in primary_results if r["n_confirm_paired"] is not None), default=None)
    any_primary_unbounded = any(r["n_confirm_paired"] is None for r in primary_results)
    max_primary_adj = (
        None
        if any_primary_unbounded
        else max((r["n_confirm_cluster_adjusted"] for r in primary_results if r["n_confirm_cluster_adjusted"] is not None), default=None)
    )
    max_safety_n = (
        None
        if any(r["n_confirm_ni_paired"] is None for r in safety_results)
        else max((r["n_confirm_ni_paired"] for r in safety_results if r["n_confirm_ni_paired"] is not None), default=None)
    )
    all_powered = (
        (not any_primary_unbounded)
        and all(r["powered_within_budget_cap"] for r in primary_results)
        and all(r["powered_within_budget_cap"] for r in safety_results)
    )
    # Per J06 fail rule: never shrink delta_min/alpha/power to force promotion!
    if all_powered:
        assert max_primary_adj is not None and max_safety_n is not None
        n_confirm_locked = int(max(max_primary_adj, max_safety_n))
        design_status = "powered_confirmatory"
        promotion_allowed = True
        fail_rule_note = "All primary and safety contrasts reach >=0.80 power within the 128-seed J07 budget."
    else:
        n_confirm_locked = int(budget_cap_main)
        design_status = "underpowered_exploratory"
        promotion_allowed = False
        fail_rule_note = (
            "Required n_confirm exceeds the 128-seed J07 budget cap; per J06 fail rule, "
            "this regime is explicitly labeled exploratory and cannot promote defaults."
        )

    return {
        "schema": "clipr-j06-power/1",
        "node": "J06",
        "default_policy": "direct/mlp",
        "method": "exact_paired_noncentral_t_holm_step1_worst_case",
        "holm_alpha": holm_alpha,
        "k_primary": k_primary,
        "alpha_holm_step1": round(alpha_step1, 8),
        "safety_alpha": safety_alpha,
        "target_power": target_power,
        "ni_margin_pct": ni_margin_pct,
        "j01_mei_provenance": {
            "H_4096_M_57_rbar_0.5_threshold_pct": c_4096_pct,
            "H_4096_net_M_57_rbar_0.5_threshold_pct": c_4096_net_pct,
            "H_65536_M_57_rbar_0.5_threshold_pct": c_65536_pct,
            "support_context_fraction": MAX_SUPPORT_CONTEXT_FRACTION,
            "locked_delta_min_pct": locked_delta_min_pct,
        },
        "budget_cap_main": int(budget_cap_main),
        "n_confirm_required_primary_paired_max": None if any_primary_unbounded else max_primary_paired,
        "n_confirm_required_primary_cluster_adjusted_max": max_primary_adj,
        "n_confirm_required_safety_max": max_safety_n,
        "n_confirm_planned_j07": int(n_confirm_locked),
        "design_status": design_status,
        "promotion_allowed": bool(promotion_allowed),
        "fail_rule_note": fail_rule_note,
        "primary_contrasts": primary_results,
        "safety_contrasts": safety_results,
    }


def build_confirm_analysis_spec(
    *,
    locked_knobs: dict[str, int],
    tuned_params: dict[str, Any],
    power_report: dict[str, Any],
) -> dict[str, Any]:
    """Canonical specification for the future J07 analyzer (studies/joint/confirm.py)."""
    return {
        "schema": "clipr-j07-confirm-spec/1",
        "target_module": "studies/joint/confirm.py",
        "metric_primary": "net_gain_pct = 100 * (hits - (r_bar + lam_tau) * paid_calls) / reads",
        "metric_auxiliary": [
            "hit_rate_pct = 100 * hits / reads",
            "net_score_j05 = 100 * hits / reads - 0.25",
            "throughput_adjusted_gain_pct = net_gain_pct - 100 * 0.008272 * outer_cpu_ms / reads",
        ],
        "unit_of_inference": "independent_seed_paired_difference",
        "no_block_pseudoreplication": True,
        "arms": [s["arm"] for s in bench.ARMS_SPEC],
        "calibrated_knobs": dict(sorted(locked_knobs.items())),
        "tuned_params": {
            "bundle_g": DEFAULT_BUNDLE_G,
            "bundle_m": int(tuned_params["selected_bundle_m"]),
            "pi": float(tuned_params["locked_pi"]),
            "delay_ticks": int(tuned_params["locked_delay_ticks"]),
            "r_bar": float(tuned_params["locked_r_bar"]),
            "lam_tau": float(tuned_params["locked_lam_tau"]),
        },
        "primary_contrasts": list(PRIMARY_CONTRASTS),
        "safety_contrasts": list(SAFETY_CONTRASTS),
        "secondary_contrasts": list(SECONDARY_CONTRASTS),
        "holm_bonferroni_procedure": {
            "primary_alpha": HOLM_ALPHA,
            "primary_family_size": len(PRIMARY_CONTRASTS),
            "step_down": "sort p_1 <= ... <= p_k; reject up to first i where p_i > alpha / (k - i + 1)",
            "secondary_alpha": HOLM_ALPHA,
            "secondary_family_size": len(SECONDARY_CONTRASTS),
            "test_statistic": "paired_one_sided_upper_t_for_primary_lower_ni_for_safety_two_sided_for_secondary",
        },
        "equal_compute_gate": {
            "tolerance_median": bench.TOL_MED,
            "tolerance_q90": bench.TOL_Q90,
            "fail_action": "cancel_efficiency_verdict_report_cost_curves_only",
        },
        "equal_wall_time_separation": True,
        "independent_recount_required": True,
        "delta_min_pct": float(power_report["j01_mei_provenance"]["locked_delta_min_pct"]),
        "non_inferiority_margin_pct": float(DEFAULT_NI_MARGIN_PCT),
        "n_confirm_planned": int(power_report["n_confirm_planned_j07"]),
        "design_status": str(power_report["design_status"]),
        "promotion_allowed": bool(power_report["promotion_allowed"]),
    }


def _build_evidence(out_dir: Path, prior_json_paths: tuple[Path, ...]) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_root = Path(__file__).resolve().parents[2]
    pilot_py_sha = _sha256_file(Path(__file__).resolve())

    j01_path = repo_root / "production" / "evidence" / "J01" / "protocol.json"
    j01_data = json.loads(j01_path.read_text(encoding="utf-8"))
    j01_mei = j01_data["mei_regimes"]

    pilot_registry = build_j06_pilot_registry(consumer_sha=pilot_py_sha)
    pilot_main = [e for e in pilot_registry["entries"] if e["split"] == "dev"]
    tune_subset = pilot_main[:J06_TUNE_SUBSET]
    calib_subset = pilot_main[:J06_CALIB_SEEDS]

    # Preliminary unopened J07 pool check BEFORE executing any pilot seed.
    j07_pool_pre = build_j07_unopened_confirm_pool(confirm_spec_sha="")
    disjoint_audit = verify_j06_j07_disjoint(
        pilot_registry, j07_pool_pre, prior_json_paths=prior_json_paths
    )
    for e in pilot_main:
        assert_not_j07_seed(int(e["stream_seed"]))

    t0 = time.perf_counter()
    # 1. Pilot parameter tuning (sparse proposal cap, pi, delay, net-gain).
    tuning = _run_tuning_sweeps(tune_subset)

    # 2. J05 hardening: explicit equal-compute knob calibration on J06 pilot seeds.
    calibration = _calibrate_equal_compute_knobs(calib_subset)
    locked_knobs = {arm: int(info["calibrated_knob"]) for arm, info in calibration["arms"].items()}

    # 3. Balanced 12-seed x 15-arm pilot matrix at calibrated knobs (with block traces).
    by_seed_arm: dict[tuple[int, str], dict[str, Any]] = {}
    arm_totals: dict[str, dict[str, Any]] = {}
    total_fallbacks = 0
    total_paid_while_withdrawn = 0

    for spec in bench.ARMS_SPEC:
        arm = spec["arm"]
        arm_runs = []
        for e in pilot_main:
            s = int(e["stream_seed"])
            assert_not_j07_seed(s)
            res = bench.run_arm_stream(
                arm, s, e["kind"],
                knob=locked_knobs[arm],
                blocks=BLOCKS,
                device="cpu",
                instrumented=True,
                record_block_trace=True,
            )
            res["hit_rate_pct"] = round(100.0 * res["hits"] / res["reads"], 6)
            res["net_gain_pct"] = round(net_gain_pct(res["hits"], res["reads"], res["paid_calls"]), 6)
            by_seed_arm[(s, arm)] = res
            arm_runs.append(res)
            total_fallbacks += int(res["fallbacks"])
            total_paid_while_withdrawn += int(res["ordinary_paid_while_withdrawn"])

        arm_totals[arm] = {
            "knob_value": locked_knobs[arm],
            "mean_hit_rate_pct": round(float(np.mean([r["hit_rate_pct"] for r in arm_runs])), 6),
            "mean_net_gain_pct": round(float(np.mean([r["net_gain_pct"] for r in arm_runs])), 6),
            "sd_net_gain_pct": round(float(np.std([r["net_gain_pct"] for r in arm_runs], ddof=1)), 6),
            "mean_paid_calls": round(float(np.mean([r["paid_calls"] for r in arm_runs])), 3),
            "mean_exposed_contexts": round(float(np.mean([r["exposed_contexts"] for r in arm_runs])), 3),
            "median_cpu_ms": round(bench._median([r["timing"]["outer_cpu_ms"] for r in arm_runs]), 4),
            "q90_cpu_ms": round(bench._q90([r["timing"]["outer_cpu_ms"] for r in arm_runs]), 4),
            "median_wall_ms": round(bench._median([r["timing"]["outer_wall_ms"] for r in arm_runs]), 4),
            "total_fallbacks": int(sum(r["fallbacks"] for r in arm_runs)),
            "total_ordinary_paid_while_withdrawn": int(sum(r["ordinary_paid_while_withdrawn"] for r in arm_runs)),
        }

    all_specs = list(PRIMARY_CONTRASTS) + list(SAFETY_CONTRASTS) + list(SECONDARY_CONTRASTS)
    contrast_summaries = [_summarize_contrast(sp, by_seed_arm, pilot_main) for sp in all_specs]
    power_report = compute_power_report(j01_mei, contrast_summaries)
    confirm_spec = build_confirm_analysis_spec(
        locked_knobs=locked_knobs,
        tuned_params=tuning,
        power_report=power_report,
    )
    confirm_spec_sha = _sha256_bytes(_canonical_json_bytes(confirm_spec))
    j07_pool = build_j07_unopened_confirm_pool(confirm_spec_sha=confirm_spec_sha)
    # Re-verify final pool object against pilot & priors.
    disjoint_audit = verify_j06_j07_disjoint(
        pilot_registry, j07_pool, prior_json_paths=prior_json_paths
    )
    runtime_s = round(time.perf_counter() - t0, 3)

    pilot_doc = {
        "schema": "clipr-j06-pilot/1",
        "node": "J06",
        "default_policy": "direct/mlp",
        "research_only": True,
        "blocks": BLOCKS,
        "eval_reads_per_stream": EVAL_READS,
        "device": "cpu",
        "runtime_seconds": runtime_s,
        "j07_seeds_executed": 0,
        "total_matrix_runs": len(pilot_main) * len(bench.ARMS_SPEC),
        "total_fallbacks": int(total_fallbacks),
        "total_ordinary_paid_while_withdrawn": int(total_paid_while_withdrawn),
        "seed_registry": pilot_registry,
        "disjoint_seed_audit": disjoint_audit,
        "tuning_sweeps": tuning,
        "equal_compute_calibration": calibration,
        "arm_summaries": arm_totals,
        "paired_contrasts": contrast_summaries,
    }
    pilot_path = out_dir / "pilot.json"
    power_path = out_dir / "power.json"
    lock_path = out_dir / "lock.json"

    pilot_path.write_text(json.dumps(pilot_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    power_path.write_text(json.dumps(power_report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    code_sha256 = {}
    for rel in LOCKED_CODE_PATHS:
        code_sha256[rel] = _sha256_file(repo_root / rel)
    code_sha256["production/evidence/J06/pilot.json"] = _sha256_file(pilot_path)
    code_sha256["production/evidence/J06/power.json"] = _sha256_file(power_path)

    eq_wall_deadline = round(max(60.0, float(calibration["pilot_b_cpu_median_ms"]) * 1.15), 2)
    lock_doc = {
        "schema": "clipr-j06-lock/1",
        "node": "J06",
        "locked_for_node": "J07",
        "default_policy": f"{policies.DEFAULT}/{policies.DEFAULT_STYLE}",
        "research_only": True,
        "confirm_py_target_path": "studies/joint/confirm.py",
        "confirm_py_exists_at_j06": False,
        "confirm_analysis_spec": confirm_spec,
        "confirm_analysis_spec_sha256": confirm_spec_sha,
        "code_sha256": code_sha256,
        "model_policy_configs": {
            "default_policy": f"{policies.DEFAULT}/{policies.DEFAULT_STYLE}",
            "clipr_board_args": {"in_ch": 1, "h": 2, "w": 3, "arms": ARMS, "style": "mlp"},
            "optimizer": "Adam",
            "lr": 0.012,
            "blocks": BLOCKS,
            "T_per_block": T,
            "eval_reads": EVAL_READS,
            "fixed_pi": DEFAULT_PI,
            "bundle_g": DEFAULT_BUNDLE_G,
            "bundle_m": int(tuning["selected_bundle_m"]),
            "delay_ticks": int(tuning["locked_delay_ticks"]),
            "r_bar": DEFAULT_R_BAR,
            "lam_tau": DEFAULT_LAM_TAU,
            "calibrated_knobs": dict(sorted(locked_knobs.items())),
            "calibration_unmatched_arms_on_pilot": list(calibration["unmatched_arms"]),
            "equal_wall_time_deadline_ms": eq_wall_deadline,
            "cublas_workspace_config_for_cuda": ":4096:8",
        },
        "contrasts": {
            "primary": list(PRIMARY_CONTRASTS),
            "safety_non_inferiority": list(SAFETY_CONTRASTS),
            "secondary": list(SECONDARY_CONTRASTS),
        },
        "effect_and_error_control": {
            "delta_min_pct": float(power_report["j01_mei_provenance"]["locked_delta_min_pct"]),
            "delta_min_source": "J01 H_65536_M_57_rbar_0.5 threshold=0.0482 * 100 * 1/8 context support",
            "non_inferiority_margin_pct": float(DEFAULT_NI_MARGIN_PCT),
            "holm_alpha": HOLM_ALPHA,
            "holm_primary_family_size": len(PRIMARY_CONTRASTS),
            "holm_step1_alpha": float(power_report["alpha_holm_step1"]),
            "safety_alpha": SAFETY_ALPHA,
            "secondary_holm_alpha": HOLM_ALPHA,
            "secondary_family_size": len(SECONDARY_CONTRASTS),
            "target_power": TARGET_POWER,
        },
        "sample_size_lock": {
            "n_confirm_planned": int(power_report["n_confirm_planned_j07"]),
            "n_confirm_required_primary_paired_max": power_report["n_confirm_required_primary_paired_max"],
            "n_confirm_required_primary_cluster_adjusted_max": power_report["n_confirm_required_primary_cluster_adjusted_max"],
            "n_confirm_required_safety_max": power_report["n_confirm_required_safety_max"],
            "j07_budget_cap_main": J07_CONFIRM_MAIN_COUNT,
            "j07_budget_cap_cuda": J07_CONFIRM_CUDA_COUNT,
            "design_status": str(power_report["design_status"]),
            "promotion_allowed": bool(power_report["promotion_allowed"]),
        },
        "stopping_and_missing_rules": {
            "stopping_rule": "fixed_n_single_look_zero_early_peeking_zero_optional_stopping",
            "seed_substitution": "forbidden",
            "missing_or_failed_stream_rule": (
                "retain_intent_to_treat_with_fallback_flag_zero_imputation; "
                "halt_and_reregister_if_failure_rate_gt_0.02_or_design_violation"
            ),
            "equal_compute_tolerance_rule": (
                "confirm_arms_outside_5pct_median_or_10pct_q90_cancel_efficiency_verdict_to_cost_curve_only"
            ),
            "underpowered_exploratory_rule": (
                "if_n_confirm_exceeds_budget_cap_label_exploratory_and_block_default_promotion"
            ),
            "adversarial_and_recount_rule": "raw_xz_plus_independent_recount_required_in_j07",
        },
        "j07_confirm_pool": j07_pool,
        "disjoint_seed_audit": disjoint_audit,
    }
    lock_path.write_text(json.dumps(lock_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return {
        "pilot_bytes": pilot_path.stat().st_size,
        "power_bytes": power_path.stat().st_size,
        "lock_bytes": lock_path.stat().st_size,
        "total_bytes": pilot_path.stat().st_size + power_path.stat().st_size + lock_path.stat().st_size,
        "runtime_seconds": runtime_s,
        "selected_bundle_m": int(tuning["selected_bundle_m"]),
        "matched_arms_count": int(calibration["matched_count"]),
        "unmatched_arms": list(calibration["unmatched_arms"]),
        "design_status": str(power_report["design_status"]),
        "n_confirm_planned": int(power_report["n_confirm_planned_j07"]),
        "promotion_allowed": bool(power_report["promotion_allowed"]),
        "total_fallbacks": int(total_fallbacks),
        "total_ordinary_paid_while_withdrawn": int(total_paid_while_withdrawn),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run J06 PyTorch pilot and lock J07 protocol.")
    parser.add_argument("--build-evidence", type=Path, required=True)
    parser.add_argument("--prior-json", type=Path, action="append", default=[])
    args = parser.parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    summary = _build_evidence(args.build_evidence, tuple(args.prior_json))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
