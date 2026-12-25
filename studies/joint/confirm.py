"""Research-only J07 independent confirmation and reduction analyzer.

Executes the locked J06 protocol (``production/evidence/J06/lock.json``) on the
previously unopened 160-slot J07 confirmation seed pool (128 main CPU slots +
32 CUDA slots) without modifying ``lock.json``, thresholds, knobs, stopping
rules, or the default ``direct``/``mlp`` policy surface.

Design components:
  1. Fail-closed lock verification: checks every digest in ``code_sha256``,
     canonical ``confirm_analysis_spec_sha256``, unopened pool metadata, and
     seed disjointness against J01-J06 and v1.0.0 exclusions before running any
     J07 confirmation seed.
  2. Full locked equal-compute CPU matrix (128 seeds x 15 arms, instrumented
     with all 19 exclusive phases) and separate equal-wall-time CPU matrix
     (128 seeds x 15 arms at locked deadline 108.85 ms).
  3. Separate CUDA confirmation slice on the 32 reserved ``confirm_cuda`` slots
     (never pooled into CPU main inference) with ``CUBLAS_WORKSPACE_CONFIG=:4096:8``.
  4. Sign perturbation reduction checks on a deterministic balanced subset
     (full non-base reward sign flip and unary-preserving interaction sign flip)
     plus proposal-cost included vs excluded full contrast matrices and
     cost-coefficient sensitivity grids.
  5. Deterministic XZ-compressed per-seed/arm raw ledger (``raw.xz``) and
     independent recount analyzer (``contrasts.json``) reporting paired diffs,
     paired and stratum-DEFF-adjusted CIs, Holm-Bonferroni adjusted p-values,
     and honest superiority, safety, and net-cost verdicts (including negative
     or ambiguous outcomes).

Nothing in the default ``direct``/``mlp`` path imports or enables this module.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import lzma
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import stats as scipy_stats

from clipr_net import policies, reentry
from clipr_net.cost import calibrate_overhead
from clipr_net.decision import ARMS, N, action
from clipr_net.policies import Policy
from clipr_net.reuse import Bank
from clipr_net.world import T, X, schedule, world
from studies.joint import bench
from studies.joint import pilot as j06

LOCK_REL_PATH = "production/evidence/J06/lock.json"
PILOT_REL_PATH = "production/evidence/J06/pilot.json"
PRIOR_REL_PATHS: tuple[str, ...] = (
    "production/evidence/J01/protocol.json",
    "production/evidence/J02/scaling.json",
    "production/evidence/J03/null_coverage.json",
    "production/evidence/J04/transitions.json",
    "production/evidence/J05/trace.json",
)

PROPOSAL_PHASES: tuple[str, ...] = (
    "candidate_construction",
    "relation_screening",
    "graph_construction",
    "cross_fitting",
)
REENTRY_OVERHEAD_PHASES: tuple[str, ...] = (
    "revalidation",
    "switching",
    "memory_maintenance",
    "controller",
)
PHASE_INDEX: dict[str, int] = {p: i for i, p in enumerate(bench.PHASE_NAMES)}

LAM_MS = 0.008272
LAM_PROP_SWEEP: tuple[float, ...] = (0.0, LAM_MS, 0.05, 0.1, 0.25, 0.5)
LAM_TAU_SWEEP: tuple[float, ...] = (0.0, 0.01, 0.05, 0.1)
FAILURE_RATE_LIMIT = 0.02

SIGN_PERT_PER_STRATUM = 8
SIGN_PERT_ARMS: tuple[str, ...] = (
    "joint_discovery_reentry",
    "best_unary",
    "direct_reinvest_steps",
    "cheap_proxy",
    "direct_mlp",
)
SIGN_PERT_MODES: tuple[str, ...] = ("full_flip", "interaction_flip")
RAW_XZ_MAX_BYTES = 5 * 1024 * 1024

# Orthonormal unary basis matrix [1, X[:,0], ..., X[:,5]] on {-1, +1}^6.
_UNARY_BASIS = np.column_stack([np.ones(N, dtype=np.float64), X.astype(np.float64)])


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def load_and_verify_lock(
    lock_path: Path,
    repo_root: Path,
    *,
    pilot_path: Path | None = None,
    prior_json_paths: tuple[Path, ...] | None = None,
) -> dict[str, Any]:
    """Load lock.json and fail closed on any digest, pool, or policy mismatch."""
    lock_bytes = lock_path.read_bytes()
    lock_doc = json.loads(lock_bytes.decode("utf-8"))
    if lock_doc.get("schema") != "clipr-j06-lock/1":
        raise ValueError(f"unexpected lock schema: {lock_doc.get('schema')!r}")
    if lock_doc.get("locked_for_node") != "J07":
        raise ValueError(f"lock is not targeted at J07: {lock_doc.get('locked_for_node')!r}")
    if policies.DEFAULT != "direct" or policies.DEFAULT_STYLE != "mlp":
        raise ValueError("default policy surface must stay direct/mlp")
    if lock_doc.get("default_policy") != "direct/mlp":
        raise ValueError(f"unexpected lock default_policy: {lock_doc.get('default_policy')!r}")

    spec = lock_doc["confirm_analysis_spec"]
    spec_sha = _sha256_bytes(_canonical_json_bytes(spec))
    if spec_sha != lock_doc.get("confirm_analysis_spec_sha256"):
        raise ValueError("confirm_analysis_spec_sha256 mismatch")

    code_hashes = lock_doc.get("code_sha256", {})
    if not code_hashes:
        raise ValueError("lock.json has empty code_sha256")
    for rel, expected_sha in sorted(code_hashes.items()):
        fpath = repo_root / rel
        if not fpath.is_file():
            raise ValueError(f"missing locked file: {rel}")
        got = _sha256_file(fpath)
        if got != expected_sha:
            raise ValueError(f"SHA-256 mismatch for locked file {rel}: {got} != {expected_sha}")

    pool = lock_doc["j07_confirm_pool"]
    if pool.get("status") != "unopened":
        raise ValueError(f"J07 pool is not marked unopened: {pool.get('status')!r}")
    if pool.get("opened_in_j06") is not False or pool.get("executed_in_j06") != 0:
        raise ValueError("J07 pool shows prior opening in J06")
    if pool.get("n_main_slots") != 128 or pool.get("n_cuda_slots") != 32:
        raise ValueError("unexpected J07 slot counts")
    entries = pool.get("entries", [])
    if len(entries) != 160:
        raise ValueError(f"expected 160 J07 entries, got {len(entries)}")
    for e in entries:
        if e.get("scope_tag") != 1107 or e.get("consumer_sha256") != spec_sha:
            raise ValueError(f"invalid J07 entry binding: {e.get('id')!r}")
        if e.get("opened_in_j06") is not False:
            raise ValueError(f"J07 entry marked opened in J06: {e.get('id')!r}")

    p_path = pilot_path if pilot_path is not None else (repo_root / PILOT_REL_PATH)
    priors = (
        prior_json_paths
        if prior_json_paths is not None
        else tuple(repo_root / rel for rel in PRIOR_REL_PATHS)
    )
    pilot_doc = json.loads(p_path.read_text(encoding="utf-8"))
    disjoint = j06.verify_j06_j07_disjoint(
        pilot_doc["seed_registry"], pool, prior_json_paths=priors
    )
    if not disjoint.get("ok"):
        raise ValueError("J06 vs J07 disjoint seed audit failed")

    return {
        "lock_sha256": _sha256_bytes(lock_bytes),
        "confirm_analysis_spec_sha256": spec_sha,
        "lock_doc": lock_doc,
        "disjoint_audit": disjoint,
    }


def holm_bonferroni(p_values: list[float], alpha: float) -> tuple[list[float], list[bool]]:
    """Exact monotonic Holm-Bonferroni step-down adjusted p-values and rejections."""
    k = len(p_values)
    if k == 0:
        return [], []
    order = sorted(range(k), key=lambda i: (float(p_values[i]), i))
    adj = [0.0] * k
    rej = [False] * k
    running_max = 0.0
    stopped = False
    for rank, idx in enumerate(order):
        mult = k - rank
        p_raw = float(p_values[idx])
        raw_adj = min(1.0, max(0.0, mult * p_raw))
        running_max = max(running_max, raw_adj)
        adj[idx] = running_max
        if not stopped and p_raw <= alpha / float(mult):
            rej[idx] = True
        else:
            stopped = True
    return adj, rej


def _one_sided_upper_p(t_stat: float, df: int) -> float:
    return float(scipy_stats.t.sf(t_stat, df=df))


def _two_sided_p(t_stat: float, df: int) -> float:
    return float(2.0 * scipy_stats.t.sf(abs(t_stat), df=df))


def paired_contrast_stats(
    diffs: list[float] | np.ndarray,
    direction: str,
    *,
    alpha: float = 0.05,
    margin_pct: float = 0.0,
    delta_min_pct: float = 0.0,
    stratum_groups: dict[str, list[float]] | None = None,
) -> dict[str, Any]:
    """Compute paired Student-t, CIs, stratum-DEFF-adjusted CIs, and win/tie/loss."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = int(arr.size)
    if n < 2:
        raise ValueError(f"need at least 2 paired seeds, got {n}")
    df = n - 1
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1))
    se = sd / math.sqrt(float(n))
    t_crit_2s = float(scipy_stats.t.ppf(1.0 - alpha / 2.0, df=df))
    t_crit_1s = float(scipy_stats.t.ppf(1.0 - alpha, df=df))
    ci95_2s = [mean - t_crit_2s * se, mean + t_crit_2s * se]
    lb95_1s = mean - t_crit_1s * se

    if direction == "greater":
        if se == 0.0:
            t_stat = math.inf if mean > 0.0 else (-math.inf if mean < 0.0 else 0.0)
            p_raw = 0.0 if mean > 0.0 else (1.0 if mean < 0.0 else 0.5)
            t_mei = math.inf if mean > delta_min_pct else (-math.inf if mean < delta_min_pct else 0.0)
            p_mei = 0.0 if mean > delta_min_pct else (1.0 if mean < delta_min_pct else 0.5)
        else:
            t_stat = mean / se
            p_raw = _one_sided_upper_p(t_stat, df)
            t_mei = (mean - delta_min_pct) / se
            p_mei = _one_sided_upper_p(t_mei, df)
    elif direction == "non_inferior":
        if se == 0.0:
            t_stat = math.inf if (mean + margin_pct) > 0.0 else (-math.inf if (mean + margin_pct) < 0.0 else 0.0)
            p_raw = 0.0 if (mean + margin_pct) > 0.0 else (1.0 if (mean + margin_pct) < 0.0 else 0.5)
        else:
            t_stat = (mean + margin_pct) / se
            p_raw = _one_sided_upper_p(t_stat, df)
        t_mei = 0.0
        p_mei = 1.0
    elif direction == "two_sided":
        if se == 0.0:
            t_stat = math.inf if mean > 0.0 else (-math.inf if mean < 0.0 else 0.0)
            p_raw = 0.0 if mean != 0.0 else 1.0
        else:
            t_stat = mean / se
            p_raw = _two_sided_p(t_stat, df)
        t_mei = 0.0
        p_mei = 1.0
    else:
        raise ValueError(f"unsupported contrast direction: {direction!r}")

    icc_info = (
        j06.one_way_icc1(list(stratum_groups.values()))
        if (stratum_groups and len(stratum_groups) >= 2)
        else {"k_clusters": len(stratum_groups or {}), "icc_raw": 0.0, "icc_clamped": 0.0, "deff": 1.0}
    )
    deff = float(icc_info.get("deff", 1.0))
    se_cluster = se * math.sqrt(deff)
    n_eff = float(n) / deff if deff > 0.0 else float(n)
    df_cluster = max(1.0, n_eff - 1.0)
    t_crit_c2s = float(scipy_stats.t.ppf(1.0 - alpha / 2.0, df=df_cluster))
    t_crit_c1s = float(scipy_stats.t.ppf(1.0 - alpha, df=df_cluster))
    ci95_cluster_2s = [mean - t_crit_c2s * se_cluster, mean + t_crit_c2s * se_cluster]
    lb95_cluster_1s = mean - t_crit_c1s * se_cluster
    if se_cluster > 0.0:
        if direction == "greater":
            p_cluster = float(scipy_stats.t.sf(mean / se_cluster, df=df_cluster))
        elif direction == "non_inferior":
            p_cluster = float(scipy_stats.t.sf((mean + margin_pct) / se_cluster, df=df_cluster))
        else:
            p_cluster = float(2.0 * scipy_stats.t.sf(abs(mean / se_cluster), df=df_cluster))
    else:
        p_cluster = p_raw

    q25, q50, q75 = (float(v) for v in np.quantile(arr, [0.25, 0.5, 0.75]))
    wins = int((arr > 0.0).sum())
    ties = int((arr == 0.0).sum())
    losses = int((arr < 0.0).sum())

    out: dict[str, Any] = {
        "n": n,
        "df": df,
        "mean": round(mean, 6),
        "sd": round(sd, 6),
        "se": round(se, 6),
        "median": round(q50, 6),
        "iqr": round(q75 - q25, 6),
        "min": round(float(arr.min()), 6),
        "max": round(float(arr.max()), 6),
        "cohen_dz": round(mean / sd, 6) if sd > 0.0 else 0.0,
        "t_stat": round(t_stat, 6) if math.isfinite(t_stat) else ("inf" if t_stat > 0 else "-inf"),
        "p_raw": round(p_raw, 12),
        "ci95_two_sided": [round(ci95_2s[0], 6), round(ci95_2s[1], 6)],
        "lower_bound_95_one_sided": round(lb95_1s, 6),
        "stratum_cluster_icc": icc_info,
        "se_cluster_adjusted": round(se_cluster, 6),
        "df_cluster_adjusted": round(df_cluster, 4),
        "ci95_cluster_two_sided": [round(ci95_cluster_2s[0], 6), round(ci95_cluster_2s[1], 6)],
        "lower_bound_95_cluster_one_sided": round(lb95_cluster_1s, 6),
        "p_raw_cluster_adjusted": round(p_cluster, 12),
        "wins": wins,
        "ties": ties,
        "losses": losses,
    }
    if direction == "greater":
        out["delta_min_pct"] = round(float(delta_min_pct), 6)
        out["t_vs_delta_min"] = round(t_mei, 6) if math.isfinite(t_mei) else ("inf" if t_mei > 0 else "-inf")
        out["p_vs_delta_min"] = round(p_mei, 12)
        out["clears_delta_min_unadjusted"] = bool(p_mei <= alpha)
    if direction == "non_inferior":
        out["margin_pct"] = round(float(margin_pct), 6)
        out["non_inferior_pass"] = bool(lb95_1s > -margin_pct and p_raw <= alpha)
    if stratum_groups:
        out["by_stratum"] = {
            k: {
                "n": len(v),
                "mean": round(float(np.mean(v)), 6),
                "sd": round(float(np.std(v, ddof=1)), 6) if len(v) >= 2 else 0.0,
                "wins": int(sum(1 for x in v if x > 0.0)),
                "losses": int(sum(1 for x in v if x < 0.0)),
            }
            for k, v in sorted(stratum_groups.items())
        }
    return out


def perturb_world_probs(p_true: np.ndarray, mode: str) -> tuple[np.ndarray, dict[str, float]]:
    """Apply deterministic sign perturbation to non-base arm probabilities."""
    p_pert = np.asarray(p_true, dtype=np.float64).copy()
    if mode == "full_flip":
        p_pert[:, 1:, :] = 1.0 - p_pert[:, 1:, :]
        return p_pert, {
            "max_abs_delta": round(float(np.max(np.abs(p_pert[:, 1:, :] - p_true[:, 1:, :]))), 6),
            "max_unary_proj_drift": round(float(np.max(np.abs(p_pert[:, 1:, :] - (1.0 - p_true[:, 1:, :])))), 8),
        }
    if mode == "interaction_flip":
        # Exact OLS projection onto [1, X_0, ..., X_5]; rows of X are orthogonal on {-1,+1}^6.
        # Scale the flipped interaction residual uniformly per arm/phase if needed to stay in [0, 1]
        # without distorting the unary projection.
        max_u_drift = 0.0
        int_mags: list[float] = []
        min_scale = 1.0
        for ph in range(p_pert.shape[0]):
            for a in range(1, p_pert.shape[1]):
                z = p_true[ph, a] - 0.5
                coeff = (_UNARY_BASIS.T @ z) / float(N)
                u_proj = _UNARY_BASIS @ coeff
                int_res = z - u_proj
                scale = 1.0
                for j in range(N):
                    if int_res[j] > 0.0:
                        allow = (u_proj[j] + 0.5) / int_res[j]
                        scale = min(scale, float(allow))
                    elif int_res[j] < 0.0:
                        allow = (0.5 - u_proj[j]) / (-int_res[j])
                        scale = min(scale, float(allow))
                scale = max(0.0, min(1.0, scale))
                min_scale = min(min_scale, scale)
                z_new = u_proj - scale * int_res
                p_pert[ph, a] = np.clip(0.5 + z_new, 0.0, 1.0)
                coeff_new = (_UNARY_BASIS.T @ (p_pert[ph, a] - 0.5)) / float(N)
                max_u_drift = max(max_u_drift, float(np.max(np.abs(coeff_new - coeff))))
                int_mags.append(float(np.mean(np.abs(scale * int_res))))
        return p_pert, {
            "mean_abs_interaction_residual": round(float(np.mean(int_mags)), 6),
            "min_interaction_scale": round(min_scale, 6),
            "max_unary_proj_drift": float(max_u_drift),
        }
    raise ValueError(f"unsupported perturb mode: {mode!r}")


def run_sign_perturbed_stream(
    arm: str,
    seed: int,
    kind: str,
    *,
    knob: int,
    perturb_mode: str,
    blocks: int = 12,
) -> dict[str, Any]:
    """Run one CPU stream under a deterministic sign perturbation of p_true."""
    dev = torch.device("cpu")
    p_orig, cuts = world(seed, kind)
    p_pert, p_diag = perturb_world_probs(p_orig, perturb_mode)
    grid_dev = torch.from_numpy(X.reshape(N, 1, 2, 3)).to(dev)
    table = np.zeros(N, dtype=np.int64)
    prev_direct: np.ndarray | None = None
    prev_deployed: np.ndarray | None = None
    prev_x: np.ndarray | None = None
    prev_y: np.ndarray | None = None

    bank = Bank()
    guard_policy = Policy("guard", seed=seed) if arm == "guard" else None
    lease_sm = (
        reentry.LeaseStateMachine(
            tolerance=0.10, lam=0.4, window=32, alarm=7, initial_n_star=150, initial_alpha=0.05
        )
        if arm == "joint_discovery_reentry"
        else None
    )
    rng = np.random.default_rng([seed, 733])
    audit_rng = np.random.default_rng([seed, 919])

    total_hits = total_paid = total_exposed = total_cache = total_audits = 0
    total_gate_ctx = total_gate_unique = fallbacks = early_stops = 0
    w0 = time.perf_counter_ns()
    c0 = time.thread_time_ns()

    for b in range(blocks):
        xs, u, slots = schedule(seed, 128, b)
        act = table[xs]
        act[slots] = np.arange(1, ARMS + 1)[:, None]
        phase = np.searchsorted(cuts, np.arange(T) + b * T, side="right")
        outcome = (u < p_pert[phase, act, xs]).astype(np.int64)
        x = xs[slots]
        y = outcome[slots]
        total_hits += int(outcome.sum())
        if b == blocks - 1:
            break

        fit_key = seed * 1000 + 10 * b + 2
        try:
            if arm == "best_unary":
                scores = bench._fit_unary_plugin(x, y, dev, knob, None)
            else:
                eff_steps = (
                    bench.DEFAULT_STEPS
                    if arm in ("direct_mlp", "joint_discovery", "joint_discovery_reentry")
                    else knob
                )
                scores, _, stopped = bench._fit_mlp(
                    x, y, grid_dev, dev, fit_key, eff_steps, None,
                    early_stop=(arm == "direct_reinvest_earlystop"),
                )
                if stopped:
                    early_stops += 1

            if arm in ("joint_discovery", "joint_discovery_reentry"):
                next_table, meta = bench._joint_screen_and_test(
                    scores, x, y, seed, b + 1, dev, bank, None,
                    with_reentry=(arm == "joint_discovery_reentry"),
                    lease_sm=lease_sm,
                    audit_rng=audit_rng if arm == "joint_discovery_reentry" else None,
                    prev_direct=prev_direct,
                    prev_deployed=prev_deployed,
                    prev_x=prev_x,
                    prev_y=prev_y,
                    tick_base=b * T,
                )
            else:
                next_table, meta = bench._apply_policy_arm(
                    arm, scores, x, y, b + 1, bank, guard_policy, rng, None
                )
            next_table = np.asarray(next_table, dtype=np.int64)
        except Exception:
            next_table = np.zeros(N, dtype=np.int64)
            fallbacks += 1
            meta = dict(
                gate_ctx=0, gate_unique=0, paid_calls=0, exposed=0, cache_hits=0,
                audits=0, lease_state="fallback", ordinary_paid_while_withdrawn=0,
            )

        prev_direct = action(scores) if arm in ("joint_discovery", "joint_discovery_reentry") else None
        prev_deployed = next_table.copy()
        prev_x, prev_y = x, y
        table = next_table
        total_gate_ctx += int(meta["gate_ctx"])
        total_gate_unique += int(meta["gate_unique"])
        total_paid += int(meta["paid_calls"])
        total_exposed += int(meta["exposed"])
        total_cache += int(meta["cache_hits"])
        total_audits += int(meta["audits"])

    wall_ms = (time.perf_counter_ns() - w0) / 1e6
    cpu_ms = (time.thread_time_ns() - c0) / 1e6
    reads = blocks * T
    return {
        "arm": arm,
        "arm_code": bench.ARM_BY_NAME[arm]["code"],
        "knob_name": bench.ARM_BY_NAME[arm]["knob"],
        "knob_value": int(bench.DEFAULT_STEPS if not bench.ARM_BY_NAME[arm]["adjustable"] else knob),
        "device": "cpu",
        "seed": int(seed),
        "kind": kind,
        "blocks": int(blocks),
        "hits": int(total_hits),
        "reads": int(reads),
        "paid_calls": int(total_paid),
        "gate_unique_keys": int(total_gate_unique),
        "gate_requested_contexts": int(total_gate_ctx),
        "exposed_contexts": int(total_exposed),
        "cache_hits": int(total_cache),
        "audits": int(total_audits),
        "fallbacks": int(fallbacks),
        "early_stops": int(early_stops),
        "deadline_ms": 0.0,
        "overrun_count": 0,
        "overrun_excess_ms": 0.0,
        "ordinary_paid_while_withdrawn": (
            int(lease_sm.ordinary_paid_calls_while_withdrawn) if lease_sm is not None else 0
        ),
        "perturb_diag": p_diag,
        "timing": {
            "outer_wall_ms": wall_ms,
            "outer_cpu_ms": cpu_ms,
            "outer_gpu_event_ms": 0.0,
            "sum_excl_wall_ms": 0.0,
            "sum_excl_cpu_ms": 0.0,
            "sum_excl_gpu_event_ms": 0.0,
            "unmetered_wall_ms": wall_ms,
            "unmetered_cpu_ms": cpu_ms,
            "phases": {
                p: {"wall_ms": 0.0, "cpu_ms": 0.0, "gpu_event_ms": 0.0, "calls": 0}
                for p in bench.PHASE_NAMES
            },
            "cuda_breakdown": {},
        },
    }


def extract_raw_row(
    res: dict[str, Any],
    *,
    regime: str,
    entry_id: str,
    split: str,
    perturb_mode: str = "none",
) -> dict[str, Any]:
    """Convert one run_arm_stream result into a compact deterministic raw.xz row."""
    timing = res["timing"]
    phases = timing["phases"]
    row: dict[str, Any] = {
        "regime": regime,
        "id": entry_id,
        "split": split,
        "perturb": perturb_mode,
        "device": res["device"],
        "seed": int(res["seed"]),
        "kind": res["kind"],
        "arm": res["arm"],
        "arm_code": res["arm_code"],
        "knob": int(res["knob_value"]),
        "hits": int(res["hits"]),
        "reads": int(res["reads"]),
        "paid": int(res["paid_calls"]),
        "g_uniq": int(res["gate_unique_keys"]),
        "g_ctx": int(res["gate_requested_contexts"]),
        "exposed": int(res["exposed_contexts"]),
        "cache_hits": int(res["cache_hits"]),
        "audits": int(res["audits"]),
        "fb": int(res["fallbacks"]),
        "early": int(res["early_stops"]),
        "dl_ms": round(float(res["deadline_ms"]), 4),
        "over_n": int(res["overrun_count"]),
        "over_ms": round(float(res["overrun_excess_ms"]), 4),
        "paid_wd": int(res["ordinary_paid_while_withdrawn"]),
        "w_ms": round(float(timing["outer_wall_ms"]), 4),
        "c_ms": round(float(timing["outer_cpu_ms"]), 4),
        "g_ms": round(float(timing["outer_gpu_event_ms"]), 4),
        "sc_ms": round(float(timing["sum_excl_cpu_ms"]), 4),
        "sw_ms": round(float(timing["sum_excl_wall_ms"]), 4),
        "sg_ms": round(float(timing["sum_excl_gpu_event_ms"]), 4),
        "uc_ms": round(float(timing["unmetered_cpu_ms"]), 4),
        "uw_ms": round(float(timing["unmetered_wall_ms"]), 4),
        "pc_ms": [round(float(phases[p]["cpu_ms"]), 4) for p in bench.PHASE_NAMES],
        "pw_ms": [round(float(phases[p]["wall_ms"]), 4) for p in bench.PHASE_NAMES],
        "pg_ms": [round(float(phases[p]["gpu_event_ms"]), 4) for p in bench.PHASE_NAMES],
    }
    return row


def row_proposal_ms(row: dict[str, Any], ledger: str = "pc_ms") -> float:
    vals = row[ledger]
    return float(sum(vals[PHASE_INDEX[p]] for p in PROPOSAL_PHASES))


def row_reentry_overhead_ms(row: dict[str, Any], ledger: str = "pc_ms") -> float:
    vals = row[ledger]
    return float(sum(vals[PHASE_INDEX[p]] for p in REENTRY_OVERHEAD_PHASES))


def compute_metric_value(
    row: dict[str, Any],
    metric_name: str,
    *,
    r_bar: float = 0.5,
    lam_tau: float = 0.0,
    lam_ms: float = LAM_MS,
) -> float:
    """Compute any locked primary, auxiliary, or proposal-cost-adjusted metric."""
    hits = float(row["hits"])
    reads = float(row["reads"])
    paid = float(row["paid"])
    base_net = 100.0 * (hits - (r_bar + lam_tau) * paid) / reads
    if metric_name == "net_gain_pct":
        return base_net
    if metric_name == "hit_rate_pct":
        return 100.0 * hits / reads
    if metric_name == "net_score_j05":
        return 100.0 * hits / reads - 0.25
    if metric_name == "proposal_included_cpu_pct":
        return base_net - 100.0 * lam_ms * row_proposal_ms(row, "pc_ms") / reads
    if metric_name == "proposal_and_reentry_cpu_pct":
        overhead = row_proposal_ms(row, "pc_ms") + row_reentry_overhead_ms(row, "pc_ms")
        return base_net - 100.0 * lam_ms * overhead / reads
    if metric_name == "throughput_adjusted_gain_pct":
        return base_net - 100.0 * lam_ms * float(row["c_ms"]) / reads
    if metric_name == "wall_adjusted_gain_pct":
        return base_net - 100.0 * lam_ms * float(row["w_ms"]) / reads
    if metric_name == "gpu_event_adjusted_gain_pct":
        return base_net - 100.0 * lam_ms * float(row["g_ms"]) / reads
    if metric_name == "proposal_key_surcharged_net_gain_pct":
        return 100.0 * (hits - (r_bar + lam_tau) * (paid + float(row["g_uniq"]))) / reads
    raise ValueError(f"unknown metric {metric_name!r}")


def check_compute_gate(
    rows: list[dict[str, Any]],
    *,
    tol_med: float,
    tol_q90: float,
    ledger_key: str = "c_ms",
    ref_arm: str = "joint_discovery_reentry",
) -> dict[str, Any]:
    """Evaluate equal-compute or equal-wall vector matching across all 15 arms."""
    ref_vals = [float(r[ledger_key]) for r in rows if r["arm"] == ref_arm]
    ref_med = bench._median(ref_vals)
    per_arm: dict[str, Any] = {}
    unmatched: list[str] = []
    for arm in bench.ARM_NAMES:
        sub = [r for r in rows if r["arm"] == arm]
        vals = [float(r[ledger_key]) for r in sub]
        med = bench._median(vals)
        q90 = bench._q90(vals)
        err_med = bench._rel_err(med, ref_med)
        err_q90 = bench._rel_err(q90, ref_med)
        ok_med = err_med <= tol_med
        ok_q90 = err_q90 <= tol_q90
        matched = bool(ok_med and ok_q90)
        if not matched:
            unmatched.append(arm)
        per_arm[arm] = {
            "knob_value": int(sub[0]["knob"]) if sub else -1,
            "median_ms": round(med, 4),
            "q90_ms": round(q90, 4),
            "rel_med_err": round(err_med, 4),
            "rel_q90_err": round(err_q90, 4),
            "within_tol_med": bool(ok_med),
            "within_tol_q90": bool(ok_q90),
            "matched": matched,
            "reporting_mode": "matched" if matched else "cost_curve_only",
        }
    return {
        "reference_arm": ref_arm,
        "ledger_key": ledger_key,
        "reference_median_ms": round(ref_med, 4),
        "tolerance_median": float(tol_med),
        "tolerance_q90": float(tol_q90),
        "matched_count": len(bench.ARM_NAMES) - len(unmatched),
        "total_arms": len(bench.ARM_NAMES),
        "all_matched": len(unmatched) == 0,
        "unmatched_arms": unmatched,
        "arms": per_arm,
    }


def _evaluate_contrast_family(
    specs: list[dict[str, Any]],
    by_seed_arm: dict[tuple[int, str], dict[str, Any]],
    entries: list[dict[str, Any]],
    *,
    metric_name: str,
    alpha: float,
    delta_min_pct: float,
    r_bar: float,
    lam_tau: float,
    lam_ms: float = LAM_MS,
    apply_holm: bool = True,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for sp in specs:
        strata = set(sp["strata"])
        sel = [e for e in entries if e["kind"] in strata]
        diffs: list[float] = []
        stratum_groups: dict[str, list[float]] = {}
        for e in sel:
            s = int(e["stream_seed"])
            ra = by_seed_arm[(s, sp["arm_a"])]
            rb = by_seed_arm[(s, sp["arm_b"])]
            va = compute_metric_value(ra, metric_name, r_bar=r_bar, lam_tau=lam_tau, lam_ms=lam_ms)
            vb = compute_metric_value(rb, metric_name, r_bar=r_bar, lam_tau=lam_tau, lam_ms=lam_ms)
            d = va - vb
            diffs.append(d)
            stratum_groups.setdefault(e["kind"], []).append(d)
        stats = paired_contrast_stats(
            diffs,
            sp["direction"],
            alpha=alpha,
            margin_pct=float(sp.get("margin_pct", 0.0)),
            delta_min_pct=delta_min_pct,
            stratum_groups=stratum_groups,
        )
        results.append(
            {
                "name": sp["name"],
                "family": sp["family"],
                "arm_a": sp["arm_a"],
                "arm_b": sp["arm_b"],
                "direction": sp["direction"],
                "strata": list(sp["strata"]),
                "metric": metric_name,
                **stats,
            }
        )
    if apply_holm and results:
        p_raws = [float(r["p_raw"]) for r in results]
        q_vals, rejs = holm_bonferroni(p_raws, alpha)
        for r, q, rj in zip(results, q_vals, rejs):
            r["p_holm"] = round(q, 12)
            r["holm_reject"] = bool(rj)
    return results


def _arm_summary_table(
    rows: list[dict[str, Any]],
    *,
    r_bar: float,
    lam_tau: float,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for arm in bench.ARM_NAMES:
        sub = [r for r in rows if r["arm"] == arm]
        if not sub:
            continue
        ng = [compute_metric_value(r, "net_gain_pct", r_bar=r_bar, lam_tau=lam_tau) for r in sub]
        hr = [compute_metric_value(r, "hit_rate_pct", r_bar=r_bar, lam_tau=lam_tau) for r in sub]
        pi_cpu = [compute_metric_value(r, "proposal_included_cpu_pct", r_bar=r_bar, lam_tau=lam_tau) for r in sub]
        tp = [compute_metric_value(r, "throughput_adjusted_gain_pct", r_bar=r_bar, lam_tau=lam_tau) for r in sub]
        wa = [compute_metric_value(r, "wall_adjusted_gain_pct", r_bar=r_bar, lam_tau=lam_tau) for r in sub]
        out[arm] = {
            "n_seeds": len(sub),
            "arm_code": sub[0]["arm_code"],
            "knob_value": int(sub[0]["knob"]),
            "mean_hit_rate_pct": round(float(np.mean(hr)), 6),
            "mean_net_gain_pct": round(float(np.mean(ng)), 6),
            "sd_net_gain_pct": round(float(np.std(ng, ddof=1)), 6) if len(ng) >= 2 else 0.0,
            "mean_proposal_included_cpu_pct": round(float(np.mean(pi_cpu)), 6),
            "mean_throughput_adjusted_gain_pct": round(float(np.mean(tp)), 6),
            "mean_wall_adjusted_gain_pct": round(float(np.mean(wa)), 6),
            "mean_paid_calls": round(float(np.mean([r["paid"] for r in sub])), 3),
            "mean_gate_unique_keys": round(float(np.mean([r["g_uniq"] for r in sub])), 3),
            "mean_gate_requested_contexts": round(float(np.mean([r["g_ctx"] for r in sub])), 3),
            "mean_exposed_contexts": round(float(np.mean([r["exposed"] for r in sub])), 3),
            "mean_proposal_cpu_ms": round(float(np.mean([row_proposal_ms(r, "pc_ms") for r in sub])), 4),
            "mean_reentry_overhead_cpu_ms": round(float(np.mean([row_reentry_overhead_ms(r, "pc_ms") for r in sub])), 4),
            "median_cpu_ms": round(bench._median([float(r["c_ms"]) for r in sub]), 4),
            "q90_cpu_ms": round(bench._q90([float(r["c_ms"]) for r in sub]), 4),
            "median_wall_ms": round(bench._median([float(r["w_ms"]) for r in sub]), 4),
            "q90_wall_ms": round(bench._q90([float(r["w_ms"]) for r in sub]), 4),
            "median_gpu_event_ms": round(bench._median([float(r["g_ms"]) for r in sub]), 4),
            "total_overruns": int(sum(r["over_n"] for r in sub)),
            "mean_overrun_excess_ms": round(float(np.mean([r["over_ms"] for r in sub])), 4),
            "total_fallbacks": int(sum(r["fb"] for r in sub)),
            "total_ordinary_paid_while_withdrawn": int(sum(r["paid_wd"] for r in sub)),
        }
    return out


def analyze_from_raw(raw_doc: dict[str, Any], lock_doc: dict[str, Any]) -> dict[str, Any]:
    """Deterministically recalculate all J07 contrasts and verdicts from raw data."""
    cfg = lock_doc["model_policy_configs"]
    spec = lock_doc["confirm_analysis_spec"]
    err_ctl = lock_doc["effect_and_error_control"]
    s_lock = lock_doc["sample_size_lock"]
    eq_gate_cfg = spec["equal_compute_gate"]
    r_bar = float(cfg["r_bar"])
    lam_tau = float(cfg["lam_tau"])
    delta_min = float(err_ctl["delta_min_pct"])
    holm_alpha = float(err_ctl["holm_alpha"])
    safety_alpha = float(err_ctl["safety_alpha"])
    tol_med = float(eq_gate_cfg["tolerance_median"])
    tol_q90 = float(eq_gate_cfg["tolerance_q90"])

    main_entries = [e for e in lock_doc["j07_confirm_pool"]["entries"] if e["split"] == "confirm"]
    cuda_entries = [e for e in lock_doc["j07_confirm_pool"]["entries"] if e["split"] == "confirm_cuda"]

    rows = raw_doc["rows"]
    eq_cpu_rows = [r for r in rows if r["regime"] == "equal_compute_cpu"]
    eq_wall_rows = [r for r in rows if r["regime"] == "equal_wall_time_cpu"]
    cuda_rows = [r for r in rows if r["regime"] == "cuda_confirm_slice"]
    sign_rows = [r for r in rows if r["regime"] == "sign_perturbation_cpu"]

    eq_cpu_map = {(int(r["seed"]), r["arm"]): r for r in eq_cpu_rows}
    eq_wall_map = {(int(r["seed"]), r["arm"]): r for r in eq_wall_rows}
    cuda_map = {(int(r["seed"]), r["arm"]): r for r in cuda_rows}

    prim_specs = list(lock_doc["contrasts"]["primary"])
    safe_specs = list(lock_doc["contrasts"]["safety_non_inferiority"])
    sec_specs = list(lock_doc["contrasts"]["secondary"])

    # Equal-compute primary, safety, secondary across proposal-excluded vs included metrics.
    matrix_metrics = (
        "net_gain_pct",
        "hit_rate_pct",
        "net_score_j05",
        "proposal_included_cpu_pct",
        "proposal_and_reentry_cpu_pct",
        "throughput_adjusted_gain_pct",
        "proposal_key_surcharged_net_gain_pct",
    )
    eq_cpu_matrix: dict[str, Any] = {}
    for m_name in matrix_metrics:
        eq_cpu_matrix[m_name] = {
            "primary": _evaluate_contrast_family(
                prim_specs, eq_cpu_map, main_entries,
                metric_name=m_name, alpha=holm_alpha, delta_min_pct=delta_min,
                r_bar=r_bar, lam_tau=lam_tau, apply_holm=True,
            ),
            "safety": _evaluate_contrast_family(
                safe_specs, eq_cpu_map, main_entries,
                metric_name=m_name, alpha=safety_alpha, delta_min_pct=delta_min,
                r_bar=r_bar, lam_tau=lam_tau, apply_holm=False,
            ),
            "secondary": _evaluate_contrast_family(
                sec_specs, eq_cpu_map, main_entries,
                metric_name=m_name, alpha=holm_alpha, delta_min_pct=delta_min,
                r_bar=r_bar, lam_tau=lam_tau, apply_holm=True,
            ),
        }

    # Separate equal-wall-time matrix (never pooled with equal-compute).
    eq_wall_metrics = (
        "net_gain_pct",
        "proposal_included_cpu_pct",
        "wall_adjusted_gain_pct",
        "throughput_adjusted_gain_pct",
    )
    eq_wall_matrix: dict[str, Any] = {}
    for m_name in eq_wall_metrics:
        eq_wall_matrix[m_name] = {
            "primary": _evaluate_contrast_family(
                prim_specs, eq_wall_map, main_entries,
                metric_name=m_name, alpha=holm_alpha, delta_min_pct=delta_min,
                r_bar=r_bar, lam_tau=lam_tau, apply_holm=True,
            ),
            "safety": _evaluate_contrast_family(
                safe_specs, eq_wall_map, main_entries,
                metric_name=m_name, alpha=safety_alpha, delta_min_pct=delta_min,
                r_bar=r_bar, lam_tau=lam_tau, apply_holm=False,
            ),
            "secondary": _evaluate_contrast_family(
                sec_specs, eq_wall_map, main_entries,
                metric_name=m_name, alpha=holm_alpha, delta_min_pct=delta_min,
                r_bar=r_bar, lam_tau=lam_tau, apply_holm=True,
            ),
        }

    # Compute & wall vector-matching gates.
    eq_cpu_gate = check_compute_gate(eq_cpu_rows, tol_med=tol_med, tol_q90=tol_q90, ledger_key="c_ms")
    eq_wall_gate = check_compute_gate(eq_wall_rows, tol_med=tol_med, tol_q90=tol_q90, ledger_key="w_ms")

    # Separate CUDA confirmation slice (32 confirm_cuda slots).
    cuda_analysis: dict[str, Any] = {"available": bool(cuda_rows), "n_seeds": len(cuda_entries) if cuda_rows else 0}
    if cuda_rows:
        cuda_analysis["arm_summaries"] = _arm_summary_table(cuda_rows, r_bar=r_bar, lam_tau=lam_tau)
        cuda_analysis["compute_gate_gpu"] = check_compute_gate(
            cuda_rows, tol_med=bench.TOL_RELAXED, tol_q90=bench.TOL_RELAXED, ledger_key="g_ms"
        )
        cuda_analysis["compute_gate_cpu"] = check_compute_gate(
            cuda_rows, tol_med=bench.TOL_RELAXED, tol_q90=bench.TOL_RELAXED, ledger_key="c_ms"
        )
        cuda_analysis["primary_net_gain_pct"] = _evaluate_contrast_family(
            prim_specs, cuda_map, cuda_entries,
            metric_name="net_gain_pct", alpha=holm_alpha, delta_min_pct=delta_min,
            r_bar=r_bar, lam_tau=lam_tau, apply_holm=True,
        )
        cuda_analysis["primary_gpu_event_adjusted_gain_pct"] = _evaluate_contrast_family(
            prim_specs, cuda_map, cuda_entries,
            metric_name="gpu_event_adjusted_gain_pct", alpha=holm_alpha, delta_min_pct=delta_min,
            r_bar=r_bar, lam_tau=lam_tau, apply_holm=True,
        )
        cuda_analysis["safety_net_gain_pct"] = _evaluate_contrast_family(
            safe_specs, cuda_map, cuda_entries,
            metric_name="net_gain_pct", alpha=safety_alpha, delta_min_pct=delta_min,
            r_bar=r_bar, lam_tau=lam_tau, apply_holm=False,
        )

    # Proposal-cost sensitivity sweeps on equal-compute CPU matrix.
    prop_ms_sweep: list[dict[str, Any]] = []
    for lm in LAM_PROP_SWEEP:
        res_p = _evaluate_contrast_family(
            prim_specs, eq_cpu_map, main_entries,
            metric_name="proposal_included_cpu_pct", alpha=holm_alpha, delta_min_pct=delta_min,
            r_bar=r_bar, lam_tau=lam_tau, lam_ms=lm, apply_holm=True,
        )
        prop_ms_sweep.append({
            "lam_ms": lm,
            "contrasts": {
                r["name"]: {
                    "mean": r["mean"],
                    "ci95_two_sided": r["ci95_two_sided"],
                    "p_holm": r["p_holm"],
                    "holm_reject": r["holm_reject"],
                }
                for r in res_p
            },
        })
    tau_sweep: list[dict[str, Any]] = []
    for lt in LAM_TAU_SWEEP:
        res_t = _evaluate_contrast_family(
            prim_specs, eq_cpu_map, main_entries,
            metric_name="net_gain_pct", alpha=holm_alpha, delta_min_pct=delta_min,
            r_bar=r_bar, lam_tau=lt, apply_holm=True,
        )
        tau_sweep.append({
            "lam_tau": lt,
            "contrasts": {
                r["name"]: {
                    "mean": r["mean"],
                    "ci95_two_sided": r["ci95_two_sided"],
                    "p_holm": r["p_holm"],
                    "holm_reject": r["holm_reject"],
                }
                for r in res_t
            },
        })

    # Sign perturbation reduction analysis (matched on exact same seed subset).
    sign_analysis: dict[str, Any] = {"present": bool(sign_rows)}
    if sign_rows:
        sign_seeds = sorted({int(r["seed"]) for r in sign_rows})
        sign_entries = [e for e in main_entries if int(e["stream_seed"]) in set(sign_seeds)]
        pert_pairs = [
            {"name": "joint_reentry_vs_best_unary", "family": "sign_check", "arm_a": "joint_discovery_reentry", "arm_b": "best_unary", "direction": "two_sided", "strata": ["mixed", "mux", "reverse"]},
            {"name": "joint_reentry_vs_direct_reinvest", "family": "sign_check", "arm_a": "joint_discovery_reentry", "arm_b": "direct_reinvest_steps", "direction": "two_sided", "strata": ["mixed", "mux", "reverse"]},
            {"name": "joint_reentry_vs_cheap_proxy", "family": "sign_check", "arm_a": "joint_discovery_reentry", "arm_b": "cheap_proxy", "direction": "two_sided", "strata": ["mixed", "mux", "reverse"]},
            {"name": "joint_reentry_vs_direct_mlp", "family": "sign_check", "arm_a": "joint_discovery_reentry", "arm_b": "direct_mlp", "direction": "two_sided", "strata": ["mixed", "mux", "reverse"]},
        ]
        sign_analysis["n_seeds"] = len(sign_entries)
        sign_analysis["by_mode"] = {}
        orig_sub_map = {(s, a): eq_cpu_map[(s, a)] for s in sign_seeds for a in SIGN_PERT_ARMS}
        sign_analysis["by_mode"]["original_unperturbed"] = _evaluate_contrast_family(
            pert_pairs, orig_sub_map, sign_entries,
            metric_name="net_gain_pct", alpha=0.05, delta_min_pct=delta_min,
            r_bar=r_bar, lam_tau=lam_tau, apply_holm=False,
        )
        for mode in SIGN_PERT_MODES:
            m_map = {(int(r["seed"]), r["arm"]): r for r in sign_rows if r["perturb"] == mode}
            if len(m_map) == len(sign_entries) * len(SIGN_PERT_ARMS):
                sign_analysis["by_mode"][mode] = _evaluate_contrast_family(
                    pert_pairs, m_map, sign_entries,
                    metric_name="net_gain_pct", alpha=0.05, delta_min_pct=delta_min,
                    r_bar=r_bar, lam_tau=lam_tau, apply_holm=False,
                )
        # Paired difference of differences: (perturbed - original) for joint_reentry vs best_unary.
        dod: dict[str, Any] = {}
        for mode in SIGN_PERT_MODES:
            m_map = {(int(r["seed"]), r["arm"]): r for r in sign_rows if r["perturb"] == mode}
            if len(m_map) != len(sign_entries) * len(SIGN_PERT_ARMS):
                continue
            dd_vals = []
            sg: dict[str, list[float]] = {}
            for e in sign_entries:
                s = int(e["stream_seed"])
                d_orig = (
                    compute_metric_value(orig_sub_map[(s, "joint_discovery_reentry")], "net_gain_pct", r_bar=r_bar, lam_tau=lam_tau)
                    - compute_metric_value(orig_sub_map[(s, "best_unary")], "net_gain_pct", r_bar=r_bar, lam_tau=lam_tau)
                )
                d_pert = (
                    compute_metric_value(m_map[(s, "joint_discovery_reentry")], "net_gain_pct", r_bar=r_bar, lam_tau=lam_tau)
                    - compute_metric_value(m_map[(s, "best_unary")], "net_gain_pct", r_bar=r_bar, lam_tau=lam_tau)
                )
                val = d_pert - d_orig
                dd_vals.append(val)
                sg.setdefault(e["kind"], []).append(val)
            dod[mode] = paired_contrast_stats(dd_vals, "two_sided", alpha=0.05, stratum_groups=sg)
        sign_analysis["delta_of_diff_joint_vs_unary"] = dod

    # Integrity & missing/failed stream rules across ALL executed runs.
    total_runs = len(eq_cpu_rows) + len(eq_wall_rows) + len(cuda_rows) + len(sign_rows)
    eq_cpu_fb = int(sum(r["fb"] for r in eq_cpu_rows))
    eq_wall_fb = int(sum(r["fb"] for r in eq_wall_rows))
    cuda_fb = int(sum(r["fb"] for r in cuda_rows))
    sign_fb = int(sum(r["fb"] for r in sign_rows))
    total_fb = eq_cpu_fb + eq_wall_fb + cuda_fb + sign_fb
    failure_rate = float(total_fb) / max(1, total_runs)
    total_wd_paid = int(sum(r["paid_wd"] for r in rows))

    # Three-criterion honest verdict evaluation.
    prim_ng = eq_cpu_matrix["net_gain_pct"]["primary"]
    prim_pi = eq_cpu_matrix["proposal_included_cpu_pct"]["primary"]
    prim_tp = eq_cpu_matrix["throughput_adjusted_gain_pct"]["primary"]
    safe_ng = eq_cpu_matrix["net_gain_pct"]["safety"][0]
    prim_ew = eq_wall_matrix["net_gain_pct"]["primary"]
    prim_ew_wa = eq_wall_matrix["wall_adjusted_gain_pct"]["primary"]

    per_primary_verdicts: dict[str, Any] = {}
    for r_ng, r_pi, r_tp, r_ew, r_wa in zip(prim_ng, prim_pi, prim_tp, prim_ew, prim_ew_wa):
        name = r_ng["name"]
        if r_ng["holm_reject"] and r_ng["clears_delta_min_unadjusted"]:
            sup_label = "POSITIVE_CLEAR_MEI"
        elif r_ng["holm_reject"]:
            sup_label = "POSITIVE_BELOW_MEI"
        elif r_ng["mean"] < 0.0 and r_ng["ci95_two_sided"][1] < 0.0:
            sup_label = "NEGATIVE"
        else:
            sup_label = "AMBIGUOUS"
        per_primary_verdicts[name] = {
            "superiority_equal_compute_prop_excl": sup_label,
            "mean_prop_excl_pct": r_ng["mean"],
            "ci95_prop_excl_pct": r_ng["ci95_two_sided"],
            "p_holm_prop_excl": r_ng["p_holm"],
            "mean_prop_incl_cpu_pct": r_pi["mean"],
            "p_holm_prop_incl_cpu": r_pi["p_holm"],
            "mean_throughput_adj_pct": r_tp["mean"],
            "p_holm_throughput_adj": r_tp["p_holm"],
            "mean_equal_wall_net_gain_pct": r_ew["mean"],
            "p_holm_equal_wall_net_gain": r_ew["p_holm"],
            "mean_wall_adj_pct": r_wa["mean"],
            "p_holm_wall_adj": r_wa["p_holm"],
        }

    all_primary_holm = all(r["holm_reject"] for r in prim_ng)
    all_primary_mei = all(r["holm_reject"] and r["clears_delta_min_unadjusted"] for r in prim_ng)
    all_primary_prop_incl = all(r["holm_reject"] for r in prim_pi)
    all_primary_throughput = all(r["holm_reject"] for r in prim_tp)
    all_primary_eq_wall = all(r["holm_reject"] for r in prim_ew_wa)
    any_primary_neg = any(r["mean"] < 0.0 and r["ci95_two_sided"][1] < 0.0 for r in prim_ng)

    if all_primary_mei:
        superiority_verdict = "PASS_SUPERIOR_MEI"
    elif all_primary_holm:
        superiority_verdict = "PARTIAL_BELOW_MEI"
    elif any_primary_neg:
        superiority_verdict = "NEGATIVE"
    else:
        superiority_verdict = "AMBIGUOUS"

    safety_verdict = (
        "PASS"
        if (safe_ng["non_inferior_pass"] and total_wd_paid == 0 and failure_rate <= FAILURE_RATE_LIMIT)
        else "FAIL"
    )
    if all_primary_prop_incl and all_primary_throughput and all_primary_eq_wall:
        net_cost_verdict = "PASS"
    elif any(r["mean"] < 0.0 and r["ci95_two_sided"][1] < 0.0 for r in prim_tp):
        net_cost_verdict = "NEGATIVE"
    else:
        net_cost_verdict = "AMBIGUOUS"

    design_status = str(s_lock["design_status"])
    promotion_allowed_lock = bool(s_lock["promotion_allowed"])
    efficiency_verdict = (
        "evaluated" if eq_cpu_gate["all_matched"] else "canceled_cost_curve_only"
    )
    promote_default = bool(
        promotion_allowed_lock
        and design_status == "powered_confirmatory"
        and eq_cpu_gate["all_matched"]
        and superiority_verdict == "PASS_SUPERIOR_MEI"
        and safety_verdict == "PASS"
        and net_cost_verdict == "PASS"
    )

    if superiority_verdict == "NEGATIVE" or net_cost_verdict == "NEGATIVE" or safety_verdict == "FAIL":
        node_verdict_class = "NEGATIVE_RESULT"
    else:
        node_verdict_class = "NUMERICALLY_CHECKED"

    return {
        "schema": "clipr-j07-contrasts/1",
        "node": "J07",
        "default_policy": "direct/mlp",
        "default_policy_modified": False,
        "research_only": True,
        "design_status": design_status,
        "promotion_allowed_by_lock": promotion_allowed_lock,
        "promote_default": promote_default,
        "default_policy_decision": "keep_direct_mlp" if not promote_default else "eligible_for_j08_review",
        "recommended_node_verdict_class": node_verdict_class,
        "locked_parameters": {
            "r_bar": r_bar,
            "lam_tau": lam_tau,
            "lam_ms": LAM_MS,
            "delta_min_pct": delta_min,
            "non_inferiority_margin_pct": float(err_ctl["non_inferiority_margin_pct"]),
            "holm_alpha": holm_alpha,
            "safety_alpha": safety_alpha,
            "equal_wall_time_deadline_ms": float(cfg["equal_wall_time_deadline_ms"]),
            "calibrated_knobs": dict(cfg["calibrated_knobs"]),
        },
        "locked_code_discrepancies": [
            (
                "lock.json model_policy_configs.bundle_m records 1 from the J06 tuning sweep, "
                "whereas locked studies/joint/bench.py (_joint_screen_and_test) hardcodes m=2 "
                "and discards bundle_bonus before cross-fitting (no effect on hits or paid_calls; "
                "screening time matches J06 pilot execution verbatim)."
            ),
            (
                "locked studies/joint/bench.py logs equal-wall-time overruns (overrun_count, "
                "overrun_excess_ms, deadline_overrun phase) without aborting block updates; "
                "both raw equal-wall-time results and overrun metrics are reported separately "
                "from equal-compute."
            ),
        ],
        "integrity": {
            "total_runs": total_runs,
            "equal_compute_cpu_runs": len(eq_cpu_rows),
            "equal_wall_time_cpu_runs": len(eq_wall_rows),
            "cuda_confirm_runs": len(cuda_rows),
            "sign_perturbation_runs": len(sign_rows),
            "total_fallbacks": total_fb,
            "fallbacks_by_regime": {
                "equal_compute_cpu": eq_cpu_fb,
                "equal_wall_time_cpu": eq_wall_fb,
                "cuda_confirm_slice": cuda_fb,
                "sign_perturbation_cpu": sign_fb,
            },
            "failure_rate": round(failure_rate, 8),
            "failure_rate_limit": FAILURE_RATE_LIMIT,
            "missing_rule_pass": bool(failure_rate <= FAILURE_RATE_LIMIT),
            "total_ordinary_paid_while_withdrawn": total_wd_paid,
        },
        "equal_compute_gate_cpu": eq_cpu_gate,
        "equal_wall_time_gate_cpu": eq_wall_gate,
        "efficiency_verdict": efficiency_verdict,
        "verdicts": {
            "superiority": superiority_verdict,
            "safety": safety_verdict,
            "net_cost": net_cost_verdict,
            "per_primary_contrast": per_primary_verdicts,
            "all_primary_holm_prop_excl": bool(all_primary_holm),
            "all_primary_mei_prop_excl": bool(all_primary_mei),
            "all_primary_holm_prop_incl_cpu": bool(all_primary_prop_incl),
            "all_primary_holm_throughput_adj": bool(all_primary_throughput),
            "all_primary_holm_equal_wall_adj": bool(all_primary_eq_wall),
        },
        "arm_summaries": {
            "equal_compute_cpu": _arm_summary_table(eq_cpu_rows, r_bar=r_bar, lam_tau=lam_tau),
            "equal_wall_time_cpu": _arm_summary_table(eq_wall_rows, r_bar=r_bar, lam_tau=lam_tau),
        },
        "equal_compute_cpu_matrix": eq_cpu_matrix,
        "equal_wall_time_cpu_matrix": eq_wall_matrix,
        "proposal_cost_sensitivity": {
            "lam_ms_sweep": prop_ms_sweep,
            "lam_tau_sweep": tau_sweep,
        },
        "sign_perturbation": sign_analysis,
        "cuda_confirm_slice": cuda_analysis,
    }


def _select_sign_pert_entries(main_entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    counts = {"mixed": 0, "mux": 0, "reverse": 0}
    for e in main_entries:
        k = e["kind"]
        if counts.get(k, 0) < SIGN_PERT_PER_STRATUM:
            selected.append(e)
            counts[k] += 1
    return selected


def _build_evidence(
    out_dir: Path,
    *,
    lock_path: Path,
    device_mode: str,
    cuda_blocks: int,
    skip_sign_perturbation: bool,
) -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[2]
    lock_info = load_and_verify_lock(lock_path, repo_root)
    lock_doc = lock_info["lock_doc"]
    cfg = lock_doc["model_policy_configs"]
    knobs = {k: int(v) for k, v in cfg["calibrated_knobs"].items()}
    blocks = int(cfg["blocks"])
    deadline_ms = float(cfg["equal_wall_time_deadline_ms"])
    pool_entries = lock_doc["j07_confirm_pool"]["entries"]
    main_entries = [e for e in pool_entries if e["split"] == "confirm"]
    cuda_entries = [e for e in pool_entries if e["split"] == "confirm_cuda"]

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    # Warm up CPU torch kernels on a synthetic dummy tensor (zero J07 seed peeking).
    dummy = torch.zeros((1, 1, 2, 3), dtype=torch.float32)
    _ = dummy.sum().item()
    bench.run_arm_stream("direct_mlp", 11061001, "mixed", knob=2, blocks=2, device="cpu", instrumented=False)

    # 1. Locked equal-compute CPU confirmation matrix (128 x 15, instrumented).
    t_eq0 = time.perf_counter()
    for e in main_entries:
        s = int(e["stream_seed"])
        k = e["kind"]
        for arm in bench.ARM_NAMES:
            res = bench.run_arm_stream(
                arm, s, k, knob=knobs[arm], blocks=blocks, device="cpu", instrumented=True
            )
            raw_rows.append(
                extract_raw_row(res, regime="equal_compute_cpu", entry_id=e["id"], split=e["split"])
            )
    t_eq_s = round(time.perf_counter() - t_eq0, 3)

    # 2. Separate locked equal-wall-time CPU confirmation matrix (128 x 15, deadline=108.85 ms).
    t_ew0 = time.perf_counter()
    for e in main_entries:
        s = int(e["stream_seed"])
        k = e["kind"]
        for arm in bench.ARM_NAMES:
            res = bench.run_arm_stream(
                arm, s, k, knob=knobs[arm], blocks=blocks, device="cpu",
                deadline_ms=deadline_ms, instrumented=True,
            )
            raw_rows.append(
                extract_raw_row(res, regime="equal_wall_time_cpu", entry_id=e["id"], split=e["split"])
            )
    t_ew_s = round(time.perf_counter() - t_ew0, 3)

    # 3. Deterministic sign perturbation checks on balanced confirm subset (24 x 5 x 2).
    t_sp0 = time.perf_counter()
    if not skip_sign_perturbation:
        sign_entries = _select_sign_pert_entries(main_entries)
        for mode in SIGN_PERT_MODES:
            for e in sign_entries:
                s = int(e["stream_seed"])
                k = e["kind"]
                for arm in SIGN_PERT_ARMS:
                    res = run_sign_perturbed_stream(
                        arm, s, k, knob=knobs[arm], perturb_mode=mode, blocks=blocks
                    )
                    raw_rows.append(
                        extract_raw_row(
                            res, regime="sign_perturbation_cpu", entry_id=e["id"],
                            split=e["split"], perturb_mode=mode,
                        )
                    )
    t_sp_s = round(time.perf_counter() - t_sp0, 3)

    # 4. Separate CUDA confirmation slice (32 confirm_cuda slots x 15 arms).
    t_cu0 = time.perf_counter()
    cuda_device_name = "skipped"
    cuda_overhead: dict[str, float] = {}
    if device_mode in ("cuda", "both"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = str(cfg["cublas_workspace_config_for_cuda"])
        cuda_device_name = torch.cuda.get_device_name(0)
        # Warm up CUDA context on non-J07 seed.
        bench.run_arm_stream(
            "direct_mlp", 11061001, "mixed", knob=4, blocks=2, device="cuda:0", instrumented=False
        )
        cuda_overhead = calibrate_overhead("cuda:0", reps=50, warm=10)
        for e in cuda_entries:
            s = int(e["stream_seed"])
            k = e["kind"]
            for arm in bench.ARM_NAMES:
                res = bench.run_arm_stream(
                    arm, s, k, knob=knobs[arm], blocks=cuda_blocks, device="cuda:0", instrumented=True
                )
                raw_rows.append(
                    extract_raw_row(res, regime="cuda_confirm_slice", entry_id=e["id"], split=e["split"])
                )
    t_cu_s = round(time.perf_counter() - t_cu0, 3)
    cpu_overhead = calibrate_overhead("cpu", reps=10, warm=2)
    total_runtime_s = round(time.perf_counter() - t0, 3)

    raw_doc = {
        "schema": "clipr-j07-raw/1",
        "node": "J07",
        "lock_sha256": lock_info["lock_sha256"],
        "confirm_analysis_spec_sha256": lock_info["confirm_analysis_spec_sha256"],
        "phase_names": list(bench.PHASE_NAMES),
        "proposal_phases": list(PROPOSAL_PHASES),
        "reentry_overhead_phases": list(REENTRY_OVERHEAD_PHASES),
        "cuda_device_name": cuda_device_name,
        "cuda_blocks": int(cuda_blocks) if device_mode in ("cuda", "both") else 0,
        "rows": raw_rows,
    }
    raw_json_bytes = _canonical_json_bytes(raw_doc)
    raw_xz_bytes = lzma.compress(raw_json_bytes, format=lzma.FORMAT_XZ, preset=9)
    if len(raw_xz_bytes) > RAW_XZ_MAX_BYTES:
        raise RuntimeError(f"raw.xz exceeds 5 MiB cap: {len(raw_xz_bytes)}")

    raw_xz_path = out_dir / "raw.xz"
    raw_xz_path.write_bytes(raw_xz_bytes)

    contrasts = analyze_from_raw(raw_doc, lock_doc)
    contrasts["provenance"] = {
        "lock_path": str(lock_path.relative_to(repo_root)) if lock_path.is_relative_to(repo_root) else str(lock_path),
        "lock_sha256": lock_info["lock_sha256"],
        "confirm_analysis_spec_sha256": lock_info["confirm_analysis_spec_sha256"],
        "disjoint_seed_audit_ok": bool(lock_info["disjoint_audit"]["ok"]),
        "raw_xz_sha256": _sha256_bytes(raw_xz_bytes),
        "raw_json_sha256": _sha256_bytes(raw_json_bytes),
        "raw_xz_bytes": len(raw_xz_bytes),
        "raw_json_bytes": len(raw_json_bytes),
        "n_raw_rows": len(raw_rows),
        "device_mode": device_mode,
        "cuda_device_name": cuda_device_name,
        "cuda_blocks": int(cuda_blocks) if device_mode in ("cuda", "both") else 0,
        "runtime_seconds": {
            "total": total_runtime_s,
            "equal_compute_cpu": t_eq_s,
            "equal_wall_time_cpu": t_ew_s,
            "sign_perturbation_cpu": t_sp_s,
            "cuda_confirm_slice": t_cu_s,
        },
        "meter_overhead_cpu": cpu_overhead,
        "meter_overhead_cuda": cuda_overhead,
        "confirm_py_sha256": _sha256_file(Path(__file__).resolve()),
    }
    contrasts_path = out_dir / "contrasts.json"
    contrasts_path.write_text(
        json.dumps(contrasts, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {
        "raw_xz_bytes": len(raw_xz_bytes),
        "contrasts_bytes": contrasts_path.stat().st_size,
        "runtime_seconds": total_runtime_s,
        "verdicts": contrasts["verdicts"],
        "efficiency_verdict": contrasts["efficiency_verdict"],
        "promote_default": contrasts["promote_default"],
    }


def recount_and_verify(out_dir: Path, lock_path: Path) -> dict[str, Any]:
    """Independently verify raw.xz integrity and recalculate contrasts.json verbatim."""
    repo_root = Path(__file__).resolve().parents[2]
    lock_info = load_and_verify_lock(lock_path, repo_root)
    raw_xz_bytes = (out_dir / "raw.xz").read_bytes()
    raw_json_bytes = lzma.decompress(raw_xz_bytes)
    raw_doc = json.loads(raw_json_bytes.decode("utf-8"))
    stored = json.loads((out_dir / "contrasts.json").read_text(encoding="utf-8"))

    prov = stored["provenance"]
    if _sha256_bytes(raw_xz_bytes) != prov["raw_xz_sha256"]:
        raise ValueError("raw.xz SHA-256 mismatch")
    if _sha256_bytes(raw_json_bytes) != prov["raw_json_sha256"]:
        raise ValueError("decompressed raw JSON SHA-256 mismatch")
    if raw_doc["lock_sha256"] != lock_info["lock_sha256"]:
        raise ValueError("raw.xz lock_sha256 mismatch")

    recalc = analyze_from_raw(raw_doc, lock_info["lock_doc"])
    stored_body = {k: v for k, v in stored.items() if k != "provenance"}
    if _canonical_json_bytes(recalc) != _canonical_json_bytes(stored_body):
        raise ValueError("recalculated contrasts do not match stored contrasts.json")
    return {"ok": True, "n_raw_rows": len(raw_doc["rows"]), "verdicts": recalc["verdicts"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="J07 locked independent confirmation analyzer")
    parser.add_argument("--build-evidence", type=Path, default=None)
    parser.add_argument("--recount-only", type=Path, default=None)
    parser.add_argument("--lock", type=Path, default=Path(LOCK_REL_PATH))
    parser.add_argument("--device", choices=("cpu", "cuda", "both"), default="both")
    parser.add_argument("--cuda-blocks", type=int, default=12)
    parser.add_argument("--skip-sign-perturbation", action="store_true")
    args = parser.parse_args(argv)

    if args.recount_only is not None:
        summary = recount_and_verify(args.recount_only, args.lock)
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    if args.build_evidence is None:
        parser.error("specify --build-evidence DIR or --recount-only DIR")
    summary = _build_evidence(
        args.build_evidence,
        lock_path=args.lock,
        device_mode=args.device,
        cuda_blocks=args.cuda_blocks,
        skip_sign_perturbation=args.skip_sign_perturbation,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
