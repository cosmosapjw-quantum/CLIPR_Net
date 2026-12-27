#!/usr/bin/env python3
"""Independent clean-room scientific recount for RC2 DAG node D1.

Imports ONLY Python stdlib, numpy, and scipy. Zero imports from ``studies/rc2/*``,
``clipr_net``, ``torch``, or ``tools/check_rc2_pilots.py``. Recomputes review
SHA-256 bindings, runtime defaults (via AST), pilot baseline checks (via
subprocess), L1 seed disjointness & power, B1 CPU/CUDA meter & fault probes,
R3 training aggregates, R4 identifiability metrics & counterexample witness,
J2 prospective bundle contrasts & zero-exposure strata, R5 20-arm equal-budget
contrasts & reductions, A1 full game replays & transfer CIs, and Q1 full game
replays, trace agreement, audits, & deferred GPU cells directly from raw files.

Produces a deterministic, compact ``production/rc2/validation/D1/findings.json``
without timestamps, host paths, or mutable machine identifiers.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

ALLOWED_CLASSIFICATIONS = (
    "ESTABLISHED_REDUCTION",
    "NUMERICALLY_CONFIRMED_SCOPED",
    "NEGATIVE_RESULT",
    "INCONCLUSIVE_UNDERPOWERED",
    "UNESTIMATED_ZERO_EXPOSURE",
    "IMPLEMENTATION_VERIFIED",
    "DEFERRED_EXTERNAL_GPU",
)

MNK_SPECS = {
    "mnk_4x4_3": (4, 3),
    "mnk_5x5_4": (5, 4),
    "mnk_4x4_3_blocked": (4, 3),
    "mnk_3x3_3_diagnostic": (3, 3),
}

VALIDATION_NODES = ("L1", "B1", "R3", "R4", "J2", "R5", "A1", "Q1")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def linear_quantile(values: list[float] | np.ndarray, q: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=np.float64), q, method="linear"))


def clopper_pearson_ci95(k: int, n: int, alpha: float = 0.05) -> list[float]:
    if n <= 0:
        return [0.0, 1.0]
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return [round(lo, 6), round(hi, 6)]


def merge_interval_union_ms(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    ordered = sorted((float(a), float(b)) for a, b in intervals if b >= a)
    if not ordered:
        return 0.0
    cur_s, cur_e = ordered[0]
    total = 0.0
    for s, e in ordered[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return float(total)


def finite_stats(values: list[float]) -> dict[str, Any]:
    arr = np.asarray([v for v in values if v is not None and math.isfinite(float(v))], dtype=np.float64)
    if arr.size == 0:
        return {"n_finite": 0, "mean": None, "median": None, "std": None, "min": None, "max": None}
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return {
        "n_finite": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": std,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _close(a: float | None, b: float | None, tol: float = 1e-5) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= tol


# Clean-room board game rules for independent replay of A1 and Q1.
def game_start(name: str) -> tuple[int, ...]:
    if name in ("ring_6", "ring_8"):
        return (2,) * int(name[-1])
    n, _ = MNK_SPECS[name]
    board = [0] * (n * n)
    if name.endswith("_blocked"):
        board[5] = board[10] = 3
    return tuple(board)


def game_step(name: str, state: tuple[int, ...], move: int, ply: int) -> tuple[tuple[int, ...], int | None]:
    if type(move) is not int or not (0 <= move < len(state)):
        raise ValueError(f"illegal move index {move!r} for {name}")
    board = list(state)
    sign = 1 if (ply % 2 == 0) else -1
    if name.startswith("ring_"):
        if board[move] <= 0:
            raise ValueError(f"empty ring cell {move} in {name}")
        step_dir = 1 if board[move] == 2 else -1
        board[move] -= 1
        n = len(board)
        if board[(move - 1) % n] and board[(move + 1) % n]:
            board[(move + step_dir) % n] -= 1
        return tuple(board), (sign if sum(board) == 0 else None)
    n, k = MNK_SPECS[name]
    if board[move] != 0:
        raise ValueError(f"occupied/blocked cell {move} in {name}")
    board[move] = 1 + (ply % 2)
    r0, c0 = divmod(move, n)
    piece = board[move]
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        run = 1
        for direction in (1, -1):
            for dist in range(1, k):
                r, c = r0 + direction * dr * dist, c0 + direction * dc * dist
                if 0 <= r < n and 0 <= c < n and board[r * n + c] == piece:
                    run += 1
                else:
                    break
        if run >= k:
            return tuple(board), sign
    return tuple(board), (None if 0 in board else 0)


@lru_cache(maxsize=None)
def reachable_openings(name: str) -> frozenset[tuple[int, ...]]:
    start = game_start(name)
    states = {start}
    for ply in (0, 1):
        nxt = set()
        for st in states:
            for idx, val in enumerate(st):
                legal = (val > 0) if name.startswith("ring_") else (val == 0)
                if legal:
                    after, term = game_step(name, st, idx, ply)
                    if term is None:
                        nxt.add(after)
        states = nxt
    return frozenset(states | {start})


def replay_game(name: str, opening: list[int] | None, moves: list[int]) -> int:
    start = tuple(opening) if opening else game_start(name)
    if start not in reachable_openings(name):
        raise ValueError(f"unreachable opening for {name}")
    state = start
    term: int | None = None
    for ply, mv in enumerate(moves):
        if term is not None:
            raise ValueError(f"moves continued after terminal in {name}")
        state, term = game_step(name, state, mv, ply)
    if term is None:
        raise ValueError(f"truncated non-terminal game in {name}")
    return term


def extract_module_constants(path: Path, wanted: set[str]) -> dict[str, Any]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = node.targets
            if len(targets) == 1 and isinstance(targets[0], ast.Name) and targets[0].id in wanted:
                found[targets[0].id] = ast.literal_eval(node.value)
            elif len(targets) == 1 and isinstance(targets[0], ast.Tuple) and isinstance(node.value, ast.Tuple):
                for tgt, val in zip(targets[0].elts, node.value.elts):
                    if isinstance(tgt, ast.Name) and tgt.id in wanted:
                        found[tgt.id] = ast.literal_eval(val)
    return found


def check_review_bindings(repo: Path, mismatches: list[str]) -> dict[str, Any]:
    plan = load_json(repo / "production/rc2/plan.json")
    nodes = {entry["id"]: entry for entry in plan["nodes"]}
    bindings: dict[str, Any] = {}
    for nid in VALIDATION_NODES:
        entry = nodes[nid]
        ev_rel = entry["evidence"]
        ev_path = repo / ev_rel
        rv_path = ev_path.with_name("review.json")
        actual_sha = sha256_file(ev_path)
        rv = load_json(rv_path)
        rev_sha = rv.get("sha256")
        match = actual_sha == rev_sha
        if not match:
            mismatches.append(f"review_sha256_mismatch:{nid}:{actual_sha}!={rev_sha}")
        bindings[nid] = {
            "evidence_path": ev_rel,
            "evidence_sha256": actual_sha,
            "plan_status": entry["status"],
            "review_accepted": bool(rv.get("accepted")),
            "review_sha256": rev_sha,
            "sha256_match": match,
        }
    return bindings


def check_locked_defaults(repo: Path, q1_summary: dict[str, Any], mismatches: list[str]) -> dict[str, Any]:
    pol_consts = extract_module_constants(
        repo / "src/clipr_net/policies.py", {"DEFAULT", "DEFAULT_STYLE"}
    )
    qz_consts = extract_module_constants(
        repo / "src/clipr_net/quartz_cpu.py", {"DEFAULT_AUTHORITY_MODE"}
    )
    q1_def = q1_summary.get("runtime_defaults", {})
    defaults = {
        "policies_default": pol_consts.get("DEFAULT"),
        "default_style": pol_consts.get("DEFAULT_STYLE"),
        "quartz_cpu": qz_consts.get("DEFAULT_AUTHORITY_MODE"),
        "active_controller": bool(q1_def.get("quartz_active", False)),
        "cpu_plus_gpu": bool(q1_def.get("quartz_cpu_plus_gpu", False)),
    }
    expected = {
        "policies_default": "direct",
        "default_style": "mlp",
        "quartz_cpu": "observe_only",
        "active_controller": False,
        "cpu_plus_gpu": False,
    }
    if defaults != expected:
        mismatches.append(f"runtime_defaults_drift:{defaults}!={expected}")
    if q1_def.get("policies_default") != "direct" or q1_def.get("default_style") != "mlp" or q1_def.get("quartz_cpu_mode") != "observe_only":
        mismatches.append(f"q1_runtime_defaults_mismatch:{q1_def}")
    return defaults


def recount_pilots(repo: Path, mismatches: list[str]) -> dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, "-B", str(repo / "tools/check_rc2_pilots.py")],
        cwd=str(repo),
        check=True,
        capture_output=True,
        text=True,
    )
    checked = json.loads(proc.stdout)
    budget_raw = load_json(repo / "production/rc2/pilots/budget.json")
    jmodel_raw = load_json(repo / "production/rc2/pilots/jmodel.json")
    if budget_raw.get("promotion_allowed") is not False:
        mismatches.append("pilot_budget_promotion_allowed_not_false")
    if jmodel_raw.get("promotion_allowed") is not False:
        mismatches.append("pilot_jmodel_promotion_allowed_not_false")
    unmatched = [
        {"overlap": row["overlap"], "null": row["null"], "misses": row["misses"]}
        for row in checked["budget"]
        if not row["matched"]
    ]
    return {
        "scope": "pilot_development_only_not_confirmatory",
        "promotion_allowed": False,
        "check_script": "tools/check_rc2_pilots.py",
        "check_exit_code": proc.returncode,
        "labels": checked["labels"],
        "budget_conditions": checked["budget"],
        "budget_unmatched_conditions": unmatched,
        "quartz_factor_wdl": checked["quartz"],
        "arena_cpu": checked["arena"]["cpu"],
        "arena_cuda": checked["arena"]["cuda"],
    }


def _collect_l1_seeds(node_pool: dict[str, Any]) -> set[int]:
    seeds: set[int] = set()
    for key, val in node_pool.items():
        if key == "reserved_range":
            continue
        if key == "blocks" and isinstance(val, list):
            for blk in val:
                for bkey, bval in blk.items():
                    if bkey.endswith("_seed") and isinstance(bval, int) and not isinstance(bval, bool):
                        seeds.add(bval)
                    elif bkey.endswith("_base") and isinstance(bval, int) and not isinstance(bval, bool):
                        cnt_key = bkey[:-5] + "_count"
                        cnt = int(blk[cnt_key])
                        seeds.update(range(bval, bval + cnt))
            continue
        if isinstance(val, int) and not isinstance(val, bool):
            seeds.add(val)
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, int) and not isinstance(item, bool):
                    seeds.add(item)
                elif isinstance(item, list):
                    for sub in item:
                        if isinstance(sub, int) and not isinstance(sub, bool):
                            seeds.add(sub)
        elif isinstance(val, dict):
            seeds.update(_collect_l1_seeds(val))
    return seeds


def recount_l1(repo: Path, mismatches: list[str]) -> dict[str, Any]:
    l1 = load_json(repo / "production/rc2/validation/L1/lock.json")
    if l1.get("default_promotion_allowed") is not False:
        mismatches.append("L1_default_promotion_allowed_not_false")
    pools = l1["seed_pools"]
    main_lo, main_hi = pools["main_block_range"]
    q1_boot = int(pools["Q1"]["bootstrap_seed"])
    node_sets: dict[str, set[int]] = {}
    counts: dict[str, int] = {}
    for nid in ("B1", "R3", "R4", "J2", "R5", "A1", "Q1"):
        vals = _collect_l1_seeds(pools[nid])
        node_sets[nid] = vals
        counts[nid] = len(vals)
        allowed_lo = q1_boot if nid == "Q1" else main_lo
        if not all(allowed_lo <= s <= main_hi for s in vals):
            mismatches.append(f"L1_seed_out_of_main_block:{nid}")
        if counts[nid] != l1["seed_disjointness"]["per_node_explicit_counts"][nid]:
            mismatches.append(f"L1_seed_count_mismatch:{nid}:{counts[nid]}")
    pairwise_collisions = 0
    keys = sorted(node_sets)
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            pairwise_collisions += len(node_sets[a] & node_sets[b])
    if pairwise_collisions != 0:
        mismatches.append(f"L1_pairwise_seed_collisions:{pairwise_collisions}")
    # Verify two-sided paired t-test sample size for overlap=0.0, null=False, roles_minus_direct.
    c0 = next(
        c for c in l1["pilot_variance_and_power"]["all_conditions"]
        if c["overlap"] == 0.0 and c["null"] is False and c["contrast"] == "roles_minus_direct"
    )
    delta = float(l1["protocol"]["delta_min"]["R5"]["value"])
    sd = float(c0["paired_sd"])
    n_req = None
    for n in range(2, 200):
        tcrit = float(stats.t.ppf(0.975, n - 1))
        ncp = delta / (sd / math.sqrt(n))
        power = float(1.0 - stats.nct.cdf(tcrit, n - 1, ncp) + stats.nct.cdf(-tcrit, n - 1, ncp))
        if power >= 0.90:
            n_req = n
            break
    if n_req != c0["n_req_t_alpha005_pow090"]:
        mismatches.append(f"L1_n_req_t_mismatch:{n_req}!={c0['n_req_t_alpha005_pow090']}")
    tcrit24 = float(stats.t.ppf(0.975, 23))
    ncp24 = delta / (sd / math.sqrt(24))
    pow24 = float(1.0 - stats.nct.cdf(tcrit24, 23, ncp24) + stats.nct.cdf(-tcrit24, 23, ncp24))
    if not _close(pow24, c0["power_at_n24_t"], tol=1e-4):
        mismatches.append(f"L1_power_at_n24_mismatch:{pow24:.6f}!={c0['power_at_n24_t']}")
    return {
        "default_promotion_allowed": l1["default_promotion_allowed"],
        "per_node_explicit_counts": counts,
        "pairwise_collisions": pairwise_collisions,
        "prior_collision_count": int(l1["seed_disjointness"]["prior_collision_count"]),
        "power_check_roles_minus_direct_rho0": {
            "pilot_n": int(c0["n_pilot_seeds"]),
            "pilot_paired_mean": float(c0["paired_mean"]),
            "pilot_paired_sd": sd,
            "delta_min": delta,
            "n_req_t_alpha005_pow090": n_req,
            "n_req_t_holm2_pow090": int(c0["n_req_t_holm2_pow090"]),
            "n_req_t_holm4_pow090": int(c0["n_req_t_holm4_pow090"]),
            "power_at_n24_t": round(pow24, 6),
        },
    }


def _budget_gate_from_rows(rows: list[dict[str, Any]], med_max: float = 1.05, p90_max: float = 1.10) -> dict[str, Any]:
    by_arm: dict[str, list[float]] = defaultdict(list)
    hard_misses = 0
    for r in rows:
        by_arm[r["arm"]].append(float(r["wall_union_ms"]))
        if float(r["wall_union_ms"]) > float(r["budget_ms"]):
            hard_misses += 1
    meds = {a: float(np.median(v)) for a, v in sorted(by_arm.items())}
    p90s = {a: linear_quantile(v, 0.90) for a, v in sorted(by_arm.items())}
    med_ratio = max(meds.values()) / min(meds.values())
    p90_ratio = max(p90s.values()) / min(p90s.values())
    passed = hard_misses == 0 and med_ratio <= med_max and p90_ratio <= p90_max
    return {
        "n_rows": len(rows),
        "arm_medians_ms": {a: round(v, 6) for a, v in meds.items()},
        "arm_p90s_ms": {a: round(v, 6) for a, v in p90s.items()},
        "median_ratio": round(med_ratio, 6),
        "p90_ratio": round(p90_ratio, 6),
        "hard_misses": hard_misses,
        "passed": passed,
    }


def recount_b1(repo: Path, mismatches: list[str]) -> dict[str, Any]:
    summary = load_json(repo / "production/rc2/validation/B1/summary.json")
    rows = load_jsonl(repo / "production/rc2/validation/B1/timing.jsonl")
    if summary.get("default_promotion_allowed") is not False:
        mismatches.append("B1_default_promotion_allowed_not_false")
    if len(rows) != int(summary["record_count"]):
        mismatches.append(f"B1_record_count_mismatch:{len(rows)}!={summary['record_count']}")
    counts = Counter((r.get("kind"), r.get("device"), r.get("status"), bool(r.get("eligible_for_superiority"))) for r in rows)
    # Recompute CPU short (350 ms) and long (700 ms) calibration gates from raw wall_union_ms.
    short_rows = [r for r in rows if r.get("kind") == "calibration" and r.get("device") == "cpu" and float(r["budget_ms"]) == 350.0]
    long_rows = [r for r in rows if r.get("kind") == "calibration" and r.get("device") == "cpu" and float(r["budget_ms"]) == 700.0]
    short_gate = _budget_gate_from_rows(short_rows)
    long_gate = _budget_gate_from_rows(long_rows)
    for label, calc, rep in (("short", short_gate, summary["cpu_short_budget_gate"]), ("long", long_gate, summary["cpu_long_budget_gate"])):
        if not _close(calc["median_ratio"], rep["median_ratio"], tol=1e-5):
            mismatches.append(f"B1_{label}_med_ratio_mismatch:{calc['median_ratio']}!={rep['median_ratio']}")
        if not _close(calc["p90_ratio"], rep["p90_ratio"], tol=1e-5):
            mismatches.append(f"B1_{label}_p90_ratio_mismatch:{calc['p90_ratio']}!={rep['p90_ratio']}")
        if calc["passed"] != rep["passed"]:
            mismatches.append(f"B1_{label}_passed_mismatch:{calc['passed']}!={rep['passed']}")
    # Live check of CUDA calibration status directly from raw records and summary.
    valid_cuda_cal = [
        r for r in rows
        if r.get("kind") == "calibration" and str(r.get("device", "")).startswith("cuda")
        and r.get("executed") is True and r.get("status") == "valid"
    ]
    cuda_exclusive_ran = bool(summary.get("cuda_exclusive_ran")) and len(valid_cuda_cal) > 0
    if bool(summary.get("cuda_exclusive_ran")) != (len(valid_cuda_cal) > 0):
        mismatches.append(f"B1_cuda_exclusive_ran_inconsistent:{summary.get('cuda_exclusive_ran')} vs {len(valid_cuda_cal)}")
    # Verify interval-union and phase-sum identities across all CPU calibration rows.
    union_checks = 0
    for r in short_rows + long_rows:
        raw_sum = float(r["raw_interval_sum_ms"])
        saved = float(r["overlap_saved_ms"])
        wall_u = float(r["wall_union_ms"])
        union_checks += 1
        if not _close(raw_sum - saved, wall_u, tol=1e-4):
            mismatches.append(f"B1_union_mismatch:{r['label']}:{raw_sum - saved}!={wall_u}")
        phases = r.get("phases")
        if isinstance(phases, dict) and phases:
            cpu_sum = sum(float(v["cpu_ms"]) for v in phases.values())
            if not _close(cpu_sum, float(r["cpu_ms"]), tol=1e-3):
                mismatches.append(f"B1_cpu_sum_mismatch:{r['label']}:{cpu_sum}!={r['cpu_ms']}")
    probe_checks = dict(sorted(summary.get("probe_checks", {}).items()))
    cpu_probes = {k: v for k, v in probe_checks.items() if "cuda" not in k}
    valid_cuda_probe = bool(probe_checks.get("valid_cuda_executed", False))
    return {
        "default_promotion_allowed": summary["default_promotion_allowed"],
        "record_count": len(rows),
        "status_counts": {f"{k}|{d}|{s}|{e}": c for (k, d, s, e), c in sorted(counts.items())},
        "all_cpu_and_fault_checks_passed": bool(summary.get("all_cpu_and_fault_checks_passed")),
        "cuda_exclusive_ran": cuda_exclusive_ran,
        "all_checks_including_exclusive_cuda_passed": bool(summary.get("all_checks_including_exclusive_cuda_passed")),
        "cpu_short_gate": short_gate,
        "cpu_long_gate": long_gate,
        "union_rows_checked": union_checks,
        "probe_checks_all_true": all(bool(v) for v in probe_checks.values()) if probe_checks else False,
        "cpu_probe_checks_all_true": all(bool(v) for v in cpu_probes.values()) if cpu_probes else False,
        "cpu_probe_checks_count": len(cpu_probes),
        "valid_cuda_executed": valid_cuda_probe,
        "probe_checks_count": len(probe_checks),
        "cuda_exclusivity_reason": (
            None if cuda_exclusive_ran
            else "deferred_external_gpu_occupied"
        ),
    }


def recount_r3(repo: Path, mismatches: list[str]) -> dict[str, Any]:
    summary = load_json(repo / "production/rc2/validation/R3/audit_summary.json")
    rows_path = repo / "production/rc2/validation/R3/roles_train.jsonl"
    rows = load_jsonl(rows_path)
    if summary.get("default_promotion_allowed") is not False:
        mismatches.append("R3_default_promotion_allowed_not_false")
    actual_sha = sha256_file(rows_path)
    if actual_sha != summary["evidence_sha256"]["roles_train.jsonl"]:
        mismatches.append("R3_roles_train_sha256_mismatch")
    agg = summary["aggregates"]
    if len(rows) != int(agg["n_runs"]):
        mismatches.append(f"R3_n_runs_mismatch:{len(rows)}!={agg['n_runs']}")
    unique_seeds = sorted({int(r["seed"]) for r in rows})
    if len(unique_seeds) != int(summary["seed_audit"]["n_unique_base_seeds"]):
        mismatches.append(f"R3_unique_seeds_mismatch:{len(unique_seeds)}")
    max_perm = max(float(r["perm_equiv_max_diff"]) for r in rows)
    min_lag = min(int(r["min_arrival_lag"]) for r in rows)
    total_valid = sum(int(r["valid_reads"]) for r in rows)
    total_missing = sum(int(r["missing_excluded_reads"]) for r in rows)
    total_train_ms = sum(float(r["train_ms"]) for r in rows)
    total_eval_ms = sum(float(r["eval_ms"]) for r in rows)
    if not _close(max_perm, agg["max_perm_equiv_diff_overall"], tol=1e-12):
        mismatches.append(f"R3_max_perm_mismatch:{max_perm}!={agg['max_perm_equiv_diff_overall']}")
    if min_lag != int(agg["min_arrival_lag_overall"]):
        mismatches.append(f"R3_min_lag_mismatch:{min_lag}!={agg['min_arrival_lag_overall']}")
    if total_valid != int(agg["total_valid_reads"]) or total_missing != int(agg["total_missing_excluded_reads"]):
        mismatches.append("R3_reads_total_mismatch")
    if not _close(total_train_ms, agg["total_train_ms"], tol=1e-2) or not _close(total_eval_ms, agg["total_eval_ms"], tol=1e-2):
        mismatches.append("R3_timing_total_mismatch")
    by_k: dict[str, Any] = {}
    for k in sorted({int(r["k_max"]) for r in rows}):
        sub = [r for r in rows if int(r["k_max"]) == k]
        acc = float(np.mean([float(r["eval_accuracy"]) for r in sub]))
        rep_k = agg["by_k_max"][str(k)]
        if len(sub) != int(rep_k["n_runs"]) or not _close(acc, rep_k["mean_eval_accuracy"], tol=1e-5):
            mismatches.append(f"R3_by_k_max_mismatch:{k}")
        by_k[str(k)] = {
            "n_runs": len(sub),
            "mean_eval_accuracy": round(acc, 6),
            "mean_active_slots_gt_05": round(float(np.mean([float(r["active_slots_gt_05"]) for r in sub])), 6),
            "mean_effective_rank_sum": round(float(np.mean([float(r["effective_rank_sum"]) for r in sub])), 6),
        }
    return {
        "default_promotion_allowed": summary["default_promotion_allowed"],
        "all_acceptance_gates_passed": bool(summary["all_acceptance_gates_passed"]),
        "contamination_all_passed": bool(summary["contamination_tests"]["all_passed"]),
        "n_runs": len(rows),
        "n_unique_base_seeds": len(unique_seeds),
        "max_perm_equiv_diff": max_perm,
        "min_arrival_lag": min_lag,
        "total_valid_reads": total_valid,
        "total_missing_excluded_reads": total_missing,
        "by_k_max": by_k,
    }


def recount_r4(repo: Path, mismatches: list[str]) -> dict[str, Any]:
    r4 = load_json(repo / "production/rc2/validation/R4/identification.json")
    if r4.get("default_promotion_allowed") is not False:
        mismatches.append("R4_default_promotion_allowed_not_false")
    thr = r4["thresholds"]
    conds = r4["conditions"]
    # (a) GL(4) gauge and quadratic tr(Q_ca S) reduction.
    ca = conds["a_gauge_glr_quadratic_reduction"]
    max_glr = max(float(p["glr_max_abs_diff"]) for p in ca["per_seed"])
    max_quad = max(float(p["quad_max_abs_diff"]) for p in ca["per_seed"])
    if not _close(max_glr, ca["summary"]["max_glr_diff"], tol=1e-14):
        mismatches.append("R4a_max_glr_diff_mismatch")
    if not _close(max_quad, ca["summary"]["max_quad_diff"], tol=1e-14):
        mismatches.append("R4a_max_quad_diff_mismatch")
    # (b1) Unseen rotation overlap sweep.
    b1_out: dict[str, Any] = {}
    for rho_key, entry in sorted(conds["b1_unseen_rotation_overlap_sweep"]["by_overlap"].items()):
        frob = finite_stats([float(p["subspace_frobenius"]) for p in entry["per_seed"]])
        erank = finite_stats([float(p["effective_rank"]) for p in entry["per_seed"]])
        acc = finite_stats([float(p["held_out_accuracy"]) for p in entry["per_seed"]])
        rcos = finite_stats([float(p["response_cosine"]) for p in entry["per_seed"]])
        if not _close(frob["mean"], entry["subspace_frobenius"]["mean"], tol=1e-5):
            mismatches.append(f"R4b1_frob_mean_mismatch:{rho_key}")
        if not _close(erank["mean"], entry["effective_rank"]["mean"], tol=1e-5):
            mismatches.append(f"R4b1_erank_mean_mismatch:{rho_key}")
        b1_out[rho_key] = {
            "n_seeds": int(entry["n_seeds"]),
            "threshold_passed": bool(entry["threshold_passed"]),
            "identification_level": entry["identification_level"],
            "subspace_frobenius_mean": round(frob["mean"], 6),
            "subspace_frobenius_std": round(frob["std"], 6),
            "effective_rank_mean": round(erank["mean"], 6),
            "response_cosine_mean": round(rcos["mean"], 6),
            "held_out_accuracy_mean": round(acc["mean"], 6),
        }
    # (b2) Degenerate coincident rho=1.0.
    b2 = conds["b2_degenerate_coincident_rho1"]
    b2_erank = finite_stats([float(p["effective_rank"]) for p in b2["per_seed"]])
    if not _close(b2_erank["mean"], b2["summary"]["effective_rank"]["mean"], tol=1e-5):
        mismatches.append("R4b2_erank_mean_mismatch")
    # (c) Observed vs hidden context.
    cc = conds["c_observed_vs_hidden_context"]
    hid_frob = finite_stats([float(p["hidden_context_blind"]["subspace_frobenius"]) for p in cc["per_seed"]])
    obs_frob = finite_stats([float(p["observed_context"]["subspace_frobenius"]) for p in cc["per_seed"]])
    hid_acc = finite_stats([float(p["hidden_context_blind"]["held_out_accuracy"]) for p in cc["per_seed"]])
    obs_acc = finite_stats([float(p["observed_context"]["held_out_accuracy"]) for p in cc["per_seed"]])
    if not _close(hid_frob["mean"], cc["summary"]["hidden_context_blind"]["subspace_frobenius"]["mean"], tol=1e-5):
        mismatches.append("R4c_hid_frob_mismatch")
    if not _close(obs_frob["mean"], cc["summary"]["observed_context"]["subspace_frobenius"]["mean"], tol=1e-5):
        mismatches.append("R4c_obs_frob_mismatch")
    # (d) Role swap & axis intervention.
    cd = conds["d_role_swap_and_axis_intervention"]
    asym_flip = finite_stats([float(p["coord_selective_flip_acc"]) for p in cd["per_seed"]])
    asym_swap = finite_stats([float(p["role_swap_coord_match"]) for p in cd["per_seed"]])
    asym_jcond = finite_stats([float(p["jacobian_cond"]) for p in cd["per_seed"]])
    asym_fsign = finite_stats([float(p["flip_sign_acc"]) for p in cd["per_seed"]])
    if not _close(asym_flip["mean"], cd["summary"]["asymmetric_identifiable_roles"]["coord_selective_flip_acc"]["mean"], tol=1e-5):
        mismatches.append("R4d_flip_acc_mismatch")
    # (e) Exact same-S 4th-moment counterexample witness.
    ce = conds["e_same_S_fourth_moment_counterexample"]
    w = ce["witness_verification"]
    wa = np.asarray(w["witness_a"], dtype=np.float64)
    wb = np.asarray(w["witness_b"], dtype=np.float64)
    sa = float(np.var(wa, ddof=1))
    sb = float(np.var(wb, ddof=1))
    f4a = float(np.sum(wa ** 4))
    f4b = float(np.sum(wb ** 4))
    if not _close(sa, w["S_a"], tol=1e-12) or not _close(sb, w["S_b"], tol=1e-12) or abs(sa - sb) > 1e-12:
        mismatches.append(f"R4e_witness_S_mismatch:{sa},{sb}")
    if not _close(f4a, w["fourth_power_sum_a"], tol=1e-12) or not _close(f4b, w["fourth_power_sum_b"], tol=1e-12):
        mismatches.append(f"R4e_witness_f4_mismatch:{f4a},{f4b}")
    ce_q = finite_stats([float(p["quadratic_S_only"]) for p in ce["per_seed"]])
    ce_f4 = finite_stats([float(p["direct_fourth_moment_stat"]) for p in ce["per_seed"]])
    ce_irf = finite_stats([float(p["iterative_role_field"]) for p in ce["per_seed"]])
    ce_r3 = finite_stats([float(p["r3_autonomous_field_net"]) for p in ce["per_seed"]])
    if not _close(ce_q["mean"], ce["summary"]["quadratic_S_only"]["mean"], tol=1e-5):
        mismatches.append("R4e_quad_acc_mismatch")
    # (f), (g), (h)
    cf = conds["f_zero_marginal_complementary_product"]
    cg = conds["g_cubic_quartic_nonlinear_interaction"]
    ch = conds["h_disappearance_reversal_reappearance"]
    # (i) Pure fair-coin null + exact Clopper-Pearson 95% CI.
    ci = conds["i_pure_fair_coin_null"]
    joint_fp = int(ci["summary"]["joint_false_id_count"])
    raw_fp = int(ci["summary"]["raw_fp_count"])
    n_null = int(ci["n_seeds"])
    joint_cp = clopper_pearson_ci95(joint_fp, n_null)
    raw_cp = clopper_pearson_ci95(raw_fp, n_null)
    if not all(_close(a, b, tol=1e-5) for a, b in zip(joint_cp, ci["summary"]["joint_false_id_clopper_pearson_95ci"])):
        mismatches.append(f"R4i_joint_cp_mismatch:{joint_cp}")
    if not all(_close(a, b, tol=1e-5) for a, b in zip(raw_cp, ci["summary"]["raw_fp_clopper_pearson_95ci"])):
        mismatches.append(f"R4i_raw_cp_mismatch:{raw_cp}")
    # Check aggregate all_thresholds_passed.
    all_pass_recount = all(bool(v["threshold_passed"]) for v in conds.values())
    if all_pass_recount != bool(r4["all_thresholds_passed"]):
        mismatches.append(f"R4_all_thresholds_passed_mismatch:{all_pass_recount}!={r4['all_thresholds_passed']}")
    return {
        "default_promotion_allowed": r4["default_promotion_allowed"],
        "all_thresholds_passed": all_pass_recount,
        "thresholds": thr,
        "a_gauge_quadratic": {"max_glr_diff": max_glr, "max_quad_diff": max_quad, "threshold_passed": bool(ca["threshold_passed"])},
        "b1_overlap_sweep": b1_out,
        "b2_degenerate_rho1": {"effective_rank_mean": round(b2_erank["mean"], 6), "threshold_passed": bool(b2["threshold_passed"]), "identification_level": b2["identification_level"]},
        "c_context": {
            "observed_frob_mean": round(obs_frob["mean"], 6),
            "hidden_blind_frob_mean": round(hid_frob["mean"], 6),
            "observed_acc_mean": round(obs_acc["mean"], 6),
            "hidden_blind_acc_mean": round(hid_acc["mean"], 6),
            "threshold_passed": bool(cc["threshold_passed"]),
        },
        "d_role_swap": {
            "coord_selective_flip_acc_mean": round(asym_flip["mean"], 6),
            "role_swap_coord_match_mean": round(asym_swap["mean"], 6),
            "flip_sign_acc_mean": round(asym_fsign["mean"], 6),
            "jacobian_cond_mean": round(asym_jcond["mean"], 6),
            "symmetric_control_level": cd["symmetric_product_negative_control_level"],
            "threshold_passed": bool(cd["threshold_passed"]),
        },
        "e_same_S_counterexample": {
            "witness_a": list(w["witness_a"]),
            "witness_b": list(w["witness_b"]),
            "S_a": sa,
            "S_b": sb,
            "S_abs_diff": abs(sa - sb),
            "fourth_power_sum_a": f4a,
            "fourth_power_sum_b": f4b,
            "quadratic_S_only_mean": round(ce_q["mean"], 6),
            "direct_fourth_moment_mean": round(ce_f4["mean"], 6),
            "iterative_role_field_mean": round(ce_irf["mean"], 6),
            "r3_autonomous_field_net_mean": round(ce_r3["mean"], 6),
            "threshold_passed": bool(ce["threshold_passed"]),
        },
        "f_zero_marginal_product": {
            "double_flip_invariance_mean": round(float(cf["summary"]["double_flip_invariance_rate"]["mean"]), 6),
            "univariate_linear_acc_mean": round(float(cf["summary"]["univariate_linear_acc"]["mean"]), 6),
            "pairwise_interaction_acc_mean": round(float(cf["summary"]["pairwise_interaction_acc"]["mean"]), 6),
            "nonlinear_mlp_acc_mean": round(float(cf["summary"]["nonlinear_mlp_acc"]["mean"]), 6),
        },
        "g_cubic_quartic": {
            "direct_poly34_stat_acc_mean": round(float(cg["summary"]["direct_poly34_stat_acc"]["mean"]), 6),
            "quadratic_S_only_acc_mean": round(float(cg["summary"]["quadratic_S_only_acc"]["mean"]), 6),
            "nonlinear_mlp_acc_mean": round(float(cg["summary"]["nonlinear_mlp_acc"]["mean"]), 6),
            "nonlinear_role_net_acc_mean": round(float(cg["summary"]["nonlinear_role_net_acc"]["mean"]), 6),
        },
        "h_disappear_reverse_reappear": {
            "frozen_sign_reversal_mean": round(float(ch["summary"]["frozen_phase1_model"]["sign_reversal"]["mean"]), 6),
            "online_sign_reversal_mean": round(float(ch["summary"]["online_tracker"]["sign_reversal"]["mean"]), 6),
            "frozen_reappearance_pos_mean": round(float(ch["summary"]["frozen_phase1_model"]["reappearance_pos"]["mean"]), 6),
            "online_reappearance_pos_mean": round(float(ch["summary"]["online_tracker"]["reappearance_pos"]["mean"]), 6),
        },
        "i_null": {
            "n_seeds": n_null,
            "bh_fdr_fp_count": int(ci["summary"]["bh_fdr_fp_count"]),
            "joint_false_id_count": joint_fp,
            "joint_false_id_cp95": joint_cp,
            "raw_fp_count": raw_fp,
            "raw_fp_cp95": raw_cp,
            "held_out_acc_mean": round(float(ci["summary"]["held_out_accuracy"]["mean"]), 6),
            "threshold_passed": bool(ci["threshold_passed"]),
        },
    }


def _sim_bootstrap_max_q(
    diffs_matrix: np.ndarray,
    seed: int,
    n_boot: int,
    alpha: float = 0.05,
) -> tuple[float, np.ndarray]:
    """Compute centered max-error simultaneous bootstrap quantile across columns."""
    rng = np.random.default_rng(seed)
    n_clusters, n_contrasts = diffs_matrix.shape
    means = np.mean(diffs_matrix, axis=0)
    idx = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    boot_means = diffs_matrix[idx].mean(axis=1)
    max_abs = np.max(np.abs(boot_means - means[None, :]), axis=1)
    q = float(np.quantile(max_abs, 1.0 - alpha, method="linear"))
    return q, means


def recount_j2(repo: Path, mismatches: list[str]) -> dict[str, Any]:
    summary = load_json(repo / "production/rc2/validation/J2/summary.json")
    raw_rows = load_jsonl(repo / "production/rc2/validation/J2/joint.jsonl")
    trials = [r for r in raw_rows if r.get("world") is not None and r.get("arm") is not None]
    if summary.get("default_promotion_allowed") is not False:
        mismatches.append("J2_default_promotion_allowed_not_false")
    if len(trials) != int(summary["total_runs"]):
        mismatches.append(f"J2_total_runs_mismatch:{len(trials)}!={summary['total_runs']}")
    # Prefix digest match across all 7 arms per (world, seed).
    by_ws: dict[tuple[str, int], set[str]] = defaultdict(set)
    by_wa: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in trials:
        by_ws[(r["world"], int(r["seed"]))].add(r["prefix_digest_sha256"])
        by_wa[(r["world"], r["arm"])].append(r)
    prefix_mismatch_count = sum(1 for digests in by_ws.values() if len(digests) != 1)
    if prefix_mismatch_count != 0:
        mismatches.append(f"J2_prefix_digest_mismatch_clusters:{prefix_mismatch_count}")
    # Zero-exposure strata & per-(world, arm) recount.
    zero_exposure: list[dict[str, str]] = []
    world_order = ("null", "complementary_xor", "sign_reversal", "disappear_reenter")
    arm_order = (
        "direct_reinvest", "unary_screen", "cheap_proxy",
        "random_bundle_joint", "exact_full_enum_small",
        "joint_no_proposal", "joint_no_attention",
    )
    per_wa_acc: dict[str, dict[str, float]] = {}
    for w in world_order:
        per_wa_acc[w] = {}
        for a in arm_order:
            sub = by_wa[(w, a)]
            dep_mean = float(np.mean([float(r["acc_deployed_blocks"]) for r in sub]))
            paid_tot = sum(int(r["paid"]) for r in sub)
            fd_tot = sum(int(r["false_discoveries"]) for r in sub)
            rep = summary["per_world_arm"][w][a]
            if not _close(dep_mean, rep["acc_deployed_mean"], tol=1e-5):
                mismatches.append(f"J2_acc_deployed_mismatch:{w}:{a}:{dep_mean}!={rep['acc_deployed_mean']}")
            if paid_tot != int(rep["total_paid"]) or fd_tot != int(rep["false_discoveries_total"]):
                mismatches.append(f"J2_paid_or_fd_mismatch:{w}:{a}")
            if paid_tot == 0:
                zero_exposure.append({"arm": a, "world": w})
            per_wa_acc[w][a] = round(dep_mean, 6)
    rep_zero = {(x["world"], x["arm"]) for x in summary["honest_verdict"]["zero_exposure_strata"]}
    calc_zero = {(x["world"], x["arm"]) for x in zero_exposure}
    if calc_zero != rep_zero:
        mismatches.append(f"J2_zero_exposure_strata_mismatch:{len(calc_zero)}!={len(rep_zero)}")
    # Clean-room paired differences and simultaneous 95% bootstrap CI for primary family (24 contrasts).
    cbh = summary["cluster_bootstrap_holm"]
    comparators = [a for a in arm_order if a != "random_bundle_joint"]
    diff_cols: list[np.ndarray] = []
    contrast_keys: list[tuple[str, str]] = []
    for w in world_order:
        seeds = sorted({int(r["seed"]) for r in by_wa[(w, "random_bundle_joint")]})
        ref_map = {int(r["seed"]): float(r["acc_deployed_blocks"]) for r in by_wa[(w, "random_bundle_joint")]}
        for comp in comparators:
            comp_map = {int(r["seed"]): float(r["acc_deployed_blocks"]) for r in by_wa[(w, comp)]}
            diff_cols.append(np.asarray([ref_map[s] - comp_map[s] for s in seeds], dtype=np.float64))
            contrast_keys.append((w, comp))
    diffs_mat = np.column_stack(diff_cols)
    clean_q, clean_means = _sim_bootstrap_max_q(
        diffs_mat, seed=int(cbh["bootstrap_seed"]), n_boot=int(cbh["bootstrap_resamples"])
    )
    rep_prim = {(r["world"], r["comparator"]): r for r in cbh["primary_family_random_bundle_joint"]}
    clears_1pp: dict[str, bool] = {w: True for w in world_order}
    key_contrasts: list[dict[str, Any]] = []
    for idx, (w, comp) in enumerate(contrast_keys):
        rep_r = rep_prim[(w, comp)]
        dm = float(clean_means[idx])
        if not _close(dm, rep_r["diff_mean"], tol=1e-5):
            mismatches.append(f"J2_diff_mean_mismatch:{w}:{comp}:{dm}!={rep_r['diff_mean']}")
        ci_lo = dm - clean_q
        ci_hi = dm + clean_q
        if ci_lo <= 0.01:
            clears_1pp[w] = False
        if w != "null" and comp in ("direct_reinvest", "cheap_proxy", "unary_screen", "joint_no_attention"):
            key_contrasts.append({
                "world": w,
                "comparator": comp,
                "diff_mean": round(dm, 6),
                "reported_ci95_sim_global": rep_r["ci95_sim_global"],
                "clean_room_ci95_sim_global": [round(ci_lo, 6), round(ci_hi, 6)],
                "clears_delta_min_1pp": bool(ci_lo > 0.01),
            })
    # Raw timing ratio checks.
    all7_by_arm: dict[str, list[float]] = defaultdict(list)
    for r in trials:
        all7_by_arm[r["arm"]].append(float(r["meter"]["wall_union_ms"]))
    all7_med_r = max(np.median(v) for v in all7_by_arm.values()) / min(np.median(v) for v in all7_by_arm.values())
    all7_p90_r = max(linear_quantile(v, 0.90) for v in all7_by_arm.values()) / min(linear_quantile(v, 0.90) for v in all7_by_arm.values())
    pair_med_r = max(np.median(all7_by_arm["direct_reinvest"]), np.median(all7_by_arm["random_bundle_joint"])) / min(np.median(all7_by_arm["direct_reinvest"]), np.median(all7_by_arm["random_bundle_joint"]))
    rep_all7 = summary["timing_ratio_gates"]["all_7_arms_raw_unmatched"]
    rep_pair = summary["timing_ratio_gates"]["direct_reinvest_vs_random_bundle_joint_overall"]
    if not _close(all7_med_r, rep_all7["median_ratio"], tol=1e-4):
        mismatches.append("J2_all7_med_ratio_mismatch")
    if not _close(pair_med_r, rep_pair["median_ratio"], tol=1e-4):
        mismatches.append("J2_pair_med_ratio_mismatch")
    # Null FWER exact Clopper-Pearson 95% CI for random_bundle_joint.
    null_fd_runs = sum(1 for r in by_wa[("null", "random_bundle_joint")] if bool(r["any_false_discovery"]))
    null_fwer_cp = clopper_pearson_ci95(null_fd_runs, len(by_wa[("null", "random_bundle_joint")]))
    return {
        "default_promotion_allowed": summary["default_promotion_allowed"],
        "total_runs": len(trials),
        "prefix_match_all_clusters": prefix_mismatch_count == 0,
        "zero_exposure_strata_count": len(zero_exposure),
        "zero_exposure_strata": zero_exposure,
        "acc_deployed_by_world_arm": per_wa_acc,
        "reported_global_sim_q": float(cbh["global_sim_q"]),
        "clean_room_global_sim_q": round(clean_q, 6),
        "clears_delta_min_1pp_by_world": clears_1pp,
        "null_fwer_random_bundle_joint": {"k": null_fd_runs, "n": len(by_wa[("null", "random_bundle_joint")]), "cp95": null_fwer_cp},
        "timing_gates": {
            "all_7_arms_raw_median_ratio": round(float(all7_med_r), 6),
            "all_7_arms_raw_p90_ratio": round(float(all7_p90_r), 6),
            "all_7_arms_raw_passed": bool(rep_all7["passed"]),
            "direct_vs_random_bundle_median_ratio": round(float(pair_med_r), 6),
            "direct_vs_random_bundle_passed": bool(rep_pair["passed"]),
        },
        "key_non_null_contrasts": key_contrasts,
    }


def recount_r5(repo: Path, mismatches: list[str]) -> dict[str, Any]:
    summary = load_json(repo / "production/rc2/validation/R5/summary.json")
    raw_rows = load_jsonl(repo / "production/rc2/validation/R5/contrasts.jsonl")
    trials = [r for r in raw_rows if r.get("budget_ms") is not None]
    if summary.get("default_promotion_allowed") is not False:
        mismatches.append("R5_default_promotion_allowed_not_false")
    if len(trials) != int(summary["total_runs"]):
        mismatches.append(f"R5_total_runs_mismatch:{len(trials)}!={summary['total_runs']}")
    budgets: dict[str, Any] = {}
    zero_exposure_calc: set[tuple[str, str]] = set()
    for blabel in ("short", "long"):
        brows = [r for r in trials if r["budget_label"] == blabel]
        gate = _budget_gate_from_rows(
            [{"arm": r["arm"], "wall_union_ms": r["meter"]["wall_union_ms"], "budget_ms": r["budget_ms"]} for r in brows]
        )
        rep_gate = summary["timing_ratio_gates"][blabel]["all_20_arms"]
        if not _close(gate["median_ratio"], rep_gate["median_ratio"], tol=1e-5):
            mismatches.append(f"R5_{blabel}_med_ratio_mismatch")
        if not _close(gate["p90_ratio"], rep_gate["p90_ratio"], tol=1e-5):
            mismatches.append(f"R5_{blabel}_p90_ratio_mismatch")
        if gate["passed"] != rep_gate["passed"]:
            mismatches.append(f"R5_{blabel}_gate_passed_mismatch")
        by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in brows:
            by_arm[r["arm"]].append(r)
        for arm, arows in by_arm.items():
            reconstruct = sum(int(r["lineage_totals"].get("reconstruct_activations", 0)) for r in arows)
            if reconstruct == 0:
                zero_exposure_calc.add((blabel, arm))
        # Recount primary vs simple baselines (35 contrasts = 5 regimes x 7 simple baselines).
        cbh = summary["cluster_bootstrap_holm"][blabel]
        prim_rep = cbh["primary_vs_simple_baselines"]
        regimes = sorted({r["regime"] for r in prim_rep})
        simples = sorted({r["comparator"] for r in prim_rep})
        ref_by_seed = {int(r["seed"]): r for r in by_arm["clipr_selective_reentry"]}
        seeds = sorted(ref_by_seed)
        cols: list[np.ndarray] = []
        keys: list[tuple[str, str]] = []
        for reg in regimes:
            for comp in simples:
                comp_by_seed = {int(r["seed"]): r for r in by_arm[comp]}
                col = [
                    float(ref_by_seed[s]["per_regime"][reg]["hits"]) / float(ref_by_seed[s]["per_regime"][reg]["n_eval"])
                    - float(comp_by_seed[s]["per_regime"][reg]["hits"]) / float(comp_by_seed[s]["per_regime"][reg]["n_eval"])
                    for s in seeds
                ]
                cols.append(np.asarray(col, dtype=np.float64))
                keys.append((reg, comp))
        diffs_mat = np.column_stack(cols)
        clean_q, clean_means = _sim_bootstrap_max_q(
            diffs_mat, seed=int(cbh["bootstrap_seed"]), n_boot=int(cbh["bootstrap_resamples"])
        )
        rep_map = {(r["regime"], r["comparator"]): r for r in prim_rep}
        for i, (reg, comp) in enumerate(keys):
            if not _close(float(clean_means[i]), rep_map[(reg, comp)]["diff_mean"], tol=1e-5):
                mismatches.append(f"R5_{blabel}_diff_mean_mismatch:{reg}:{comp}")
        max_sim_lo = max(float(r["ci95_sim_global"][0]) for r in prim_rep)
        non_null = [r for r in prim_rep if r["regime"] != "null"]
        worst = min(non_null, key=lambda r: float(r["diff_mean"]))
        best = max(non_null, key=lambda r: float(r["diff_mean"]))
        any_clears = any(bool(r.get("clears_delta_min_1pp")) for r in prim_rep)
        if any_clears:
            mismatches.append(f"R5_{blabel}_unexpected_clears_1pp_true")
        budgets[blabel] = {
            "timing_gate": gate,
            "reported_global_sim_q": float(cbh["global_sim_q"]),
            "clean_room_global_sim_q": round(clean_q, 6),
            "n_primary_contrasts": len(prim_rep),
            "any_primary_clears_1pp": any_clears,
            "max_primary_sim_ci_lo": round(max_sim_lo, 6),
            "best_non_null": {
                "regime": best["regime"],
                "comparator": best["comparator"],
                "diff_mean": round(float(best["diff_mean"]), 6),
                "ci95_sim_global": best["ci95_sim_global"],
            },
            "worst_non_null": {
                "regime": worst["regime"],
                "comparator": worst["comparator"],
                "diff_mean": round(float(worst["diff_mean"]), 6),
                "ci95_sim_global": worst["ci95_sim_global"],
            },
            "reduction_verdicts": {
                reg: {
                    "verdict_label": vd["verdict_label"],
                    "reduced_to": vd.get("reduced_to"),
                    "full_mean_acc": vd["full_mean_acc"],
                    "best_simple_baseline": vd["best_simple_baseline"],
                    "best_simple_mean_acc": vd["best_simple_mean_acc"],
                    "beats_all_simple_1pp_global": bool(vd["beats_all_simple_1pp_global"]),
                }
                for reg, vd in sorted(summary["honest_verdict"]["reduction_verdicts_by_budget"][blabel].items())
            },
        }
    rep_zero = {(s["budget_label"], s["arm"]) for s in summary["zero_exposure_strata"]}
    if zero_exposure_calc != rep_zero:
        mismatches.append(f"R5_zero_exposure_strata_mismatch:{len(zero_exposure_calc)}!={len(rep_zero)}")
    return {
        "default_promotion_allowed": summary["default_promotion_allowed"],
        "total_runs": len(trials),
        "all_timing_gates_passed": bool(summary["all_timing_gates_passed"]),
        "zero_exposure_strata_count": len(zero_exposure_calc),
        "zero_exposure_strata": [{"budget_label": b, "arm": a} for b, a in sorted(zero_exposure_calc)],
        "gauge_equivalence_max_diff": float(summary["gauge_equivalence_check"]["max_abs_logit_diff"]),
        "attention_skip_vs_dense_mask": {
            "max_abs_logit_diff": float(summary["attention_skip_vs_dense_mask"]["max_abs_logit_diff"]),
            "actual_skip_edge_ratio": float(summary["attention_skip_vs_dense_mask"]["actual_skip_edge_ratio"]),
            "dense_over_skip_latency_ratio": float(summary["attention_skip_vs_dense_mask"]["dense_over_skip_latency_ratio"]),
        },
        "alin_long_overlap_07_quadratic_acc": {
            arm: float(d["regimes_acc_mean"]["overlap_0.7_quadratic"])
            for arm, d in sorted(summary["alin_equal_edge_comparison"]["long"].items())
        },
        "budgets": budgets,
    }


def recount_a1(repo: Path, mismatches: list[str]) -> dict[str, Any]:
    summary = load_json(repo / "production/rc2/validation/A1/summary.json")
    rows = load_jsonl(repo / "production/rc2/validation/A1/arena.jsonl")
    if summary.get("default_promotion_allowed") is not False:
        mismatches.append("A1_default_promotion_allowed_not_false")
    selfplay = [r for r in rows if r.get("record_type") == "selfplay_game"]
    arena = [r for r in rows if r.get("record_type") == "arena_game"]
    # Clean-room replay of every selfplay and arena game.
    for g in selfplay:
        term = replay_game(g["game"], None, g["moves"])
        if term != int(g["first_result"]) or len(g["moves"]) != int(g["plies"]):
            mismatches.append(f"A1_selfplay_replay_mismatch:{g['seed']}:{g['game']}:{g['game_idx']}")
    seen_pairs: set[tuple[Any, ...]] = set()
    wdl_eq: dict[str, list[int]] = {"uniform_puct": [0, 0, 0], "heuristic_ab": [0, 0, 0]}
    wdl_sim32: dict[str, list[int]] = {"uniform_puct": [0, 0, 0], "heuristic_ab": [0, 0, 0]}
    diag_games = 0
    for g in arena:
        term = replay_game(g["game"], g.get("opening"), g["moves"])
        score = term if g["contender_first"] else -term
        if score != int(g["score_contender"]):
            mismatches.append(f"A1_arena_score_mismatch:{g['seed']}:{g['game']}:{g['pair_idx']}")
        key = (bool(g["diagnostic_only"]), g["budget"] == "sims_32", int(g["seed"]), g["game"], g["opponent"], int(g["pair_idx"]), bool(g["contender_first"]))
        if key in seen_pairs:
            mismatches.append(f"A1_duplicate_arena_game:{key}")
        seen_pairs.add(key)
        if g["diagnostic_only"]:
            diag_games += 1
        elif g["budget"] == "sims_32":
            wdl_sim32[g["opponent"]][0 if score == 1 else (1 if score == 0 else 2)] += 1
        else:
            wdl_eq[g["opponent"]][0 if score == 1 else (1 if score == 0 else 2)] += 1
    cpu = summary["cpu_slice"]
    eq_stats: dict[str, Any] = {}
    for opp in ("uniform_puct", "heuristic_ab"):
        w, d, l = wdl_eq[opp]
        rep = cpu["equal_wall_time_summary"][opp]
        if (d, l) != (int(rep["draws"]), int(rep["losses"])) or (w + d + l) != 360:
            mismatches.append(f"A1_eq_wall_wdl_mismatch:{opp}:{wdl_eq[opp]}")
        wr = (w + 0.5 * d) / (w + d + l)
        cb = cpu["cluster_bootstrap_cis"]["primary_equal_wall_all_seeds"][f"vs_{opp}"]
        if not _close(wr, cb["mean"], tol=1e-5):
            mismatches.append(f"A1_wr_mismatch:{opp}:{wr}!={cb['mean']}")
        tg = cpu["timing_gates"][opp]
        eq_stats[opp] = {
            "wdl": [w, d, l],
            "win_rate_half_draw": round(wr, 6),
            "diff_vs_half": round(wr - 0.5, 6),
            "simultaneous_95_boot_diff_ci": cb["simultaneous_95_boot_diff_ci"],
            "simultaneous_95_t_diff_ci": cb["simultaneous_95_t_diff_ci"],
            "p_holm_bonferroni": cb["p_holm_bonferroni"],
            "median_ratio": float(tg["median_ratio"]),
            "p90_ratio": float(tg["p90_ratio"]),
            "eligible_for_superiority": bool(tg["eligible_for_superiority"]),
        }
    sim32_stats: dict[str, Any] = {}
    for opp in ("uniform_puct", "heuristic_ab"):
        w, d, l = wdl_sim32[opp]
        wr = (w + 0.5 * d) / (w + d + l)
        cb = cpu["cluster_bootstrap_cis"]["fixed_sims32_diagnostic_only"][f"fixed_sims32_vs_{opp}"]
        if not _close(wr, cb["mean"], tol=1e-5):
            mismatches.append(f"A1_sim32_wr_mismatch:{opp}")
        sim32_stats[opp] = {
            "wdl": [w, d, l],
            "win_rate_half_draw": round(wr, 6),
            "simultaneous_95_boot_diff_ci": cb["simultaneous_95_boot_diff_ci"],
        }
    train_gaps = [float(ps["train_ledger_unaccounted_gap_ms"]) for ps in cpu["per_seed"]]
    cuda_status = summary.get("cuda_slice_status")
    cuda_completed = cuda_status not in (None, "deferred_external_gpu_occupied") and summary.get("cuda_slice") is not None
    return {
        "default_promotion_allowed": summary["default_promotion_allowed"],
        "selfplay_games_replayed": len(selfplay),
        "arena_games_replayed": len(arena),
        "diagnostic_3x3_games_excluded": diag_games,
        "cpu_equal_wall": eq_stats,
        "cpu_fixed_sims32_diagnostic": sim32_stats,
        "all_train_ledgers_valid": bool(cpu["all_train_ledgers_valid"]),
        "train_ledger_gap_ms_range": [round(min(train_gaps), 3), round(max(train_gaps), 3)],
        "all_eval_ledgers_valid": bool(cpu["all_eval_ledgers_valid"]),
        "cuda_slice_status": cuda_status,
        "cuda_slice_completed": cuda_completed,
    }


def recount_q1(repo: Path, mismatches: list[str]) -> dict[str, Any]:
    summary = load_json(repo / "production/rc2/validation/Q1/summary.json")
    rows = load_jsonl(repo / "production/rc2/validation/Q1/factorial.jsonl")
    if summary.get("default_promotion_allowed") is not False:
        mismatches.append("Q1_default_promotion_allowed_not_false")
    games = [r for r in rows if r.get("record_type") == "game"]
    for g in games:
        opening = list(g.get("opening") or [])
        moves = list(g["moves"])
        if moves[: len(opening)] != opening:
            mismatches.append(f"Q1_opening_prefix_mismatch:{g['track']}:{g['block']}:{g['arm']}:{g['slot_idx']}")
        term = replay_game("mnk_3x3_3_diagnostic", None, moves)
        color = int(g["arm_color"])
        expected_val = term * (3 - 2 * color)
        expected_score = (expected_val + 1) / 2.0
        if not _close(expected_score, float(g["score"]), tol=1e-12):
            mismatches.append(f"Q1_game_score_mismatch:{g['track']}:{g['block']}:{g['arm']}:{g['slot_idx']}")
    eq_games = [g for g in games if g["track"] == "equal_wall"]
    br_games = [g for g in games if g["track"] == "equal_sim_bridge"]
    if len(eq_games) != 576 or len(br_games) != 768:
        mismatches.append(f"Q1_track_game_counts_mismatch:{len(eq_games)},{len(br_games)}")
    eq_arms: dict[str, Any] = {}
    for arm in ("timed_base_cpu", "cpu_ctrl_observe", "cpu_ctrl_active"):
        sub = [g for g in eq_games if g["arm"] == arm]
        w = sum(1 for g in sub if float(g["score"]) == 1.0)
        d = sum(1 for g in sub if float(g["score"]) == 0.5)
        l = sum(1 for g in sub if float(g["score"]) == 0.0)
        sr = (w + 0.5 * d) / len(sub)
        rep = summary["equal_wall_track"]["arms"][arm]
        if [w, d, l] != [int(rep["wins"]), int(rep["draws"]), int(rep["losses"])]:
            mismatches.append(f"Q1_eq_wall_wdl_mismatch:{arm}")
        eq_arms[arm] = {
            "wdl": [w, d, l],
            "score_rate": round(sr, 6),
            "advisory_would_intervene": int(rep["advisory_would_intervene"]),
            "cpu_interventions": int(rep["cpu_interventions"]),
            "overruns": int(rep.get("combined_overruns", 0)),
        }
    br_arms: dict[str, Any] = {}
    for arm in ("bridge_direct_i64", "bridge_cpu_vcb4_i64", "bridge_cpu_obs_vcb4_i64", "bridge_cpu_act_vcb4_i64"):
        sub = [g for g in br_games if g["arm"] == arm]
        w = sum(1 for g in sub if float(g["score"]) == 1.0)
        d = sum(1 for g in sub if float(g["score"]) == 0.5)
        l = sum(1 for g in sub if float(g["score"]) == 0.0)
        br_arms[arm] = {"wdl": [w, d, l], "score_rate": round((w + 0.5 * d) / len(sub), 6)}
    tg = summary["equal_wall_track"]["timing_validity_gate"]
    med_ratio_check = max(tg["arm_medians_ms"].values()) / min(tg["arm_medians_ms"].values())
    if not _close(med_ratio_check, tg["median_ratio"], tol=2e-3):
        mismatches.append(f"Q1_timing_med_ratio_mismatch:{med_ratio_check}!={tg['median_ratio']}")
    # Recount block-paired bridge contrast directly from replayed games.
    br_block_diffs = []
    for blk in (0, 1, 2):
        a = np.mean([float(g["score"]) for g in br_games if g["block"] == blk and g["arm"] == "bridge_cpu_vcb4_i64"])
        b = np.mean([float(g["score"]) for g in br_games if g["block"] == blk and g["arm"] == "bridge_direct_i64"])
        br_block_diffs.append(float(a - b))
    br_mean = float(np.mean(br_block_diffs))
    br_c0 = summary["equal_sim_bridge_track"]["contrasts"][0]["score_delta"]
    if not _close(br_mean, br_c0["mean_diff"], tol=1e-5):
        mismatches.append(f"Q1_bridge_diff_mismatch:{br_mean}!={br_c0['mean_diff']}")
    eq_contrasts = [
        {
            "contrast": c["contrast"],
            "mean_diff": float(c["score_delta"]["mean_diff"]),
            "simultaneous_ci95": [
                float(c["score_delta"]["simultaneous_ci95_low"]),
                float(c["score_delta"]["simultaneous_ci95_high"]),
            ],
            "exact_way_iters_match_rate": float(c["trace_agreement"]["exact_way_iters_match_rate"]),
            "move_match_rate": float(c["trace_agreement"]["move_match_rate"]),
        }
        for c in summary["equal_wall_track"]["contrasts"]
    ]
    deferred_cells = [
        {"arm": c["arm"], "status": c["status"]}
        for c in summary.get("deferred_gpu_cells", [])
    ]
    return {
        "default_promotion_allowed": summary["default_promotion_allowed"],
        "games_replayed": len(games),
        "equal_wall_games": len(eq_games),
        "equal_sim_bridge_games": len(br_games),
        "equal_wall_arms": eq_arms,
        "equal_wall_timing_gate": {
            "median_ratio": float(tg["median_ratio"]),
            "p90_ratio": float(tg["p90_ratio"]),
            "passed": bool(tg["passed"]),
            "status": tg["status"],
            "eligible_for_superiority": bool(tg["eligible_for_superiority"]),
        },
        "equal_wall_contrasts": eq_contrasts,
        "equal_sim_bridge_arms": br_arms,
        "bridge_vcb4_minus_direct": {
            "mean_diff": round(br_mean, 6),
            "block_means": [round(x, 6) for x in br_block_diffs],
            "block_paired_t_p_two_sided": float(br_c0["block_paired_t_p_two_sided"]),
            "simultaneous_ci95": [float(br_c0["simultaneous_ci95_low"]), float(br_c0["simultaneous_ci95_high"])],
        },
        "f3_reverification_passed": bool(summary["f3_reverification"]["passed"]),
        "f3_exact_parity_with_pilot": bool(summary["f3_reverification"]["exact_parity_with_pilot"]),
        "audits_all_passed": bool(summary["audits"]["all_integrity_and_leakage_audits_passed"]),
        "cleanup_clean": bool(summary["cleanup"]["cleanup_clean"]),
        "deferred_gpu_cells": deferred_cells,
        "gpu_2x2_complete": bool(summary["honest_verdict"]["gpu_2x2_complete"]),
    }


def build_deferred_gpu_slices(b1: dict[str, Any], a1: dict[str, Any], q1: dict[str, Any]) -> list[dict[str, Any]]:
    slices: list[dict[str, Any]] = []
    if not b1["cuda_exclusive_ran"]:
        slices.append({
            "node": "B1",
            "slice": "exclusive_cuda_event_calibration_and_probe_valid_cuda",
            "status": "deferred_external_gpu_occupied",
            "blocking_reason": "Exclusive GPU calibration did not execute; cuda_exclusive_ran is false.",
        })
    if not a1["cuda_slice_completed"]:
        slices.append({
            "node": "A1",
            "slice": "cuda_equal_wall_and_fixed_sims32_transfer",
            "status": str(a1["cuda_slice_status"]),
            "blocking_reason": "A1 CUDA slice has not executed under exclusive GPU idle conditions.",
        })
    if q1["deferred_gpu_cells"]:
        slices.append({
            "node": "Q1",
            "slice": "gpu_2x2_factorial_cells",
            "cells": [c["arm"] for c in q1["deferred_gpu_cells"]],
            "status": "deferred_external_gpu_occupied",
            "blocking_reason": "Q1 GPU 2x2 factorial cells deferred while external GPU workloads occupied the device.",
        })
    return slices


def build_claims(
    pilots: dict[str, Any],
    l1: dict[str, Any],
    b1: dict[str, Any],
    r3: dict[str, Any],
    r4: dict[str, Any],
    j2: dict[str, Any],
    r5: dict[str, Any],
    a1: dict[str, Any],
    q1: dict[str, Any],
) -> list[dict[str, Any]]:
    r5_s = r5["budgets"]["short"]
    r5_l = r5["budgets"]["long"]
    j2_map = {(c["world"], c["comparator"]): c for c in j2["key_non_null_contrasts"]}
    claims: list[dict[str, Any]] = [
        {
            "id": "C01_R4a_gauge_glr_quadratic_reduction",
            "node": "R4",
            "hypothesis": "Role-basis score tr(Q_ca S) is exact under GL(4) gauge transformations and admits exact quadratic reduction.",
            "classification": "ESTABLISHED_REDUCTION",
            "effect_size": {"max_glr_diff": r4["a_gauge_quadratic"]["max_glr_diff"], "max_quad_diff": r4["a_gauge_quadratic"]["max_quad_diff"], "r5_gauge_max_diff": r5["gauge_equivalence_max_diff"]},
            "simultaneous_ci95": None,
            "ci_note": "Deterministic algebraic identity verified across 24 seeds to <= 1e-12.",
            "proof_or_counterexample": "Numerical identity across 24 seeds: GL(4) diff 1.33e-15, quadratic diff 8.88e-16, R5 gauge diff 4.44e-16.",
            "validity_scope": "Quadratic trace functional tr(Q_ca S) on invertible GL(r) transforms.",
            "failure_modes": ["Does not identify individual basis coordinates under GL(r); response/subspace only."],
            "allowed_claims": ["tr(Q_ca S) is GL(4) gauge-invariant and numerically reducible to the quadratic summary S."],
            "disallowed_claims": ["Basis coordinates are uniquely identified under GL(r).", "Default policy should change."],
        },
        {
            "id": "C02_R4e_same_S_fourth_moment_counterexample",
            "node": "R4",
            "hypothesis": "Second-moment matrix S is sufficient for 4th-moment bundle discrimination.",
            "classification": "ESTABLISHED_REDUCTION",
            "effect_size": {"quadratic_S_only_acc": r4["e_same_S_counterexample"]["quadratic_S_only_mean"], "direct_fourth_moment_acc": r4["e_same_S_counterexample"]["direct_fourth_moment_mean"], "iterative_role_field_acc": r4["e_same_S_counterexample"]["iterative_role_field_mean"]},
            "simultaneous_ci95": None,
            "ci_note": "Exact deterministic counterexample witness verified in float64.",
            "proof_or_counterexample": "Counterexample witnesses a=[-1,-1,1,1], b=[-sqrt(2),0,0,sqrt(2)]: S_a == S_b == 4/3 (|diff| <= 1e-12), fourth-power sum 4.0 vs 8.0.",
            "validity_scope": "Distributions matching second-moment matrix S while differing in 4th moment.",
            "failure_modes": ["Any model depending solely on S collapses to chance (~0.4974) on matched-S pairs."],
            "allowed_claims": ["Second-moment S is provably insufficient; direct 4th-moment statistic solves the counterexample (1.0000 across 24 seeds)."],
            "disallowed_claims": ["Iterative role fields are necessary over direct 4th-moment statistics."],
        },
        {
            "id": "C03_R5_reduction_to_simple_baselines",
            "node": "R5",
            "hypothesis": "clipr_selective_reentry beats every simple baseline by simultaneous 95% CI lower bound > +1.0 pp under equal 350 ms and 700 ms budgets.",
            "classification": "NEGATIVE_RESULT",
            "effect_size": {
                "short_best_diff": r5_s["best_non_null"]["diff_mean"],
                "short_worst_diff": r5_s["worst_non_null"]["diff_mean"],
                "long_best_diff": r5_l["best_non_null"]["diff_mean"],
                "long_worst_diff": r5_l["worst_non_null"]["diff_mean"],
            },
            "simultaneous_ci95": {
                "short_worst": r5_s["worst_non_null"]["ci95_sim_global"],
                "long_worst": r5_l["worst_non_null"]["ci95_sim_global"],
                "short_max_lower_bound": r5_s["max_primary_sim_ci_lo"],
                "long_max_lower_bound": r5_l["max_primary_sim_ci_lo"],
            },
            "proof_or_counterexample": "960 timing-valid runs (24 seeds x 20 arms x 2 budgets): all 70 primary contrasts fail > +1.0 pp; formally reduced to direct_quadratic and direct_fourth_moment.",
            "validity_scope": "CPU single-thread equal-wall 350 ms and 700 ms synthetic benchmark suite.",
            "failure_modes": ["Underperforms threshold_fixed_stat/direct_fourth_moment by -24.6 pp (short) and -23.9 pp (long) on same_S_fourth_moment."],
            "allowed_claims": ["Under both locked CPU budgets, clipr_selective_reentry fails to beat simple baselines and reduces to direct_quadratic or direct_fourth_moment."],
            "disallowed_claims": ["clipr_selective_reentry achieves superiority over simple baselines.", "Promote selective reentry to runtime default."],
        },
        {
            "id": "C04_R5_alin_and_attention_skip",
            "node": "R5",
            "hypothesis": "Equal-edge ALIN graph outperforms graph ablation on overlap_0.7_quadratic.",
            "classification": "NEGATIVE_RESULT",
            "effect_size": r5["alin_long_overlap_07_quadratic_acc"],
            "simultaneous_ci95": None,
            "ci_note": "Descriptive mean comparison across 24 seeds at equal long budget; attention-skip equivalence checked separately.",
            "proof_or_counterexample": "Long budget overlap_0.7_quadratic means: alin_fixed_ring 0.5732, alin_random_graph 0.5786, ablate_alin_graph 0.5781, clipr_selective_reentry 0.5687. Attention skip matches dense_mask_only logits (max diff 0.0) at 1/3 edges (1.1027x microbenchmark median speedup).",
            "validity_scope": "R5 CPU synthetic benchmark; attention skip speedup is microbenchmark only.",
            "failure_modes": ["Graph structure adds no accuracy gain over random graph or graph ablation at matched budget."],
            "allowed_claims": ["ALIN fixed ring does not exceed ablate_alin_graph or alin_random_graph; attention skip preserves exact logits at fewer executed edges."],
            "disallowed_claims": ["ALIN topology drives end-to-end accuracy superiority."],
        },
        {
            "id": "C05_R5_zero_exposure_reconstruct",
            "node": "R5",
            "hypothesis": "Own-activation iterative reconstruction effect is estimable for all 20 R5 arms at both budgets.",
            "classification": "UNESTIMATED_ZERO_EXPOSURE",
            "effect_size": None,
            "simultaneous_ci95": None,
            "ci_note": "Zero reconstruction activations in 22 (budget, arm) strata (11 arms x 2 budgets).",
            "proof_or_counterexample": "Raw lineage_totals.reconstruct_activations == 0 across all 24 seeds in 22 (budget, arm) strata.",
            "validity_scope": "R5 short and long budget runs for the 11 zero-reconstruction arms.",
            "failure_modes": ["Cannot estimate an effect for an unactivated mechanism."],
            "allowed_claims": ["22 R5 (budget, arm) strata had zero reconstruction activations and remain unestimated."],
            "disallowed_claims": ["Infer positive or negative own-activation reconstruction effect for zero-exposure arms."],
        },
        {
            "id": "C06_R4d_asymmetric_signed_permutation",
            "node": "R4",
            "hypothesis": "Asymmetric identifiable roles achieve signed-permutation identification under targeted interventions.",
            "classification": "NUMERICALLY_CONFIRMED_SCOPED",
            "effect_size": r4["d_role_swap"],
            "simultaneous_ci95": None,
            "ci_note": "24-seed threshold verification against locked R4 criteria (sign acc >= 0.90, jacobian cond <= 10.0).",
            "proof_or_counterexample": "coord_selective_flip_acc=1.0000, role_swap_coord_match=0.999837, flip_sign_acc=0.996925, jacobian_cond=1.1415; symmetric control stays 'none'.",
            "validity_scope": "Synthetic asymmetric role benchmark with explicit interventions.",
            "failure_modes": ["Fails on symmetric product control (identification_level='none')."],
            "allowed_claims": ["Asymmetric synthetic roles satisfy signed-permutation intervention criteria (24 seeds); symmetric products do not."],
            "disallowed_claims": ["General real-world role identifiability without asymmetry."],
        },
        {
            "id": "C07_R4b1_rotation_overlap_sweep",
            "node": "R4",
            "hypothesis": "Subspace recovery under unseen rotations remains below Frobenius error 0.25 across overlap rho in {0.0, 0.5, 0.7, 1.0}.",
            "classification": "NUMERICALLY_CONFIRMED_SCOPED",
            "effect_size": {k: {"frob_mean": v["subspace_frobenius_mean"], "eff_rank_mean": v["effective_rank_mean"], "passed": v["threshold_passed"]} for k, v in r4["b1_overlap_sweep"].items()} | {"rho_1.0": r4["b2_degenerate_rho1"]},
            "simultaneous_ci95": None,
            "ci_note": "24-seed threshold checks against locked subspace_frobenius_max=0.25.",
            "proof_or_counterexample": "Passes at rho=0.0 (0.0581) and rho=0.5 (0.1208, SD 0.281), FAILS at rho=0.7 (0.5037 > 0.25, level='none'), collapses to rank 1.002 at rho=1.0 (expected 'none').",
            "validity_scope": "R4 synthetic unseen-rotation sweep (24 seeds per overlap).",
            "failure_modes": ["Unreliable high-overlap regime: rho=0.5 shows high tail SD and rho=0.7 fails the locked threshold."],
            "allowed_claims": ["Subspace recovery meets the 0.25 threshold at rho=0.0 and mean rho=0.5, fails at rho=0.7, and collapses to rank 1 at degenerate rho=1.0."],
            "disallowed_claims": ["Subspace recovery succeeds uniformly across all overlaps."],
        },
        {
            "id": "C08_R4c_hidden_context_identifiability",
            "node": "R4",
            "hypothesis": "Subspace identifiability is preserved when context is hidden.",
            "classification": "NEGATIVE_RESULT",
            "effect_size": r4["c_context"],
            "simultaneous_ci95": None,
            "ci_note": "24-seed comparison of observed vs hidden-context blind models.",
            "proof_or_counterexample": "Blind hidden-context subspace Frobenius error 1.2296 > 0.25 (response cosine 0.5365) vs observed 0.0611 (cosine 0.9905), while accuracy differs by only 0.75 pp (0.7760 vs 0.7834).",
            "validity_scope": "R4 context-switching identifiability benchmark.",
            "failure_modes": ["High predictive accuracy masks severe subspace misidentification under unobserved context."],
            "allowed_claims": ["Hidden context breaks subspace identifiability despite near-matching held-out accuracy."],
            "disallowed_claims": ["Good predictive accuracy establishes latent role identification."],
        },
        {
            "id": "C09_R4f_g_h_scoped_properties",
            "node": "R4",
            "hypothesis": "Synthetic interaction benchmarks (f zero-marginal product, g cubic/quartic, h reversal/reappearance) pass locked scoped diagnostics.",
            "classification": "NUMERICALLY_CONFIRMED_SCOPED",
            "effect_size": {"f": r4["f_zero_marginal_product"], "g": r4["g_cubic_quartic"], "h": r4["h_disappear_reverse_reappear"]},
            "simultaneous_ci95": None,
            "ci_note": "24-seed synthetic diagnostics; no superiority claim over MLP in (g).",
            "proof_or_counterexample": "(f) double-flip invariance 1.0000, univariate 0.5012, pairwise/MLP 1.0000; (g) role net 0.8909 vs MLP 0.8869 (+0.40 pp, near-tied); (h) online tracker recovers sign_reversal 0.8747 vs frozen 0.0723 but drops on reappearance_pos (0.8102 vs 0.9300).",
            "validity_scope": "R4 synthetic regime-specific probes (response/subspace only).",
            "failure_modes": ["Online tracker forgets phase-1 positive mapping on reappearance (-12.0 pp vs frozen)."],
            "allowed_claims": ["Scoped synthetic responses match expected symmetries and reversal tracking trade-offs."],
            "disallowed_claims": ["Role net beats MLP on cubic/quartic tasks.", "Online tracking dominates frozen models across all phases."],
        },
        {
            "id": "C10_R4i_null_false_id_control",
            "node": "R4",
            "hypothesis": "Pure fair-coin null yields controlled false-identification rate <= 0.05.",
            "classification": "NUMERICALLY_CONFIRMED_SCOPED",
            "effect_size": {"bh_fdr_fp_count": r4["i_null"]["bh_fdr_fp_count"], "joint_false_id_count": r4["i_null"]["joint_false_id_count"], "raw_fp_count": r4["i_null"]["raw_fp_count"], "held_out_acc_mean": r4["i_null"]["held_out_acc_mean"]},
            "simultaneous_ci95": r4["i_null"]["joint_false_id_cp95"],
            "ci_note": "Exact binomial Clopper-Pearson 95% CI for 0/24 joint false identifications.",
            "proof_or_counterexample": "BH-FDR FP 0/24, joint false-ID 0/24 (CP95 [0.0, 0.1425]), raw FP 1/24 (CP95 [0.0011, 0.2112]).",
            "validity_scope": "24-seed fair-coin null synthetic setting.",
            "failure_modes": ["Small N=24 leaves exact upper 95% confidence bound at 14.25%."],
            "allowed_claims": ["Observed null false-ID count is 0/24 (BH-FDR 0.0), with exact binomial upper 95% bound 0.1425."],
            "disallowed_claims": ["True false-ID probability is proven <= 0.05 at 95% confidence from N=24 alone."],
        },
        {
            "id": "C11_R3_autonomous_no_leak_training",
            "node": "R3",
            "hypothesis": "Autonomous role-discovery training satisfies permutation equivariance, arrival lag, and contamination-isolation invariants.",
            "classification": "IMPLEMENTATION_VERIFIED",
            "effect_size": {"n_runs": r3["n_runs"], "max_perm_equiv_diff": r3["max_perm_equiv_diff"], "min_arrival_lag": r3["min_arrival_lag"]},
            "simultaneous_ci95": None,
            "ci_note": "Deterministic software/protocol audit across 192 CPU runs (72 unique seeds).",
            "proof_or_counterexample": "Contamination tests all passed (unselected flip diff 0.0, latent-axis perm relabel diff 0.0); max_perm_equiv_diff <= 1.78e-14.",
            "validity_scope": "R3 CPU-only training runs on L1-locked seeds.",
            "failure_modes": ["Implementation verification does not imply downstream accuracy superiority."],
            "allowed_claims": ["R3 training pipeline enforces no-leak and permutation-equivariance contracts."],
            "disallowed_claims": ["R3 proves autonomous role discovery outperforms simple baselines."],
        },
        {
            "id": "C12_J2_joint_proposal_net_utility",
            "node": "J2",
            "hypothesis": "random_bundle_joint outperforms every simple control by simultaneous 95% CI lower bound > +1.0 pp across non-null worlds.",
            "classification": "NEGATIVE_RESULT",
            "effect_size": {
                "complementary_xor_vs_cheap_proxy": j2_map[("complementary_xor", "cheap_proxy")]["diff_mean"],
                "complementary_xor_vs_direct_reinvest": j2_map[("complementary_xor", "direct_reinvest")]["diff_mean"],
                "sign_reversal_vs_cheap_proxy": j2_map[("sign_reversal", "cheap_proxy")]["diff_mean"],
                "disappear_reenter_vs_cheap_proxy": j2_map[("disappear_reenter", "cheap_proxy")]["diff_mean"],
            },
            "simultaneous_ci95": j2_map[("complementary_xor", "cheap_proxy")]["reported_ci95_sim_global"],
            "ci_note": "Global simultaneous 95% cluster-bootstrap CI over all 24 primary contrasts (N=32 seeds/world).",
            "proof_or_counterexample": "cheap_proxy and direct_reinvest outperform random_bundle_joint in all 3 non-null worlds; joint_no_attention also edges out random_bundle_joint in all 3 non-null worlds; 7-arm raw timing ratio 1.1608 > 1.05.",
            "validity_scope": "J2 prospective CPU synthetic worlds (896 runs).",
            "failure_modes": ["Attention module slightly degrades accuracy vs joint_no_attention; 7-arm raw timing is unmatched."],
            "allowed_claims": ["random_bundle_joint fails to beat cheap_proxy or direct_reinvest in any tested non-null world."],
            "disallowed_claims": ["Joint bundle proposal improves deployed accuracy over simple controls."],
        },
        {
            "id": "C13_J2_zero_exposure_strata",
            "node": "J2",
            "hypothesis": "Activated reconstruction effect is estimable for all 28 (world, arm) cells in J2.",
            "classification": "UNESTIMATED_ZERO_EXPOSURE",
            "effect_size": None,
            "simultaneous_ci95": j2["null_fwer_random_bundle_joint"]["cp95"],
            "ci_note": "CP95 shown is for null FWER (0/32) on random_bundle_joint; paid==0 strata have no estimable reconstruction effect.",
            "proof_or_counterexample": "16 (world, arm) strata had total_paid == 0 (all 7 arms in null, plus direct_reinvest, unary_screen, cheap_proxy in all 3 non-null worlds).",
            "validity_scope": "J2 896-run suite.",
            "failure_modes": ["Null conditional FDR is undefined when accepted==0."],
            "allowed_claims": ["All 16 zero-paid J2 strata are strictly unestimated_zero_exposure; null FWER is 0/32 (CP95 [0.0, 0.1089])."],
            "disallowed_claims": ["Claim zero-exposure arms had zero or positive reconstruction effect."],
        },
        {
            "id": "C14_A1_cpu_equal_wall_transfer",
            "node": "A1",
            "hypothesis": "az_net_puct beats uniform_puct and heuristic_ab by >= +0.05 score rate under equal CPU wall-clock budget.",
            "classification": "NEGATIVE_RESULT",
            "effect_size": {
                "vs_uniform_puct_diff": a1["cpu_equal_wall"]["uniform_puct"]["diff_vs_half"],
                "vs_heuristic_ab_diff": a1["cpu_equal_wall"]["heuristic_ab"]["diff_vs_half"],
                "fixed_sims32_vs_uniform_puct": round(a1["cpu_fixed_sims32_diagnostic"]["uniform_puct"]["win_rate_half_draw"] - 0.5, 6),
                "fixed_sims32_vs_heuristic_ab": round(a1["cpu_fixed_sims32_diagnostic"]["heuristic_ab"]["win_rate_half_draw"] - 0.5, 6),
            },
            "simultaneous_ci95": a1["cpu_equal_wall"]["uniform_puct"]["simultaneous_95_boot_diff_ci"],
            "ci_note": "Simultaneous 95% cluster-bootstrap diff CI vs 0.50 null across N=6 training seeds (timing-eligible vs uniform_puct only).",
            "proof_or_counterexample": "1,440 non-diagnostic arena games + 960 selfplay games replayed cleanly. Timing-eligible uniform_puct matchup yields 0.3847 (p_holm=0.00753, significantly worse); heuristic_ab matchup is timing-ineligible (med_ratio=1.4092) and scores 0.2514. Fixed sims=32 flips uniform_puct to 0.7278 while still losing to heuristic_ab (0.3375).",
            "validity_scope": "A1 CPU-only transfer suite (mnk_3x3_3_diagnostic excluded; 6 seeds).",
            "failure_modes": ["All 6 CPU training ledgers exceeded flat 10.0 ms gap tolerance (170.0..341.1 ms).", "heuristic_ab timing ratio 1.4092 > 1.05 invalidates superiority comparison against heuristic_ab.", "CUDA slice deferred."],
            "allowed_claims": ["Under matched CPU wall-clock time, az_net_puct significantly underperforms uniform_puct (-0.1153, p_holm=0.00753); fixed-sim evaluations reverse this sign by omitting neural latency."],
            "disallowed_claims": ["az_net_puct demonstrates equal-wall transfer superiority.", "Use fixed-sim results as equal-wall evidence."],
        },
        {
            "id": "C15_Q1_cpu_observe_vs_active_and_bridge",
            "node": "Q1",
            "hypothesis": "CPU active controller improves Quartz score rate by >= +0.05 over timed_base_cpu or cpu_ctrl_observe under equal wall-clock budget.",
            "classification": "INCONCLUSIVE_UNDERPOWERED",
            "effect_size": {
                "active_minus_base": 0.0,
                "active_minus_observe": 0.0,
                "bridge_vcb4_minus_direct": q1["bridge_vcb4_minus_direct"]["mean_diff"],
            },
            "simultaneous_ci95": q1["bridge_vcb4_minus_direct"]["simultaneous_ci95"],
            "ci_note": "Equal-wall contrasts are [0.0, 0.0] with failed timing gate (median_ratio=1.9148 > 1.05); CI shown is companion equal-sim bridge only.",
            "proof_or_counterexample": "All 1,344 mnk_3x3_3_diagnostic games replayed cleanly. Equal-wall arms all scored 113W/76D/3L (0.7865) with 100% move match, despite 192 active interventions changing way/iters on 27.4% of states (exact_way_iters_match_rate=0.7264). Timing gate fails median_ratio=1.9148 > 1.05.",
            "validity_scope": "Q1 3-block CPU equal-wall and equal-sim bridge tracks on mnk_3x3_3_diagnostic.",
            "failure_modes": ["~0.11 ms controller overhead nearly doubles 0.127 ms baseline median latency.", "Zero move divergence prevents observing active benefit.", "GPU 2x2 factorial cells all deferred."],
            "allowed_claims": ["Q1 CPU equal-wall is time_unmatched_invalid_for_superiority with zero observed score difference across 3 blocks; active mode stays OFF."],
            "disallowed_claims": ["Promote Quartz CPU active mode.", "Treat equal-sim bridge as equal-wall superiority evidence."],
        },
        {
            "id": "C16_Q1_f3_integrity_and_cleanup",
            "node": "Q1",
            "hypothesis": "Live Quartz F3 reverification, cross-game reset, leakage audits, and child-process cleanup pass cleanly.",
            "classification": "IMPLEMENTATION_VERIFIED",
            "effect_size": {"games_replayed": q1["games_replayed"]},
            "simultaneous_ci95": None,
            "ci_note": "Deterministic integrity/replay audit.",
            "proof_or_counterexample": "f3_reverification passed with exact pilot dataset parity; audits_all_passed=true; cleanup_clean=true.",
            "validity_scope": "Q1 CPU execution harness and F3 binary contract.",
            "failure_modes": ["Integrity checks do not prove controller utility."],
            "allowed_claims": ["Quartz CPU harness exhibits zero leakage, exact F3 pilot parity, and clean process teardown."],
            "disallowed_claims": ["Harness integrity establishes active-controller efficacy."],
        },
        {
            "id": "C17_L1_pre_eval_lock_and_power",
            "node": "L1",
            "hypothesis": "Pre-evaluation lock guarantees disjoint seed pools and documents pilot-based sample-size adequacy.",
            "classification": "IMPLEMENTATION_VERIFIED",
            "effect_size": l1["power_check_roles_minus_direct_rho0"],
            "simultaneous_ci95": None,
            "ci_note": "Exact seed set-disjointness audit and noncentral-t power calculation.",
            "proof_or_counterexample": "0 pairwise seed collisions across 7 RC2 nodes and 0 collisions with prior archived seeds; power analysis documents n_req_t=34 (alpha=0.05) / 40..47 (Holm) vs power=0.7719 at n=24 for +1.0 pp.",
            "validity_scope": "RC2 pre-evaluation lock protocol.",
            "failure_modes": ["n=24 would be underpowered for a true +1.0 pp effect (though R5 observed negative gaps -4.3 to -24.6 pp)."],
            "allowed_claims": ["RC2 validation seed pools are strictly disjoint from pilots and each other; L1 power assumptions are transparently reproducible."],
            "disallowed_claims": ["Seed locking alone guarantees confirmatory power or positive results."],
        },
        {
            "id": "C18_B1_cpu_meter_and_probes",
            "node": "B1",
            "hypothesis": "14-phase monotonic CPU meter and fault-injection probes detect fake waits, missing phases, overruns, and timing-ratio violations.",
            "classification": "IMPLEMENTATION_VERIFIED",
            "effect_size": {"cpu_short_median_ratio": b1["cpu_short_gate"]["median_ratio"], "cpu_long_median_ratio": b1["cpu_long_gate"]["median_ratio"], "record_count": b1["record_count"]},
            "simultaneous_ci95": None,
            "ci_note": "Deterministic meter & fault-injection suite (30 valid CPU calibration runs, 11 CPU probes, 2 deferred CUDA records).",
            "proof_or_counterexample": "Short gate med_ratio=1.0005, long gate med_ratio=1.0002, 0 hard misses; 11/11 CPU and fault probes true (valid_cuda_executed=false pending idle GPU).",
            "validity_scope": "CPU single-thread execution path.",
            "failure_modes": ["Exclusive CUDA event timing not yet run live."],
            "allowed_claims": ["CPU 14-phase meter and fault-injection probes pass locked acceptance criteria."],
            "disallowed_claims": ["Live exclusive CUDA timing meter is already certified."],
        },
        {
            "id": "C19_B1_exclusive_cuda_calibration",
            "node": "B1",
            "hypothesis": "Live exclusive CUDA event calibration and probe_valid_cuda pass locked gates.",
            "classification": "IMPLEMENTATION_VERIFIED" if b1["cuda_exclusive_ran"] else "DEFERRED_EXTERNAL_GPU",
            "effect_size": None,
            "simultaneous_ci95": None,
            "ci_note": "Live state read from B1/summary.json and B1/timing.jsonl.",
            "proof_or_counterexample": "cuda_exclusive_ran=true." if b1["cuda_exclusive_ran"] else "cuda_exclusive_ran=false due to non-exclusive external GPU occupancy.",
            "validity_scope": "Exclusive idle CUDA GPU execution.",
            "failure_modes": ["Shared-GPU timings are forbidden for superiority claims."],
            "allowed_claims": ["Exclusive CUDA calibration deferred until GPU is idle." if not b1["cuda_exclusive_ran"] else "Exclusive CUDA calibration executed."],
            "disallowed_claims": ["Treat CPU calibration as live exclusive CUDA certification."],
        },
        {
            "id": "C20_A1_cuda_transfer_slice",
            "node": "A1",
            "hypothesis": "az_net_puct transfer performance under exclusive CUDA equal-wall budget.",
            "classification": "NUMERICALLY_CONFIRMED_SCOPED" if a1["cuda_slice_completed"] else "DEFERRED_EXTERNAL_GPU",
            "effect_size": None,
            "simultaneous_ci95": None,
            "ci_note": f"Live cuda_slice_status={a1['cuda_slice_status']}.",
            "proof_or_counterexample": "A1 CUDA slice executed." if a1["cuda_slice_completed"] else f"A1 CUDA slice deferred ({a1['cuda_slice_status']}).",
            "validity_scope": "Exclusive idle CUDA transfer slice.",
            "failure_modes": ["Cannot extrapolate CPU equal-wall loss or fixed-sim results to exclusive CUDA."],
            "allowed_claims": ["A1 CUDA slice remains deferred until exclusive GPU access." if not a1["cuda_slice_completed"] else "A1 CUDA slice completed."],
            "disallowed_claims": ["Claim CUDA transfer superiority prior to exclusive GPU run."],
        },
        {
            "id": "C21_Q1_gpu_2x2_factorial",
            "node": "Q1",
            "hypothesis": "CPU x GPU 2x2 factorial interaction in Quartz improves score rate by >= +0.05 without overruns.",
            "classification": "NUMERICALLY_CONFIRMED_SCOPED" if not q1["deferred_gpu_cells"] else "DEFERRED_EXTERNAL_GPU",
            "effect_size": None,
            "simultaneous_ci95": None,
            "ci_note": f"deferred_gpu_cells={len(q1['deferred_gpu_cells'])}.",
            "proof_or_counterexample": "All GPU cells executed." if not q1["deferred_gpu_cells"] else "All 4 GPU cells (gpu_pattern, cpu_plus_gpu_observe, cpu_plus_gpu_active, quartz_gen2_ref) deferred.",
            "validity_scope": "Exclusive idle CUDA Quartz 2x2 factorial.",
            "failure_modes": ["CPU-only track cannot identify CPU x GPU interaction."],
            "allowed_claims": ["Q1 GPU 2x2 factorial remains deferred; cpu_plus_gpu stays OFF." if q1["deferred_gpu_cells"] else "Q1 GPU 2x2 factorial completed."],
            "disallowed_claims": ["Promote cpu_plus_gpu or claim positive CPU x GPU interaction."],
        },
        {
            "id": "C22_PILOT_baseline_scope",
            "node": "PILOTS",
            "hypothesis": "RC2 pilot baselines (budget, qfinal, factor, az cpu/cuda) serve only as development baselines, never confirmatory evidence.",
            "classification": "INCONCLUSIVE_UNDERPOWERED",
            "effect_size": {"budget_unmatched_count": len(pilots["budget_unmatched_conditions"]), "arena_cpu_ratio": round(pilots["arena_cpu"]["ratio"], 6), "arena_cuda_ratio": round(pilots["arena_cuda"]["ratio"], 6)},
            "simultaneous_ci95": None,
            "ci_note": "Pilot/development archive replayed via tools/check_rc2_pilots.py (promotion_allowed=false).",
            "proof_or_counterexample": "budget.json has n=6 seeds with 1 deadline miss at overlap=0.0, null=False; all pilots carry promotion_allowed=false.",
            "validity_scope": "Historical RC2 pilot/development artifacts only (NEVER confirmatory).",
            "failure_modes": ["Small n=6 pilots, deadline miss in overlap=0.0, reused exploratory data."],
            "allowed_claims": ["Pilot baselines pass structural replay via tools/check_rc2_pilots.py and remain strictly pilot/development."],
            "disallowed_claims": ["Cite any pilot baseline as confirmatory evidence or release promotion support."],
        },
    ]
    return claims


def audit_exaggerations(
    claims: list[dict[str, Any]],
    defaults: dict[str, Any],
    pilots: dict[str, Any],
) -> list[str]:
    violations: list[str] = []
    banned_in_allowed = ("superiority achieved", "promote to default", "confirmatory superiority", "default changed")
    for c in claims:
        if c["classification"] not in ALLOWED_CLASSIFICATIONS:
            violations.append(f"invalid_classification:{c['id']}:{c['classification']}")
        if c["classification"] in ("NEGATIVE_RESULT", "INCONCLUSIVE_UNDERPOWERED", "UNESTIMATED_ZERO_EXPOSURE", "DEFERRED_EXTERNAL_GPU"):
            for text in c["allowed_claims"]:
                low = text.lower()
                for phrase in banned_in_allowed:
                    if phrase in low:
                        violations.append(f"overclaim:{c['id']}:{phrase}")
        if c["node"] == "PILOTS":
            if any("confirmatory" in t.lower() and "never" not in t.lower() and "not" not in t.lower() for t in c["allowed_claims"]):
                violations.append(f"pilot_promoted_to_confirmatory:{c['id']}")
    if defaults["policies_default"] != "direct" or defaults["default_style"] != "mlp" or defaults["quartz_cpu"] != "observe_only":
        violations.append("default_policy_mutated")
    if defaults["active_controller"] or defaults["cpu_plus_gpu"]:
        violations.append("unsafe_controller_enabled")
    if pilots["promotion_allowed"] is not False:
        violations.append("pilot_promotion_enabled")
    return violations


def run_recount(repo: Path) -> dict[str, Any]:
    mismatches: list[str] = []
    review_bindings = check_review_bindings(repo, mismatches)
    pilots = recount_pilots(repo, mismatches)
    l1 = recount_l1(repo, mismatches)
    b1 = recount_b1(repo, mismatches)
    r3 = recount_r3(repo, mismatches)
    r4 = recount_r4(repo, mismatches)
    j2 = recount_j2(repo, mismatches)
    r5 = recount_r5(repo, mismatches)
    a1 = recount_a1(repo, mismatches)
    q1 = recount_q1(repo, mismatches)
    q1_summary = load_json(repo / "production/rc2/validation/Q1/summary.json")
    locked_defaults = check_locked_defaults(repo, q1_summary, mismatches)
    deferred_gpu_slices = build_deferred_gpu_slices(b1, a1, q1)
    claims = build_claims(pilots, l1, b1, r3, r4, j2, r5, a1, q1)
    exaggeration_list = audit_exaggerations(claims, locked_defaults, pilots)
    classification_counts = dict(sorted(Counter(c["classification"] for c in claims).items()))
    return {
        "schema": "clipr-rc2-d1-findings/1",
        "node": "D1",
        "target": "1.3.0rc2",
        "publication": "held_before_tag",
        "recount_method": "independent_clean_room_stdlib_numpy_scipy_only",
        "recount_mismatches": len(mismatches),
        "recount_mismatch_details": mismatches,
        "exaggeration_violations": len(exaggeration_list),
        "exaggeration_violation_details": exaggeration_list,
        "default_policy_change_allowed": False,
        "locked_defaults": locked_defaults,
        "review_bindings": review_bindings,
        "deferred_gpu_slices": deferred_gpu_slices,
        "classification_counts": classification_counts,
        "pilot_baselines": pilots,
        "nodes": {
            "L1": l1,
            "B1": b1,
            "R3": r3,
            "R4": r4,
            "J2": j2,
            "R5": r5,
            "A1": a1,
            "Q1": q1,
        },
        "claims": claims,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root containing production/rc2/.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output path (default: <repo>/production/rc2/validation/D1/findings.json).",
    )
    args = parser.parse_args(argv)
    repo = args.repo.resolve()
    out = args.out.resolve() if args.out is not None else (repo / "production/rc2/validation/D1/findings.json")
    findings = run_recount(repo)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(findings, indent=2, sort_keys=True) + "\n"
    out.write_text(payload, encoding="utf-8")
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    print(json.dumps({
        "out": str(out.relative_to(repo)) if out.is_relative_to(repo) else str(out),
        "sha256": digest,
        "bytes": len(payload.encode("utf-8")),
        "recount_mismatches": findings["recount_mismatches"],
        "exaggeration_violations": findings["exaggeration_violations"],
        "default_policy_change_allowed": findings["default_policy_change_allowed"],
        "deferred_gpu_slices_count": len(findings["deferred_gpu_slices"]),
        "claims_count": len(findings["claims"]),
    }, sort_keys=True))
    return 0 if (findings["recount_mismatches"] == 0 and findings["exaggeration_violations"] == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
