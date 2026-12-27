"""RC2 L1 pre-evaluation lock generator and validator.

Builds a deterministic, byte-identical JSON lock at
``production/rc2/validation/L1/lock.json`` containing:
- Programmatic prior-seed extraction across historical node, evidence, pilot,
  design, summary, and study source records.
- Disjoint fresh seed pools in ``44010000..44089999`` (plus Q1 bootstrap seed
  ``44009999``) with collision checks against all prior seeds, v1 confirm range
  ``9001..9128``, pairwise reserved sub-ranges, and derived offsets.
- Empirical paired-difference variance from ``production/rc2/pilots/budget.json``
  and exact paired z / noncentral-t power and sample-size calculations for
  alpha=0.05, power=0.90, plus realized-variance inconclusive rules.
- Fixed budgets, timing validity gates, 14-phase Section 5 cost accounting list,
  multiplicity controls, R4 identifiability thresholds, environment versions,
  input/script SHA-256 digests, and ``docs/rc2_ko.md`` review rationale.

Does not modify ``plan.json``, ``review.json``, defaults, or any historical file.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import lzma
import math
import os
import platform
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from clipr_net import __version__ as clipr_version
from clipr_net import policies
from studies.rc2 import LOCK_RELPATH, LOCK_SCHEMA

REPO_ROOT = Path(__file__).resolve().parents[2]
HISTORICAL_QUARTZ_SHA256 = (
    "09b2386a8388a69db069e0b10e6330c91f0c245d798044881b6e0794c8640400"
)
HISTORICAL_QUARTZ_BYTES = 32090888
V1_CONFIRM_RANGE = (9001, 9128)
MAIN_BLOCK_RANGE = (44010000, 44089999)
Q1_BOOTSTRAP_SEED = 44009999

SHORT_BUDGET_MS = 350.0
LONG_BUDGET_MS = 700.0
INVALID_TIMING_LABEL = "time_unmatched_invalid_for_superiority"

ALPHA = 0.05
TARGET_POWER = 0.90
DELTA_MIN_ACC_PP = 0.01  # +1.0 pp simultaneously vs every simple control (R5/J2)
DELTA_MIN_SCORE_RATE = 0.05  # +0.05 score-rate margin (A1/Q1)
BOOTSTRAP_RESAMPLES = 4000

R4_THRESHOLDS: dict[str, float] = {
    "null_fdr_max": 0.05,
    "subspace_frobenius_max": 0.25,
    "intervention_sign_acc_min": 0.90,
    "jacobian_cond_max": 10.0,
    "quad_equiv_tol_max": 1e-12,
}

# Exact 14-phase Section 5 cost list from docs/rc2_ko.md line 44.
SECTION5_COST_PHASES: tuple[dict[str, str], ...] = (
    {"index": "1", "key": "initialization", "ko": "초기화", "detail": "model/runtime/state init"},
    {"index": "2", "key": "encoding", "ko": "인코딩", "detail": "observation and context encoding"},
    {"index": "3", "key": "proposal_and_alignment", "ko": "후보 제안·정렬", "detail": "candidate proposal and alignment"},
    {"index": "4", "key": "graph_and_restoration", "ko": "그래프와 복원", "detail": "latent graph pass and restoration"},
    {"index": "5", "key": "cross_fit_and_backprop", "ko": "교차 적합과 역전파", "detail": "cross-fitting, forward, backward, optimizer"},
    {"index": "6", "key": "search", "ko": "탐색", "detail": "tree/rollout/MCTS search"},
    {"index": "7", "key": "control", "ko": "제어", "detail": "controller call and gating"},
    {"index": "8", "key": "cache", "ko": "캐시", "detail": "memo lookup, insertion, eviction"},
    {"index": "9", "key": "switching", "ko": "전환", "detail": "mode/arm/device switching"},
    {"index": "10", "key": "reactivation", "ko": "재활성화", "detail": "re-audit and lease reactivation"},
    {"index": "11", "key": "transfer_h2d_d2h", "ko": "전송", "detail": "H2D and D2H memory/IPC transfers"},
    {"index": "12", "key": "synchronization", "ko": "동기화", "detail": "CUDA event and process synchronization"},
    {"index": "13", "key": "final_feedback_processing", "ko": "마지막 피드백 처리", "detail": "drain of mature delayed receipts"},
    {"index": "14", "key": "evaluation", "ko": "평가", "detail": "evaluation pass and diagnostics"},
)

INPUT_HASH_PATHS: tuple[str, ...] = (
    "production/rc2/plan.json",
    "docs/rc2_ko.md",
    "production/rc2/pilots/budget.json",
    "production/rc2/pilots/roles.json",
    "production/rc2/pilots/jmodel.json",
    "production/rc2/pilots/factor/parity.json",
    "production/rc2/pilots/factor/games.json.gz",
    "production/rc2/pilots/factor/four_way.csv",
    "production/rc2/pilots/qfinal/controller.json",
    "production/rc2/pilots/qfinal/rollouts.json",
    "production/rc2/pilots/az/selfplay_lock.json",
    "production/rc2/pilots/az/wall_cpu.json",
    "production/rc2/pilots/az/wall_cuda.json",
    "studies/production/design.json",
    "studies/arch/autonomous_roles.py",
    "studies/arch/role_budget.py",
    "studies/joint/prospective.py",
    "studies/games/az_general.py",
    "studies/games/quartz_cpu.py",
    "studies/games/quartz_gpu.py",
    "studies/games/quartz_2x2.py",
    "tools/check_rc2_plan.py",
    "tools/check_rc2_pilots.py",
    "studies/rc2/lock_protocol.py",
)

_SEED_KEY_TERMS = ("seed", "bootstrap", "rng", "arena_base", "opp_base", "probe_base", "block_base")
_SEED_LINE_RE = re.compile(
    r"(?i)(?:seed|rng|bootstrap|arena_base|opp_base|probe_base|block_base)[^\n]{0,120}"
)
_RANGE_RE = re.compile(r"range\(\s*(\d[\d_]*)\s*,\s*(\d[\d_]*)\s*(?:,\s*\d+\s*)?\)")
_INT_RE = re.compile(r"\b(\d[\d_]{3,11})\b")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def _extract_from_json_obj(obj: Any, key: str, out: set[int]) -> None:
    if isinstance(obj, bool):
        return
    kl = key.lower()
    is_seed_key = any(term in kl for term in _SEED_KEY_TERMS)
    if isinstance(obj, int):
        if is_seed_key and obj >= 0:
            out.add(obj)
        return
    if isinstance(obj, list):
        if (
            is_seed_key
            and len(obj) == 2
            and all(type(item) is int for item in obj)
            and 0 <= obj[0] <= obj[1]
            and (obj[1] - obj[0]) <= 10000
        ):
            out.update(range(obj[0], obj[1] + 1))
        else:
            for item in obj:
                _extract_from_json_obj(item, key, out)
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _extract_from_json_obj(v, str(k), out)


def _extract_from_bytes(raw: bytes, out: set[int]) -> None:
    try:
        parsed = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError):
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                _extract_from_json_obj(json.loads(line), "", out)
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
        return
    _extract_from_json_obj(parsed, "", out)


def _extract_from_py(text: str, out: set[int]) -> None:
    for match in _SEED_LINE_RE.finditer(text):
        snippet = match.group(0)
        for r_match in _RANGE_RE.finditer(snippet):
            lo = int(r_match.group(1).replace("_", ""))
            hi = int(r_match.group(2).replace("_", ""))
            if 0 <= lo < hi and (hi - lo) <= 10000:
                out.update(range(lo, hi))
        for n_match in _INT_RE.finditer(snippet):
            out.add(int(n_match.group(1).replace("_", "")))


def extract_prior_seeds(root: Path = REPO_ROOT) -> tuple[set[int], dict[str, Any]]:
    """Extract all prior seed integers across historical records and study scripts."""
    all_seeds: set[int] = set()
    by_source: dict[str, dict[str, Any]] = {}

    def record(name: str, seeds: set[int], file_count: int) -> None:
        all_seeds.update(seeds)
        ordered = sorted(seeds)
        by_source[name] = {
            "files": file_count,
            "count": len(ordered),
            "min": ordered[0] if ordered else None,
            "max": ordered[-1] if ordered else None,
        }

    # 1. production/nodes/*.json
    s_nodes: set[int] = set()
    node_files = sorted(root.glob("production/nodes/*.json"))
    for fp in node_files:
        _extract_from_json_obj(json.loads(fp.read_text(encoding="utf-8")), "", s_nodes)
    record("production_nodes_json", s_nodes, len(node_files))

    # 2. production/evidence/** (json and xz)
    s_ev: set[int] = set()
    ev_files = [
        fp
        for fp in sorted(root.glob("production/evidence/**/*"))
        if fp.is_file() and fp.suffix in (".json", ".xz")
    ]
    for fp in ev_files:
        if fp.suffix == ".json":
            _extract_from_bytes(fp.read_bytes(), s_ev)
        else:
            _extract_from_bytes(lzma.decompress(fp.read_bytes()), s_ev)
    record("production_evidence_json_xz", s_ev, len(ev_files))

    # 3. production/rc2/pilots/** (json, gz, xz)
    s_pilots: set[int] = set()
    pilot_files = [
        fp
        for fp in sorted(root.glob("production/rc2/pilots/**/*"))
        if fp.is_file() and fp.suffix in (".json", ".gz", ".xz")
    ]
    for fp in pilot_files:
        raw = fp.read_bytes()
        if fp.suffix == ".gz":
            raw = gzip.decompress(raw)
        elif fp.suffix == ".xz":
            raw = lzma.decompress(raw)
        _extract_from_bytes(raw, s_pilots)
    record("production_rc2_pilots", s_pilots, len(pilot_files))

    # 4. studies/production/design.json (includes v1 confirm range 9001..9128)
    s_design: set[int] = set()
    design_fp = root / "studies/production/design.json"
    design_obj = json.loads(design_fp.read_text(encoding="utf-8"))
    _extract_from_json_obj(design_obj, "", s_design)
    lo, hi = design_obj["decision"]["seeds"]
    s_design.update(range(lo, hi + 1))
    record("studies_production_design_json", s_design, 1)

    # 5. studies/az*/summary.json
    s_az: set[int] = set()
    az_files = sorted(root.glob("studies/az*/summary.json"))
    for fp in az_files:
        _extract_from_bytes(fp.read_bytes(), s_az)
    record("studies_az_summaries", s_az, len(az_files))

    # 6. existing studies/**/*.py excluding studies/rc2/
    s_py: set[int] = set()
    py_files = [
        fp
        for fp in sorted(root.glob("studies/**/*.py"))
        if "studies/rc2/" not in fp.relative_to(root).as_posix()
    ]
    for fp in py_files:
        _extract_from_py(fp.read_text(encoding="utf-8", errors="ignore"), s_py)
    record("studies_python_sources", s_py, len(py_files))

    # Always assert v1 confirm range is explicitly covered.
    v1_set = set(range(V1_CONFIRM_RANGE[0], V1_CONFIRM_RANGE[1] + 1))
    all_seeds |= v1_set

    ordered = sorted(all_seeds)
    digest = sha256_bytes(json.dumps(ordered, separators=(",", ":")).encode("ascii"))
    summary = {
        "sources": by_source,
        "v1_confirm_range": list(V1_CONFIRM_RANGE),
        "v1_confirm_range_count": len(v1_set),
        "total_unique_prior_seeds": len(ordered),
        "min_prior_seed": ordered[0],
        "max_prior_seed": ordered[-1],
        "prior_seeds_sha256": digest,
        "prior_seeds_in_main_block_44010000_44089999": sorted(
            x for x in ordered if MAIN_BLOCK_RANGE[0] <= x <= MAIN_BLOCK_RANGE[1]
        ),
        "prior_seed_equals_q1_bootstrap_44009999": Q1_BOOTSTRAP_SEED in all_seeds,
    }
    return all_seeds, summary


def _range_list(start: int, count: int) -> list[int]:
    return list(range(start, start + count))


def build_seed_pools() -> dict[str, Any]:
    """Construct completely disjoint fresh seed pools in 44010000..44089999 (+ Q1 bootstrap)."""
    q1_blocks = []
    for b in range(3):
        off = b * 100
        q1_blocks.append(
            {
                "block": b,
                "controller_data_seed": 44070101 + b,
                "controller_train_seed": 44070201 + b,
                "gpu_model_train_seed": 44070301 + b,
                "arena_base": 44071001 + off,
                "arena_count": 64,
                "opponent_base": 44072001 + off,
                "opponent_count": 64,
                "probe_base": 44073001 + off,
                "probe_count": 64,
                "reset_base": 44074001 + off,
                "reset_count": 64,
                "withdraw_base": 44075001 + off,
                "withdraw_count": 64,
            }
        )

    return {
        "main_block_range": list(MAIN_BLOCK_RANGE),
        "derived_offset_policy": {
            "role_stream_offset": 1_000_000,
            "role_eval_offset": 2_000_000,
            "role_init_offset": 3_000_000,
            "note": "R3 and R5 base ranges are disjoint, so +1M/+2M/+3M offsets remain pairwise disjoint and above max prior seed.",
        },
        "B1": {
            "reserved_range": [44010000, 44019999],
            "warmup_seed": 44010000,
            "cpu_calibration_seeds": _range_list(44010001, 8),
            "cuda_calibration_seeds": _range_list(44010101, 8),
            "fault_injection_seeds": _range_list(44010201, 16),
        },
        "R3": {
            "reserved_range": [44020000, 44029999],
            "warmup_seed": 44020000,
            "train_seeds": _range_list(44020001, 24),
            "hidden_context_seeds": _range_list(44021001, 24),
            "order_permutation_seeds": _range_list(44022001, 24),
        },
        "R4": {
            "reserved_range": [44030000, 44039999],
            "cluster_seeds": _range_list(44030001, 24),
            "alignment_split_seeds": _range_list(44031001, 24),
            "unseen_rotation_seeds": _range_list(44032001, 24),
            "intervention_seeds": _range_list(44033001, 24),
            "null_control_seeds": _range_list(44034001, 24),
            "coincident_axis_seeds": _range_list(44035001, 24),
            "fourth_moment_witness_seeds": _range_list(44036001, 24),
        },
        "J2": {
            "reserved_range": [44040000, 44049999],
            "mixed_seeds": _range_list(44040001, 32),
            "null_seeds": _range_list(44041001, 32),
            "complementary_seeds": _range_list(44042001, 32),
            "reverse_seeds": _range_list(44043001, 32),
            "recovery_seeds": _range_list(44044001, 32),
            "indep_control_seeds": _range_list(44045001, 32),
            "bootstrap_seed": 44049999,
        },
        "R5": {
            "reserved_range": [44050000, 44059999],
            "cluster_seeds": _range_list(44050001, 24),
            "short_budget_order_seed": 44059001,
            "long_budget_order_seed": 44059002,
            "bootstrap_seed": 44059999,
        },
        "A1": {
            "reserved_range": [44060000, 44069999],
            "cpu_train_seeds": _range_list(44060001, 6),
            "cpu_eval_seeds": _range_list(44061001, 6),
            "cuda_train_seeds": _range_list(44062001, 4),
            "cuda_eval_seeds": _range_list(44063001, 4),
            "opening_sample_seeds": _range_list(44064001, 5),
            "diagnostic_excluded_seed": 44069001,
            "bootstrap_seed": 44069999,
        },
        "Q1": {
            "reserved_range": [44070000, 44089999],
            "blocks": q1_blocks,
            "transposition_pair_seeds": _range_list(44080001, 12),
            "transposition_block_seeds": {
                "block_0": _range_list(44081001, 12),
                "block_1": _range_list(44082001, 12),
                "block_2": _range_list(44083001, 12),
            },
            "bootstrap_seed": Q1_BOOTSTRAP_SEED,
        },
    }


def _collect_allocated_seeds(pools: dict[str, Any]) -> tuple[dict[str, set[int]], set[int]]:
    """Expand every explicit seed and reserved sub-range per node, checking internal uniqueness."""
    per_node: dict[str, set[int]] = {}
    expanded_with_offsets: set[int] = set()

    for node in ("B1", "R3", "R4", "J2", "R5", "A1", "Q1"):
        spec = pools[node]
        lo, hi = spec["reserved_range"]
        if not (MAIN_BLOCK_RANGE[0] <= lo <= hi <= MAIN_BLOCK_RANGE[1]):
            raise ValueError(f"{node} reserved_range outside main block")
        node_seeds: set[int] = set()

        def add_one(val: int, allow_outside_node_range: bool = False) -> None:
            if not allow_outside_node_range and not (lo <= val <= hi):
                raise ValueError(f"{node} seed {val} outside {lo}..{hi}")
            if val in node_seeds:
                raise ValueError(f"duplicate seed {val} within {node}")
            node_seeds.add(val)

        if node == "Q1":
            for blk in spec["blocks"]:
                for k in ("controller_data_seed", "controller_train_seed", "gpu_model_train_seed"):
                    add_one(blk[k])
                for base_k, cnt_k in (
                    ("arena_base", "arena_count"),
                    ("opponent_base", "opponent_count"),
                    ("probe_base", "probe_count"),
                    ("reset_base", "reset_count"),
                    ("withdraw_base", "withdraw_count"),
                ):
                    for s in range(blk[base_k], blk[base_k] + blk[cnt_k]):
                        add_one(s)
            for s in spec["transposition_pair_seeds"]:
                add_one(s)
            for seq in spec["transposition_block_seeds"].values():
                for s in seq:
                    add_one(s)
            add_one(spec["bootstrap_seed"], allow_outside_node_range=True)
        else:
            for k, v in spec.items():
                if k == "reserved_range":
                    continue
                if isinstance(v, int):
                    add_one(v)
                elif isinstance(v, list):
                    for s in v:
                        add_one(s)
                else:
                    raise ValueError(f"unexpected field {node}.{k}")

        per_node[node] = node_seeds
        expanded_with_offsets.update(node_seeds)
        if node in ("R3", "R5"):
            for off in (1_000_000, 2_000_000, 3_000_000):
                for s in node_seeds:
                    expanded_with_offsets.add(s + off)

    # Check pairwise disjointness across reserved ranges and allocated sets.
    nodes = list(per_node)
    for i, n1 in enumerate(nodes):
        lo1, hi1 = pools[n1]["reserved_range"]
        for n2 in nodes[i + 1 :]:
            lo2, hi2 = pools[n2]["reserved_range"]
            if not (hi1 < lo2 or hi2 < lo1):
                raise ValueError(f"overlapping reserved ranges: {n1} and {n2}")
            overlap = per_node[n1] & per_node[n2]
            if overlap:
                raise ValueError(f"overlapping seeds between {n1} and {n2}: {sorted(overlap)[:5]}")

    return per_node, expanded_with_offsets


def audit_seed_disjointness(pools: dict[str, Any], prior_seeds: set[int]) -> dict[str, Any]:
    per_node, expanded = _collect_allocated_seeds(pools)
    v1_range = set(range(V1_CONFIRM_RANGE[0], V1_CONFIRM_RANGE[1] + 1))
    all_allocated = set().union(*per_node.values())

    prior_collisions = sorted(all_allocated & prior_seeds)
    offset_collisions = sorted(expanded & prior_seeds)
    v1_collisions = sorted(expanded & v1_range)
    if prior_collisions or offset_collisions or v1_collisions:
        raise ValueError(
            f"seed collision detected: prior={prior_collisions[:5]} "
            f"offset={offset_collisions[:5]} v1={v1_collisions[:5]}"
        )
    # Verify reserved block itself is clean of prior seeds and v1 confirm range.
    block_collisions = sorted(x for x in prior_seeds | v1_range if MAIN_BLOCK_RANGE[0] <= x <= MAIN_BLOCK_RANGE[1])
    if block_collisions:
        raise ValueError(f"prior seeds inside reserved main block: {block_collisions[:5]}")
    if Q1_BOOTSTRAP_SEED in prior_seeds or Q1_BOOTSTRAP_SEED in v1_range:
        raise ValueError("Q1 bootstrap seed collides with prior seeds")

    return {
        "disjoint_from_all_prior_seeds": True,
        "disjoint_from_v1_confirm_9001_9128": True,
        "pairwise_node_disjoint": True,
        "derived_offsets_checked": [1_000_000, 2_000_000, 3_000_000],
        "prior_collision_count": 0,
        "offset_collision_count": 0,
        "v1_collision_count": 0,
        "main_block_prior_collision_count": 0,
        "total_explicit_seeds": len(all_allocated),
        "per_node_explicit_counts": {k: len(v) for k, v in per_node.items()},
        "seed_pools_sha256": sha256_bytes(canonical_json_bytes(pools)),
    }


def _paired_z_n(sd: float, delta: float, alpha: float, power: float) -> int:
    z_a = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_b = float(stats.norm.ppf(power))
    return int(math.ceil(((z_a + z_b) * sd / delta) ** 2))


def _paired_t_power(n: int, sd: float, delta: float, alpha: float) -> float:
    df = n - 1
    crit = float(stats.t.ppf(1.0 - alpha / 2.0, df))
    ncp = math.sqrt(n) * delta / sd
    upper_tail = float(stats.nct.sf(crit, df, ncp))
    # Use symmetry P(T_{df, ncp} < -crit) = P(T_{df, -ncp} > crit); avoids SciPy nct.cdf NaN at large ncp.
    lower_tail = float(stats.nct.sf(crit, df, -ncp))
    power = min(1.0, upper_tail + lower_tail)
    if not math.isfinite(power):
        raise ValueError(f"non-finite power for n={n}, sd={sd}, delta={delta}, alpha={alpha}")
    return power


def _paired_t_n(sd: float, delta: float, alpha: float, power: float, max_n: int = 50000) -> int:
    for n in range(2, max_n + 1):
        if _paired_t_power(n, sd, delta, alpha) >= power:
            return n
    raise ValueError("sample size exceeded max_n")


def _paired_t_mde(n: int, sd: float, alpha: float, power: float) -> float:
    lo, hi = 0.0, 20.0 * sd
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _paired_t_power(n, sd, mid, alpha) >= power:
            hi = mid
        else:
            lo = mid
    return hi


def compute_pilot_variance_and_power(root: Path = REPO_ROOT) -> dict[str, Any]:
    """Derive empirical paired-difference SDs and exact power/sample sizes from budget.json."""
    budget = json.loads((root / "production/rc2/pilots/budget.json").read_text(encoding="utf-8"))
    rows = budget["rows"]
    if len(rows) != 72:
        raise ValueError(f"expected 72 rows in pilot budget.json, got {len(rows)}")

    groups: dict[tuple[float, bool, int], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        groups[(float(row["overlap"]), bool(row["null"]), int(row["seed"]))][row["model"]] = row

    summary_map = {(float(s["overlap"]), bool(s["null"])): s for s in budget["summary"]}
    contrasts = (("roles", "direct"), ("roles", "quadratic"), ("quadratic", "direct"))
    conditions = sorted({k[:2] for k in groups})

    records: list[dict[str, Any]] = []
    primary_focus: dict[str, Any] = {}
    worst_case_roles_sd = 0.0
    worst_case_matched_roles_sd = 0.0
    worst_case_label = ""
    worst_case_matched_label = ""

    for overlap, null in conditions:
        seeds = sorted(k[2] for k in groups if k[:2] == (overlap, null))
        smeta = summary_map[(overlap, null)]
        for arm_a, arm_b in contrasts:
            diffs = np.array(
                [groups[(overlap, null, s)][arm_a]["accuracy"] - groups[(overlap, null, s)][arm_b]["accuracy"] for s in seeds],
                dtype=np.float64,
            )
            n_pilot = int(diffs.size)
            df_pilot = n_pilot - 1
            mean = float(diffs.mean())
            sd = float(diffs.std(ddof=1))
            sd_upper_95 = float(sd * math.sqrt(df_pilot / float(stats.chi2.ppf(0.05, df_pilot))))
            n_z = _paired_z_n(sd, DELTA_MIN_ACC_PP, ALPHA, TARGET_POWER)
            n_t = _paired_t_n(sd, DELTA_MIN_ACC_PP, ALPHA, TARGET_POWER)
            n_t_holm2 = _paired_t_n(sd, DELTA_MIN_ACC_PP, ALPHA / 2.0, TARGET_POWER)
            n_t_holm4 = _paired_t_n(sd, DELTA_MIN_ACC_PP, ALPHA / 4.0, TARGET_POWER)
            n_t_sd_u95 = _paired_t_n(sd_upper_95, DELTA_MIN_ACC_PP, ALPHA, TARGET_POWER)
            entry = {
                "overlap": overlap,
                "null": null,
                "pilot_matched_timing": bool(smeta["matched"]),
                "pilot_deadline_misses": int(smeta["misses"]),
                "contrast": f"{arm_a}_minus_{arm_b}",
                "n_pilot_seeds": n_pilot,
                "paired_mean": round(mean, 8),
                "paired_sd": round(sd, 8),
                "paired_min": round(float(diffs.min()), 8),
                "paired_max": round(float(diffs.max()), 8),
                "sd_chi2_upper_95": round(sd_upper_95, 8),
                "n_req_z_alpha005_pow090": n_z,
                "n_req_t_alpha005_pow090": n_t,
                "n_req_t_holm2_pow090": n_t_holm2,
                "n_req_t_holm4_pow090": n_t_holm4,
                "n_req_t_sd_upper95_pow090": n_t_sd_u95,
                "power_at_n24_t": round(_paired_t_power(24, sd, DELTA_MIN_ACC_PP, ALPHA), 6),
                "power_at_n32_t": round(_paired_t_power(32, sd, DELTA_MIN_ACC_PP, ALPHA), 6),
                "mde_at_n24_pow090": round(_paired_t_mde(24, sd, ALPHA, TARGET_POWER), 6),
                "mde_at_n32_pow090": round(_paired_t_mde(32, sd, ALPHA, TARGET_POWER), 6),
            }
            records.append(entry)
            if not null and overlap in (0.0, 0.7) and arm_a == "roles":
                key = f"overlap_{overlap}_{arm_a}_minus_{arm_b}"
                primary_focus[key] = entry
                if sd > worst_case_roles_sd:
                    worst_case_roles_sd = sd
                    worst_case_label = key
                if smeta["matched"] and sd > worst_case_matched_roles_sd:
                    worst_case_matched_roles_sd = sd
                    worst_case_matched_label = key

    # Non-accuracy game margin sensitivity (A1/Q1: delta_min = +0.05 score rate).
    game_margin_sensitivity = {
        "delta_min_score_rate": DELTA_MIN_SCORE_RATE,
        "alpha_two_sided": ALPHA,
        "target_power": TARGET_POWER,
        "A1_cpu_n6_mde_in_sd_units": round(_paired_t_mde(6, 1.0, ALPHA, TARGET_POWER), 4),
        "A1_cuda_n4_mde_in_sd_units": round(_paired_t_mde(4, 1.0, ALPHA, TARGET_POWER), 4),
        "Q1_blocks_n3_mde_in_sd_units": round(_paired_t_mde(3, 1.0, ALPHA, TARGET_POWER), 4),
        "Q1_paired_games_n192_bernoulli_worst_case_se": round(0.5 / math.sqrt(192), 6),
        "disclosure": (
            "A1 (N=6 CPU, N=4 CUDA train seeds) and Q1 (3 seed blocks x 64 paired games) "
            "require paired cluster-bootstrap CIs; if between-seed SD exceeds MDE-permitted SD "
            "at delta_min=0.05, classify strictly as inconclusive rather than expanding post hoc."
        ),
    }

    return {
        "pilot_source": "production/rc2/pilots/budget.json",
        "pilot_rows": len(rows),
        "alpha_two_sided": ALPHA,
        "target_power": TARGET_POWER,
        "delta_min_accuracy_pp": DELTA_MIN_ACC_PP,
        "formula_z": "n = ceil(((z_{1 - alpha/2} + z_{power}) * sd / delta_min)^2)",
        "formula_t": "smallest n >= 2 with P(|T_{n-1, sqrt(n)*delta_min/sd}| > t_{1 - alpha/2, n-1}) >= power",
        "z_quantiles": {
            "z_1_minus_alpha_over_2": round(float(stats.norm.ppf(1.0 - ALPHA / 2.0)), 6),
            "z_power": round(float(stats.norm.ppf(TARGET_POWER)), 6),
        },
        "primary_focus_roles_contrasts": primary_focus,
        "all_conditions": records,
        "worst_case_roles_overlap0_or_07": {
            "contrast": worst_case_label,
            "paired_sd": round(worst_case_roles_sd, 8),
            "n_req_z": _paired_z_n(worst_case_roles_sd, DELTA_MIN_ACC_PP, ALPHA, TARGET_POWER),
            "n_req_t": _paired_t_n(worst_case_roles_sd, DELTA_MIN_ACC_PP, ALPHA, TARGET_POWER),
            "power_at_n24_t": round(_paired_t_power(24, worst_case_roles_sd, DELTA_MIN_ACC_PP, ALPHA), 6),
            "power_at_n32_t": round(_paired_t_power(32, worst_case_roles_sd, DELTA_MIN_ACC_PP, ALPHA), 6),
            "note": "Pilot overlap=0.0 had 1 deadline miss (unmatched); N=24 is slightly below 90% power under worst-case unmatched SD, so realized-variance inconclusive gating is mandatory.",
        },
        "worst_case_matched_roles_overlap07": {
            "contrast": worst_case_matched_label,
            "paired_sd": round(worst_case_matched_roles_sd, 8),
            "n_req_z": _paired_z_n(worst_case_matched_roles_sd, DELTA_MIN_ACC_PP, ALPHA, TARGET_POWER),
            "n_req_t": _paired_t_n(worst_case_matched_roles_sd, DELTA_MIN_ACC_PP, ALPHA, TARGET_POWER),
            "power_at_n24_t": round(_paired_t_power(24, worst_case_matched_roles_sd, DELTA_MIN_ACC_PP, ALPHA), 6),
            "power_at_n32_t": round(_paired_t_power(32, worst_case_matched_roles_sd, DELTA_MIN_ACC_PP, ALPHA), 6),
        },
        "realized_variance_inconclusive_rule": {
            "enabled": True,
            "status_label": "inconclusive_underpowered_realized_variance",
            "trigger": (
                "Compute realized paired SD s_obs over the n_obs independent clusters and "
                "required n_req_t(s_obs) for alpha=0.05, power=0.90, delta_min. If the "
                "simultaneous 95% cluster-bootstrap CI does not lie strictly above +delta_min "
                "AND (n_req_t(s_obs) > n_obs OR ci_high >= +delta_min OR ci_low <= 0 < ci_high), "
                "classify as inconclusive_underpowered_realized_variance rather than null or "
                "superiority."
            ),
            "no_optional_early_stopping": True,
            "no_unlocked_sample_expansion": True,
        },
        "game_margin_sensitivity": game_margin_sensitivity,
    }


def collect_environment() -> dict[str, Any]:
    """Record interpreter, scientific stack, CUDA, defaults, and QUARTZ_BIN identity."""
    import scipy
    import torch

    cuda_available = bool(torch.cuda.is_available())
    gpu_name = str(torch.cuda.get_device_name(0)) if cuda_available else None
    cudnn_ver = int(torch.backends.cudnn.version()) if (cuda_available and torch.backends.cudnn.is_available()) else None

    qbin_env = os.environ.get("QUARTZ_BIN", "").strip()
    qbin_path = Path(qbin_env) if qbin_env else None
    if qbin_path is not None and qbin_path.is_file():
        actual_sha = sha256_file(qbin_path)
        actual_bytes = int(qbin_path.stat().st_size)
        q_info: dict[str, Any] = {
            "env_var": "QUARTZ_BIN",
            "present": True,
            "basename": qbin_path.name,
            "size_bytes": actual_bytes,
            "sha256": actual_sha,
            "historical_pilot_sha256": HISTORICAL_QUARTZ_SHA256,
            "historical_pilot_size_bytes": HISTORICAL_QUARTZ_BYTES,
            "matches_historical_pilot": actual_sha == HISTORICAL_QUARTZ_SHA256,
            "drift_detected": actual_sha != HISTORICAL_QUARTZ_SHA256,
        }
    else:
        q_info = {
            "env_var": "QUARTZ_BIN",
            "present": False,
            "basename": qbin_path.name if qbin_path is not None else None,
            "size_bytes": None,
            "sha256": None,
            "historical_pilot_sha256": HISTORICAL_QUARTZ_SHA256,
            "historical_pilot_size_bytes": HISTORICAL_QUARTZ_BYTES,
            "matches_historical_pilot": False,
            "drift_detected": True,
        }
    q_info["q1_binary_gate"] = (
        "Q1 MUST confirm or re-qualify QUARTZ_BIN sha256 before execution; "
        "do not pool runs from different binary digests."
    )

    return {
        "clipr_version": clipr_version,
        "python": platform.python_version(),
        "python_impl": platform.python_implementation(),
        "numpy": str(np.__version__),
        "scipy": str(scipy.__version__),
        "torch": str(torch.__version__),
        "cuda_available": cuda_available,
        "cuda_runtime": torch.version.cuda,
        "cudnn_version": cudnn_ver,
        "gpu_name": gpu_name,
        "quartz_bin": q_info,
        "runtime_defaults": {
            "policies_default": policies.DEFAULT,
            "default_style": policies.DEFAULT_STYLE,
            "quartz_cpu_mode": "observe_only",
            "quartz_active": False,
            "quartz_cpu_plus_gpu": False,
        },
        "determinism_env_contract": {
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        },
    }


def collect_input_hashes(root: Path = REPO_ROOT) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for rel in INPUT_HASH_PATHS:
        fp = root / rel
        if not fp.is_file():
            raise FileNotFoundError(f"missing input file for lock hash: {rel}")
        hashes[rel] = sha256_file(fp)
    return hashes


def build_protocol_constants() -> dict[str, Any]:
    return {
        "budgets_ms": {
            "short_budget_ms": SHORT_BUDGET_MS,
            "long_budget_ms": LONG_BUDGET_MS,
            "budget_labels": ["short", "long"],
            "equal_total_compute_required": True,
        },
        "timing_validity_gates": {
            "hard_misses": 0,
            "stage_misses": 0,
            "median_ratio_max": 1.05,
            "p90_ratio_max": 1.10,
            "violating_run_status": INVALID_TIMING_LABEL,
            "retain_violating_runs": True,
            "eligible_for_superiority_on_violation": False,
        },
        "section5_cost_phases_14": [dict(phase) for phase in SECTION5_COST_PHASES],
        "cost_accounting_rules": {
            "clock": "monotonic_ns_with_cuda_event_sync",
            "cpu_gpu_overlap_policy": "charged_once",
            "record_utilization_peak_memory_calls_failures": True,
            "report_calibration_vs_per_deploy_breakeven": True,
            "no_double_deduction_cost_adjusted_utility": True,
        },
        "multiplicity": {
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "simultaneous_ci_level": 0.95,
            "method": "cluster_bootstrap_simultaneous_ci_plus_holm_bonferroni",
            "holm_bonferroni_alpha": ALPHA,
            "optional_early_stopping": False,
            "cluster_unit_rule": (
                "Independent environment/train seed clusters only; never pool individual "
                "readouts or opposite colors of the same opening as independent samples."
            ),
        },
        "independent_cluster_counts": {
            "R4": {"n_clusters": 24, "unit": "independent_seed_cluster"},
            "R5": {"n_clusters": 24, "unit": "independent_seed_cluster_per_budget"},
            "J2": {"n_clusters": 32, "unit": "independent_seed_cluster_per_stratum"},
            "A1": {
                "n_cpu_train_seeds": 6,
                "n_cuda_train_seeds": 4,
                "unit": "independent_train_seed_with_paired_openings_and_both_colors",
            },
            "Q1": {
                "paired_games_per_block": 64,
                "seed_blocks": 3,
                "total_games_per_arm": 192,
                "transposition_pairs": 12,
                "unit": "paired_game_opening_and_color_clustered_within_seed_block",
            },
        },
        "delta_min": {
            "R5": {
                "value": DELTA_MIN_ACC_PP,
                "units": "accuracy_fraction",
                "display": "+1.0 pp",
                "rule": "simultaneous 95% cluster-bootstrap CI lower bound strictly > +0.01 over every simple control",
            },
            "J2": {
                "value": DELTA_MIN_ACC_PP,
                "units": "accuracy_fraction",
                "display": "+1.0 pp",
                "rule": "simultaneous 95% cluster-bootstrap CI lower bound strictly > +0.01 over every simple control",
            },
            "A1": {
                "value": DELTA_MIN_SCORE_RATE,
                "units": "score_rate",
                "display": "+0.05",
                "rule": "win=1.0, draw=0.5, loss=0.0; simultaneous 95% CI lower bound strictly > +0.05",
            },
            "Q1": {
                "value": DELTA_MIN_SCORE_RATE,
                "units": "score_rate",
                "display": "+0.05",
                "rule": "win=1.0, draw=0.5, loss=0.0; simultaneous 95% CI lower bound strictly > +0.05",
            },
        },
        "r4_identifiability_thresholds": dict(R4_THRESHOLDS),
        "r4_identifiability_notes": (
            "Align on independent alignment_split_seeds only; evaluate on unseen rotations "
            "and interventions. Prioritize intervention sign accuracy and response-form checks "
            "when true span equals full ambient space."
        ),
        "model_and_tuning_lock": {
            "hyperparameter_retuning_after_l1": False,
            "data_split_separation": ["pilot", "alignment", "calibration", "confirmatory"],
            "simple_controls_required": [
                "direct",
                "quadratic",
                "fourth_moment_stat",
                "fixed_threshold",
                "matched_compute_non_iterative",
            ],
        },
        "docs_rc2_ko_review_rationale": {
            "source_doc": "docs/rc2_ko.md",
            "publication_status": "held_before_tag",
            "retrospective_status": (
                "Pilot figures observed prior to L1 carry no confirmatory pre-registration status; "
                "all confirmatory claims require fresh L1-locked seed pools."
            ),
            "gauge_equivalence_note": (
                "For linear readout over A_c S A_c^T, arbitrary invertible T yields identical logits "
                "with Q_ca = A_c^T W_a A_c; direct quadratic forms subsume this class up to 1e-12."
            ),
            "fourth_moment_witness_note": (
                "(-1,-1,1,1) and (-sqrt(2),0,0,sqrt(2)) share mean and variance while fourth-moment "
                "sums are 4 vs 8; the fourth-moment baseline must be included."
            ),
            "failure_policy": (
                "Missing/unmatched timing, unestimated zero-exposure regimes, or failure to beat "
                "simple controls remain reported as negative/inconclusive; defaults never change."
            ),
            "quartz_drift_disclosure": (
                "Historical F3/F4/G03/G04/G05 pilots referenced binary sha256 09b2386a...; "
                "live QUARTZ_BIN sha256 is recorded verbatim in environment.quartz_bin."
            ),
        },
    }


def build_lock(root: Path = REPO_ROOT) -> dict[str, Any]:
    plan = json.loads((root / "production/rc2/plan.json").read_text(encoding="utf-8"))
    prior_seeds, prior_summary = extract_prior_seeds(root)
    pools = build_seed_pools()
    disjoint_audit = audit_seed_disjointness(pools, prior_seeds)
    power = compute_pilot_variance_and_power(root)
    protocol = build_protocol_constants()
    env = collect_environment()
    input_hashes = collect_input_hashes(root)

    lock: dict[str, Any] = {
        "schema": LOCK_SCHEMA,
        "node": "L1",
        "target": plan["target"],
        "publication": plan["publication"],
        "plan_baseline_commit": plan["baseline"],
        "default_promotion_allowed": False,
        "environment": env,
        "input_sha256": input_hashes,
        "prior_seed_audit": prior_summary,
        "seed_disjointness": disjoint_audit,
        "seed_pools": pools,
        "pilot_variance_and_power": power,
        "protocol": protocol,
    }
    return lock


def verify_lock(lock: dict[str, Any], root: Path = REPO_ROOT) -> dict[str, Any]:
    """Validate structural, statistical, disjointness, and hash invariants of an L1 lock."""
    def require(cond: bool, msg: str) -> None:
        if not cond:
            raise ValueError(msg)

    require(lock.get("schema") == LOCK_SCHEMA and lock.get("node") == "L1", "bad schema/node")
    require(lock.get("publication") == "held_before_tag", "publication must stay held_before_tag")
    require(lock.get("default_promotion_allowed") is False, "default promotion must stay false")

    defaults = lock["environment"]["runtime_defaults"]
    require(defaults["policies_default"] == "direct", "policies.DEFAULT must be direct")
    require(defaults["default_style"] == "mlp", "DEFAULT_STYLE must be mlp")
    require(defaults["quartz_cpu_mode"] == "observe_only", "Quartz CPU must be observe_only")
    require(defaults["quartz_active"] is False, "Quartz active must be OFF")
    require(defaults["quartz_cpu_plus_gpu"] is False, "Quartz cpu_plus_gpu must be OFF")

    proto = lock["protocol"]
    require(proto["budgets_ms"]["short_budget_ms"] == 350.0, "wrong short_budget_ms")
    require(proto["budgets_ms"]["long_budget_ms"] == 700.0, "wrong long_budget_ms")
    gates = proto["timing_validity_gates"]
    require(
        gates["hard_misses"] == 0
        and gates["stage_misses"] == 0
        and gates["median_ratio_max"] == 1.05
        and gates["p90_ratio_max"] == 1.10
        and gates["violating_run_status"] == INVALID_TIMING_LABEL,
        "bad timing validity gates",
    )
    require(len(proto["section5_cost_phases_14"]) == 14, "must list exact 14 Section 5 cost phases")

    mult = proto["multiplicity"]
    require(
        mult["bootstrap_resamples"] == 4000
        and mult["holm_bonferroni_alpha"] == 0.05
        and mult["optional_early_stopping"] is False,
        "bad multiplicity settings",
    )

    r4 = proto["r4_identifiability_thresholds"]
    require(r4 == R4_THRESHOLDS, "bad R4 identifiability thresholds")

    clusters = proto["independent_cluster_counts"]
    require(clusters["R4"]["n_clusters"] == 24 and clusters["R5"]["n_clusters"] == 24, "bad R4/R5 N")
    require(clusters["J2"]["n_clusters"] == 32, "bad J2 N")
    require(clusters["A1"]["n_cpu_train_seeds"] == 6 and clusters["A1"]["n_cuda_train_seeds"] == 4, "bad A1 N")
    require(
        clusters["Q1"]["paired_games_per_block"] == 64
        and clusters["Q1"]["seed_blocks"] == 3
        and clusters["Q1"]["transposition_pairs"] == 12,
        "bad Q1 cluster counts",
    )
    require(proto["delta_min"]["R5"]["value"] == 0.01 and proto["delta_min"]["J2"]["value"] == 0.01, "bad R5/J2 delta_min")
    require(proto["delta_min"]["A1"]["value"] == 0.05 and proto["delta_min"]["Q1"]["value"] == 0.05, "bad A1/Q1 delta_min")

    pools = lock["seed_pools"]
    require(pools["Q1"]["bootstrap_seed"] == Q1_BOOTSTRAP_SEED, "bad Q1 bootstrap seed")
    require(len(pools["A1"]["cpu_train_seeds"]) == 6 and len(pools["A1"]["cuda_train_seeds"]) == 4, "bad A1 seed pool sizes")
    require(len(pools["Q1"]["blocks"]) == 3 and len(pools["Q1"]["transposition_pair_seeds"]) == 12, "bad Q1 pool sizes")

    prior_seeds, _ = extract_prior_seeds(root)
    audit = audit_seed_disjointness(pools, prior_seeds)
    require(lock["seed_disjointness"]["seed_pools_sha256"] == audit["seed_pools_sha256"], "seed pool hash mismatch")

    expected_hashes = collect_input_hashes(root)
    require(lock["input_sha256"] == expected_hashes, "input_sha256 mismatch")

    qbin = lock["environment"]["quartz_bin"]
    require(qbin["historical_pilot_sha256"] == HISTORICAL_QUARTZ_SHA256, "bad historical quartz hash")
    require(
        qbin["matches_historical_pilot"] == (qbin["sha256"] == HISTORICAL_QUARTZ_SHA256),
        "inconsistent quartz match flag",
    )
    require(qbin["drift_detected"] == (not qbin["matches_historical_pilot"]), "inconsistent quartz drift flag")

    power = lock["pilot_variance_and_power"]
    require(power["alpha_two_sided"] == 0.05 and power["target_power"] == 0.90, "bad alpha/power")
    require(power["realized_variance_inconclusive_rule"]["enabled"] is True, "missing inconclusive rule")

    return {"ok": True, "explicit_seeds": audit["total_explicit_seeds"], "prior_seeds": len(prior_seeds)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / LOCK_RELPATH)
    parser.add_argument("--check", action="store_true", help="verify existing lock matches regenerated bytes")
    parser.add_argument("--verify-determinism", action="store_true", help="generate twice and check byte identity")
    args = parser.parse_args(argv)

    first = canonical_json_bytes(build_lock(REPO_ROOT))
    if args.verify_determinism:
        second = canonical_json_bytes(build_lock(REPO_ROOT))
        if first != second:
            raise SystemExit("non-deterministic lock output detected")

    if args.check:
        existing = args.out.read_bytes()
        if existing != first:
            raise SystemExit(f"lock bytes differ from regenerated lock: {args.out}")
        verify_lock(json.loads(existing.decode("utf-8")), REPO_ROOT)
        print(json.dumps({"check": "ok", "sha256": sha256_bytes(existing), "bytes": len(existing)}))
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(first)
    summary = verify_lock(json.loads(first.decode("utf-8")), REPO_ROOT)
    print(
        json.dumps(
            {
                "written": str(args.out.relative_to(REPO_ROOT)) if args.out.is_relative_to(REPO_ROOT) else str(args.out),
                "bytes": len(first),
                "sha256": sha256_bytes(first),
                **summary,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
