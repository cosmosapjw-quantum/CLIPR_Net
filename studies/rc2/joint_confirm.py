"""RC2 J2 prospective weak-degree-of-freedom confirmation suite on CPU.

Extends ``studies.joint.prospective`` with matched-prefix evaluation across
four worlds (``null``, ``complementary_xor``, ``sign_reversal``,
``disappear_reenter``) and seven arms:

- ``direct_reinvest``: direct MLP policy spending leftover matched budget on
  real extra Adam/SGD updates via B1 ``ResidualBudgetRunner``.
- ``unary_screen``: order-1 unary-only prefix screen (all 6 single bits).
- ``random_bundle_joint``: ``g=4, m=1`` order-2 random bundle prefix discovery,
  Bonferroni suffix confirmation, 1-block expiry, fresh-evidence re-entry, and
  scaled dot-product self-attention reconstruction.
- ``cheap_proxy``: one-character Walsh sketch proxy gated on the prefix only
  (zero paid confirmation reconstruction).
- ``exact_full_enum_small``: exhaustive ``d=6`` pair+triple enumeration
  (15 pairs + 20 triples = 35 masks per arm) charged explicitly in B1.
- ``joint_no_proposal``: proposal ablation picking exogenous random order-2
  pairs without prefix Walsh scoring.
- ``joint_no_attention``: attention ablation replacing scaled dot-product
  self-attention with unweighted parity-group averaging.

All runs are metered via ``studies.rc2.budget_meter.TotalComputeLedger`` across
all 14 Section 5 cost phases. Wherever ``paid == 0``, activated reconstruction
effect is recorded strictly as ``"unestimated_zero_exposure"``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import scipy.stats
import torch
import torch.nn.functional as F

from clipr_net.decision import ARMS, BASE, BITS, CHARACTERS, CUBE, N, action, proposal
from clipr_net.model import CliprBoard
from clipr_net.world import D, T, X, block, n as N_PROBES_PER_ARM, schedule
from studies.joint import prospective as _prosp
from studies.joint import screen as _screen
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

SCHEMA_VERSION = "clipr_rc2_j2_v1"
NODE_ID = "J2"
LOCK_RELPATH = "production/rc2/validation/L1/lock.json"
PLAN_RELPATH = "production/rc2/plan.json"
DEFAULT_OUT_DIR = REPO_ROOT / "production/rc2/validation/J2"
DEFAULT_JSONL_PATH = DEFAULT_OUT_DIR / "joint.jsonl"
DEFAULT_SUMMARY_PATH = DEFAULT_OUT_DIR / "summary.json"
UNESTIMATED_ZERO_EXPOSURE = "unestimated_zero_exposure"

BUNDLE_G = _prosp.BUNDLE_G
BUNDLE_M = _prosp.BUNDLE_M
CUT = _prosp.CUT
BLOCKS = 9
LOOKS = BLOCKS - 1
MLP_STEPS = 12
ALPHA = 0.05
DELTA_MIN_ACC = 0.01
BOOTSTRAP_RESAMPLES = 4000
MAX_EXTRA_SGD_STEPS_PER_BLOCK = 64

WORLDS: tuple[str, ...] = (
    "null",
    "complementary_xor",
    "sign_reversal",
    "disappear_reenter",
)

WORLD_SEED_POOL_KEY: dict[str, str] = {
    "null": "null_seeds",
    "complementary_xor": "complementary_seeds",
    "sign_reversal": "reverse_seeds",
    "disappear_reenter": "recovery_seeds",
}

ARMS_J2: tuple[str, ...] = (
    "direct_reinvest",
    "unary_screen",
    "random_bundle_joint",
    "cheap_proxy",
    "exact_full_enum_small",
    "joint_no_proposal",
    "joint_no_attention",
)

SIMPLE_CONTROLS: tuple[str, ...] = (
    "direct_reinvest",
    "unary_screen",
    "cheap_proxy",
    "joint_no_proposal",
)

UNARY_MASKS: tuple[int, ...] = tuple(m for m in range(1, N) if m.bit_count() == 1)
PAIR_MASKS: tuple[int, ...] = tuple(m for m in range(1, N) if m.bit_count() == 2)
PAIR_TRIPLE_MASKS: tuple[int, ...] = tuple(m for m in range(1, N) if m.bit_count() in (2, 3))
UNARY_CHARS = CHARACTERS[np.asarray(UNARY_MASKS, dtype=np.int64) - 1]
PAIR_TRIPLE_CHARS = CHARACTERS[np.asarray(PAIR_TRIPLE_MASKS, dtype=np.int64) - 1]
MASK_TO_PAIR_TRIPLE_POS = {m: i for i, m in enumerate(PAIR_TRIPLE_MASKS)}

assert len(UNARY_MASKS) == 6
assert len(PAIR_MASKS) == 15
assert len(PAIR_TRIPLE_MASKS) == 35

_CODE_FILES: tuple[str, ...] = (
    "studies/rc2/joint_confirm.py",
    "studies/joint/prospective.py",
    "studies/joint/screen.py",
    "studies/rc2/budget_meter.py",
    "src/clipr_net/world.py",
    "src/clipr_net/decision.py",
)

Pair = _prosp.Pair


def _derive_uint31(tag: str, *parts: Any) -> int:
    """Deterministic cross-run 31-bit seed outside reserved L1 integer blocks."""
    raw = ":".join([SCHEMA_VERSION, tag, *(str(p) for p in parts)]).encode("utf-8")
    digest = hashlib.sha256(raw).digest()
    val = int.from_bytes(digest[:4], "big") & 0x7FFFFFFF
    # Keep strictly outside [44000000, 44999999] reserved L1 base seed space.
    if 44_000_000 <= val <= 44_999_999:
        val ^= 0x40000000
    return max(1, val)


def _sanitize_project_name(raw_cmd: str) -> str:
    """Extract only safe project/process labels without filesystem paths."""
    if not raw_cmd:
        return "unknown"
    parts = Path(raw_cmd.strip()).parts
    known = ("quartz_v13_20261220", "MOSAIC-ODE")
    for name in known:
        if name in parts:
            return name
    return Path(raw_cmd.strip()).name or "unknown"


def probe_gpu_idle_gate(wait_s: float = 5.0) -> dict[str, Any]:
    """Run two nvidia-smi checks ``wait_s`` apart with path-sanitized output."""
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
                    entry["nvidia_smi_ok"] = True
                    entry["gpu_name"] = cols[0]
                    entry["utilization_gpu_pct"] = util
                    entry["memory_used_mib"] = mem_used
                    entry["memory_total_mib"] = mem_total
                    entry["compute_apps"] = apps
                    entry["idle"] = (not apps) and util <= 5 and mem_used < 500
        except (OSError, subprocess.SubprocessError, ValueError):
            entry["nvidia_smi_ok"] = False
        checks.append(entry)

    gate_passed = len(checks) == 2 and all(c["idle"] for c in checks)
    return {
        "gate_passed": gate_passed,
        "wait_seconds_between_checks": float(wait_s),
        "checks": checks,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "cpu_pin": "taskset -c 2",
        "external_jobs_interrupted": False,
    }


def load_j2_lock(lock_path: Path | None = None) -> dict[str, Any]:
    """Load and validate L1 J2 seed pools and protocol parameters."""
    path = REPO_ROOT / LOCK_RELPATH if lock_path is None else Path(lock_path)
    lock = json.loads(path.read_text(encoding="utf-8"))
    j2 = lock["seed_pools"]["J2"]
    lo, hi = int(j2["reserved_range"][0]), int(j2["reserved_range"][1])

    pools: dict[str, list[int]] = {}
    seen: set[int] = set()
    for world_name, key in WORLD_SEED_POOL_KEY.items():
        seeds = [int(s) for s in j2[key]]
        if len(seeds) != 32:
            raise ValueError(f"J2 pool {key} expected 32 seeds, got {len(seeds)}")
        for s in seeds:
            if not (lo <= s <= hi) or s in seen:
                raise ValueError(f"J2 seed out of range or duplicate: {s}")
            seen.add(s)
        pools[world_name] = seeds

    bootstrap_seed = int(j2["bootstrap_seed"])
    if not (lo <= bootstrap_seed <= hi) or bootstrap_seed in seen:
        raise ValueError(f"invalid J2 bootstrap_seed: {bootstrap_seed}")

    # Verify disjointness from every other node's reserved range.
    for other_node, spec in lock["seed_pools"].items():
        if other_node == "J2" or not isinstance(spec, dict) or "reserved_range" not in spec:
            continue
        olo, ohi = int(spec["reserved_range"][0]), int(spec["reserved_range"][1])
        if any(olo <= s <= ohi for s in seen):
            raise ValueError(f"J2 seeds overlap node {other_node}")

    return {
        "lock_path": path,
        "lock_sha256": sha256_file(path),
        "plan_sha256": sha256_file(REPO_ROOT / PLAN_RELPATH),
        "reserved_range": [lo, hi],
        "pools": pools,
        "bootstrap_seed": bootstrap_seed,
        "bootstrap_resamples": int(lock["protocol"]["multiplicity"]["bootstrap_resamples"]),
        "holm_alpha": float(lock["protocol"]["multiplicity"]["holm_bonferroni_alpha"]),
        "delta_min_acc": float(lock["protocol"]["delta_min"]["J2"]["value"]),
        "median_ratio_max": float(lock["protocol"]["timing_validity_gates"]["median_ratio_max"]),
        "p90_ratio_max": float(lock["protocol"]["timing_validity_gates"]["p90_ratio_max"]),
    }


def make_j2_world(seed: int, world_name: str, blocks: int = BLOCKS) -> tuple[np.ndarray, list[int]]:
    """Construct exact probability tensor ``(n_phases, 5, 64)`` and block-aligned cuts.

    Non-default arms in ``P_pos`` carry strictly zero unary marginals so
    ``unary_screen`` structurally misses the active interactions:
    - two complementary 2-way XOR pairs (``+x_i x_j`` and ``-x_i x_j``),
    - one disjoint 2-way XOR pair (``+x_k x_l``),
    - one pure 3-way parity (``+x_i x_k x_m``).
    """
    if world_name not in WORLDS:
        raise ValueError(f"unknown world: {world_name!r}")
    if blocks < 3 or blocks % 3 != 0:
        raise ValueError(f"blocks must be a positive multiple of 3, got {blocks}")

    rng = np.random.default_rng([int(seed), 42])
    b = rng.permutation(6)
    f0 = X[:, b[0]] * X[:, b[1]]
    f1 = -f0
    f2 = X[:, b[2]] * X[:, b[3]]
    f3 = X[:, b[0]] * X[:, b[2]] * X[:, b[4]]
    s_pair = float(rng.choice((-1.0, 1.0)))
    s_disj = float(rng.choice((-1.0, 1.0)))
    s_tri = float(rng.choice((-1.0, 1.0)))
    feats = np.stack([s_pair * f0, s_pair * f1, s_disj * f2, s_tri * f3], axis=0)
    perm_arms = rng.permutation(ARMS)
    feats = feats[perm_arms]

    p_pos = np.empty((ARMS + 1, N), dtype=np.float64)
    p_pos[0] = BASE
    p_pos[1:] = 0.50 + 0.35 * feats

    p_null = np.empty((ARMS + 1, N), dtype=np.float64)
    p_null[0] = BASE
    p_null[1:] = 0.50

    p_rev = np.empty((ARMS + 1, N), dtype=np.float64)
    p_rev[0] = BASE
    p_rev[1:] = 1.0 - p_pos[1:]

    seg = blocks // 3
    if world_name == "null":
        return np.stack([p_null], axis=0), []
    if world_name == "complementary_xor":
        return np.stack([p_pos], axis=0), []
    if world_name == "sign_reversal":
        return np.stack([p_pos, p_rev], axis=0), [seg * T]
    if world_name == "disappear_reenter":
        return np.stack([p_pos, p_null, p_pos], axis=0), [seg * T, 2 * seg * T]
    raise AssertionError("unreachable")


def _fit_mlp_stateful(
    x: np.ndarray,
    y: np.ndarray,
    grid_cpu: torch.Tensor,
    key: int,
    steps: int,
) -> tuple[CliprBoard, torch.optim.Adam, torch.Tensor, torch.Tensor, np.ndarray]:
    """Train ``CliprBoard('mlp')`` on CPU and retain live model/optimizer for reinvestment."""
    torch.manual_seed(int(key))
    net = CliprBoard(1, 2, 3, 4, "mlp")
    opt = torch.optim.Adam(net.parameters(), lr=0.012, foreach=True)
    idx_t = torch.from_numpy(x.copy())
    lbl_t = torch.from_numpy(y.astype("float32"))
    for _ in range(max(1, int(steps))):
        logits = net(grid_cpu)
        loss = F.binary_cross_entropy_with_logits(logits.T.gather(1, idx_t), lbl_t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        scores = net(grid_cpu).sigmoid().T.detach().numpy().astype(np.float64)
    return net, opt, idx_t, lbl_t, scores


def _eval_net_scores(net: CliprBoard, grid_cpu: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        return net(grid_cpu).sigmoid().T.detach().numpy().astype(np.float64)


def _freeze_unary(x: np.ndarray, y: np.ndarray, slots: np.ndarray, previous: tuple[Pair, ...]) -> tuple[tuple[Pair, ...], int]:
    """Select top-1 single-bit unary mask per arm from prefix ``slots < CUT - D``."""
    _prosp._check(x, y, slots)
    selected = set(previous)
    checks = 0
    for a in range(ARMS):
        before = slots[a] < CUT - D
        if not before.any():
            continue
        xa = x[a, before]
        wa = 2 * y[a, before].astype(np.int64) - 1
        stats = UNARY_CHARS[:, xa] @ wa
        checks += len(UNARY_MASKS)
        best_i = int(min(range(len(UNARY_MASKS)), key=lambda i: (-abs(int(stats[i])), UNARY_MASKS[i])))
        val = int(stats[best_i])
        if val != 0:
            selected.add(Pair(a, UNARY_MASKS[best_i], 1 if val > 0 else -1))
    return tuple(sorted(selected)), checks


def _freeze_random_bundle(
    x: np.ndarray,
    y: np.ndarray,
    slots: np.ndarray,
    seed: int,
    previous: tuple[Pair, ...],
) -> tuple[tuple[Pair, ...], int]:
    """Exact ``studies.joint.prospective.freeze`` plus searched mask count."""
    _prosp._check(x, y, slots)
    selected = set(previous)
    checks = 0
    for a in range(ARMS):
        before = slots[a] < CUT - D
        if not before.any():
            continue
        bundles = _screen.random_bundle_propose(
            BITS[x[a, before]],
            2 * y[a, before].astype(np.int64) - 1,
            g=BUNDLE_G,
            m=BUNDLE_M,
            order=2,
            seed=int(seed) + a,
        )
        masks = bundles["proposed_masks"]
        checks += len(masks)
        if masks:
            stat = bundles["mask_stats"]
            pair = min(masks, key=lambda k: (-abs(stat[k]), k))
            if stat[pair]:
                selected.add(Pair(a, sum(1 << i for i in pair), int(np.sign(stat[pair]))))
    return tuple(sorted(selected)), checks


def _freeze_exact_enum_small(
    x: np.ndarray,
    y: np.ndarray,
    slots: np.ndarray,
    previous: tuple[Pair, ...],
) -> tuple[tuple[Pair, ...], int]:
    """Exhaustive ``d=6`` pair+triple enumeration (35 masks/arm) on prefix only."""
    _prosp._check(x, y, slots)
    selected = set(previous)
    checks = 0
    for a in range(ARMS):
        before = slots[a] < CUT - D
        if not before.any():
            continue
        xa = x[a, before]
        wa = 2 * y[a, before].astype(np.int64) - 1
        stats = PAIR_TRIPLE_CHARS[:, xa] @ wa
        checks += len(PAIR_TRIPLE_MASKS)
        best_i = int(min(range(len(PAIR_TRIPLE_MASKS)), key=lambda i: (-abs(int(stats[i])), PAIR_TRIPLE_MASKS[i])))
        val = int(stats[best_i])
        if val != 0:
            selected.add(Pair(a, PAIR_TRIPLE_MASKS[best_i], 1 if val > 0 else -1))
    return tuple(sorted(selected)), checks


def _freeze_no_proposal(
    x: np.ndarray,
    y: np.ndarray,
    slots: np.ndarray,
    seed: int,
    previous: tuple[Pair, ...],
) -> tuple[tuple[Pair, ...], int]:
    """Proposal ablation: exogenous random order-2 pair per arm ignoring prefix ``y``."""
    _prosp._check(x, y, slots)
    selected = set(previous)
    rng = np.random.default_rng(int(seed))
    for a in range(ARMS):
        before = slots[a] < CUT - D
        if not before.any():
            continue
        mask = int(PAIR_MASKS[int(rng.integers(len(PAIR_MASKS)))])
        sign = 1 if int(rng.integers(2)) == 1 else -1
        selected.add(Pair(a, mask, sign))
    return tuple(sorted(selected)), 0


def _reconstruct_with_mode(
    scores: np.ndarray,
    passed: tuple[Pair, ...],
    *,
    use_attention: bool,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Reconstruct accepted relations with either self-attention or unweighted mean."""
    direct = action(scores)
    chosen = direct.copy()
    best = np.maximum(BASE, scores.max(axis=0)).astype(np.float64)
    paid = 0
    attn_calls = 0
    for pair in passed:
        positive = CUBE[pair.support(CUBE)]
        for value in np.unique(positive & pair.mask):
            rows = positive[(positive & pair.mask) == value]
            if use_attention:
                recovered = _prosp._attention(X[rows]) @ scores[pair.arm, rows]
                attn_calls += 1
            else:
                recovered = np.full(len(rows), float(scores[pair.arm, rows].mean()), dtype=np.float64)
            paid += 1
            improve = recovered > best[rows]
            chosen[rows[improve]] = pair.arm + 1
            best[rows[improve]] = recovered[improve]
    return chosen, best, paid, attn_calls


def _cheap_proxy_prefix(scores: np.ndarray, x: np.ndarray, y: np.ndarray, slots: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Same cheap proxy rule as ``prospective._proxy``, strictly restricted to prefix probes."""
    n_arm_pre = min(int((slots[a] < CUT - D).sum()) for a in range(ARMS))
    direct = action(scores)
    direct_best = np.maximum(BASE, scores.max(axis=0)).astype(np.float64)
    if n_arm_pre < 1:
        return direct, direct_best
    x_pre = np.empty((ARMS, n_arm_pre), dtype=x.dtype)
    y_pre = np.empty((ARMS, n_arm_pre), dtype=y.dtype)
    for a in range(ARMS):
        idx = np.flatnonzero(slots[a] < CUT - D)[:n_arm_pre]
        x_pre[a] = x[a, idx]
        y_pre[a] = y[a, idx]
    approx, _ = proposal(x_pre, y_pre)
    weak = np.abs(approx[:, 0] - 0.5) <= 0.10 + math.sqrt(math.log(126) / (2 * n_arm_pre))
    approx[weak] = 0.5
    candidate = action(approx)
    mu = np.vstack((np.full(N, BASE), approx))
    use = mu[candidate, CUBE] > np.maximum(BASE, mu[direct, CUBE])
    chosen = np.where(use, candidate, direct)
    pred = np.where(use, mu[candidate, CUBE], direct_best)
    return chosen, pred


def _prefix_digest(x: np.ndarray, y: np.ndarray, slots: np.ndarray) -> str:
    h = hashlib.sha256()
    for a in range(ARMS):
        before = slots[a] < CUT - D
        h.update(np.asarray(slots[a, before], dtype=np.int64).tobytes())
        h.update(np.asarray(x[a, before], dtype=np.int64).tobytes())
        h.update(np.asarray(y[a, before], dtype=np.int64).tobytes())
    return h.hexdigest()


def _compute_ece_5bin(p_hat: list[float], p_ref: list[float]) -> tuple[float, list[dict[str, Any]]]:
    if not p_hat:
        return 0.0, []
    arr_h = np.asarray(p_hat, dtype=np.float64)
    arr_r = np.asarray(p_ref, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, 6)
    bins: list[dict[str, Any]] = []
    ece = 0.0
    total = float(len(arr_h))
    for i in range(5):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (arr_h >= lo) & (arr_h < hi if i < 4 else arr_h <= hi)
        cnt = int(mask.sum())
        if cnt == 0:
            bins.append({"lo": lo, "hi": hi, "count": 0, "mean_hat": None, "mean_true": None})
            continue
        mh = float(arr_h[mask].mean())
        mt = float(arr_r[mask].mean())
        ece += (cnt / total) * abs(mh - mt)
        bins.append({"lo": lo, "hi": hi, "count": cnt, "mean_hat": round(mh, 6), "mean_true": round(mt, 6)})
    return float(ece), bins


def _block_eval_with_oracle(
    seed: int,
    b: int,
    deployed: np.ndarray,
    direct_prev: np.ndarray,
    pred_probs: np.ndarray,
    probabilities: np.ndarray,
    cuts: list[int],
    *,
    has_paid_override: bool,
) -> dict[str, Any]:
    """Run ``clipr_net.world.block`` plus post-hoc calibration and counterfactual audit."""
    x_all, u_all, slots = schedule(seed, N_PROBES_PER_ARM, b)
    act = deployed[x_all].copy()
    act[slots] = np.arange(1, ARMS + 1)[:, None]
    phases = np.searchsorted(cuts, np.arange(T) + b * T, side="right")
    outcomes = (u_all < probabilities[phases, act, x_all]).astype(np.int64)
    assert slots.max() + D < T
    hits = int(outcomes.sum())

    # Post-hoc calibration strictly on the deployed policy predictions vs observed outcome.
    p_pred_ticks = pred_probs[x_all]
    mean_pred = float(p_pred_ticks.mean())
    hit_rate = hits / float(T)
    brier = float(np.mean((p_pred_ticks - outcomes.astype(np.float64)) ** 2))

    # Post-hoc oracle counterfactual gain strictly for audit (never visible to learner).
    p_dep_ticks = probabilities[phases, deployed[x_all], x_all]
    p_dir_ticks = probabilities[phases, direct_prev[x_all], x_all]
    override_mask = deployed[x_all] != direct_prev[x_all]
    override_ticks = int(override_mask.sum())
    oracle_gain_sum = float((p_dep_ticks - p_dir_ticks).sum())
    oracle_override_sum = float((p_dep_ticks[override_mask] - p_dir_ticks[override_mask]).sum()) if override_ticks else 0.0

    # Active phase truth at end of block (for checking post-hoc candidate nullness).
    end_phase = int(np.searchsorted(cuts, (b + 1) * T - 1, side="right"))
    return {
        "x_probe": x_all[slots],
        "y_probe": outcomes[slots],
        "slots": slots,
        "hits": hits,
        "mean_pred": mean_pred,
        "hit_rate": hit_rate,
        "cal_err": abs(mean_pred - hit_rate),
        "brier": brier,
        "end_phase": end_phase,
        "override_ticks": override_ticks if has_paid_override else 0,
        "oracle_gain_all_sum": oracle_gain_sum,
        "oracle_override_sum": oracle_override_sum if has_paid_override else 0.0,
    }


def run_one(
    world_name: str,
    seed: int,
    arm: str,
    *,
    blocks: int = BLOCKS,
    steps: int = MLP_STEPS,
    target_block_work_ns: dict[int, int] | None = None,
) -> dict[str, Any]:
    """Execute one ``(world, seed, arm)`` episode metered across all 14 B1 phases."""
    if arm not in ARMS_J2:
        raise ValueError(f"unknown arm: {arm!r}")
    looks = blocks - 1
    probabilities, cuts = make_j2_world(seed, world_name, blocks=blocks)
    grid_cpu = torch.from_numpy(X.reshape(N, 1, 2, 3))

    ledger = TotalComputeLedger(
        device="cpu",
        budget_ms=None,
        stage_deadline_ms=None,
        gap_tolerance_ms=2.0,
        mandatory_phases=SECTION5_PHASES,
        use_cuda_events=False,
        require_exclusive_cuda=False,
        deploy_count=looks,
    )
    ledger.start()

    deployed = np.zeros(N, dtype=np.int64)
    direct_prev = np.zeros(N, dtype=np.int64)
    pred_probs = np.full(N, BASE, dtype=np.float64)
    prev_had_paid = False

    incumbent: tuple[Pair, ...] = ()
    withdrawn_ever: set[Pair] = set()
    pre_shift_accepted: set[Pair] = set()
    prefix_hasher = hashlib.sha256()

    hits_all = 0
    hits_dep = 0
    paid_total = 0
    audits_total = 0
    failures_total = 0
    changed_total = 0
    extra_steps_total = 0
    extra_units_total = 0
    enum_masks_total = 0
    tested_total = 0
    accepted_total = 0
    false_disc_total = 0
    false_disc_enum35_total = 0
    accepted_enum35_total = 0
    expired_total = 0
    retained_total = 0
    reentered_total = 0
    stale_post_shift_total = 0
    override_ticks_paid = 0
    oracle_override_sum_paid = 0.0
    oracle_gain_all_sum = 0.0
    cand_p_hat: list[float] = []
    cand_p_true: list[float] = []
    cand_brier_sum = 0.0
    cand_abs_err_sum = 0.0
    per_block: list[dict[str, Any]] = []
    block_work_ns: dict[int, int] = {}

    first_cut_block = (cuts[0] // T) if cuts else blocks + 1
    second_cut_block = (cuts[1] // T) if len(cuts) >= 2 else blocks + 1

    for b in range(blocks):
        b_t0 = time.perf_counter_ns()
        # Phase: feedback_eval (observe block outcomes + post-hoc audit)
        with ledger.phase("feedback_eval", rows=T, work_units=T) as sp_fb:
            ev = _block_eval_with_oracle(
                seed,
                b,
                deployed,
                direct_prev,
                pred_probs,
                probabilities,
                cuts,
                has_paid_override=prev_had_paid,
            )
            x, y, slots = ev["x_probe"], ev["y_probe"], ev["slots"]
            hits = int(ev["hits"])
            hits_all += hits
            if b >= 1:
                hits_dep += hits
                override_ticks_paid += int(ev["override_ticks"])
                oracle_override_sum_paid += float(ev["oracle_override_sum"])
                oracle_gain_all_sum += float(ev["oracle_gain_all_sum"])
            matched, fails = _prosp.matched_audit(direct_prev, deployed, x, y)
            b_audits = int(matched.sum())
            b_failures = int(fails.sum())
            audits_total += b_audits
            failures_total += b_failures
            sp_fb.set_work_units(T + int(x.size))

        if b + 1 == blocks:
            per_block.append(
                {
                    "b": b,
                    "hits": hits,
                    "pred_mean": round(ev["mean_pred"], 6),
                    "hit_rate": round(ev["hit_rate"], 6),
                    "cal_err": round(ev["cal_err"], 6),
                    "brier": round(ev["brier"], 6),
                    "paid": 0,
                    "changed": int((deployed != direct_prev).sum()),
                    "audits": b_audits,
                    "failures": b_failures,
                    "tested": 0,
                    "accepted": 0,
                    "false_disc": 0,
                    "expired": 0,
                    "retained": 0,
                    "reentered": 0,
                    "family_n": 0,
                    "extra_steps": 0,
                    "wall_ms": round((time.perf_counter_ns() - b_t0) / 1e6, 6),
                }
            )
            break

        # Phase: data_encode (encode prefix hash and split masks)
        with ledger.phase("data_encode", rows=int(x.size), work_units=int(x.size)):
            p_dig = _prefix_digest(x, y, slots)
            prefix_hasher.update(p_dig.encode("ascii"))
            pre_count = int((slots < CUT - D).sum())

        # Phase: init_train (shared MLP fit seeded identically across all 7 arms)
        mlp_key = _derive_uint31("mlp", world_name, seed, b)
        with ledger.phase("init_train", rows=int(x.size) * steps, work_units=steps):
            net, opt, idx_t, lbl_t, scores = _fit_mlp_stateful(x, y, grid_cpu, mlp_key, steps)

        # Phase: device_transfer_sync (CPU boundary record, zero CUDA transfer)
        with ledger.phase("device_transfer_sync", rows=N * ARMS, work_units=0):
            direct = action(scores)
            direct_best = np.maximum(BASE, scores.max(axis=0)).astype(np.float64)

        # Phase: external_controller (Quartz observe_only / active=OFF)
        with ledger.phase("external_controller", rows=0, work_units=0):
            _ = 0

        # Phase: explore_random (exogenous per-block seed derivation)
        with ledger.phase("explore_random", rows=ARMS, work_units=0):
            if arm in ("random_bundle_joint", "joint_no_attention"):
                prop_seed = _derive_uint31("bundle", world_name, seed, b)
            elif arm == "joint_no_proposal":
                prop_seed = _derive_uint31("noprop", world_name, seed, b)
            else:
                prop_seed = 0

        # Phase: propose_align
        family: tuple[Pair, ...] = ()
        b_enum = 0
        with ledger.phase("propose_align", rows=pre_count) as sp_prop:
            if arm == "unary_screen":
                family, b_enum = _freeze_unary(x, y, slots, incumbent)
            elif arm in ("random_bundle_joint", "joint_no_attention"):
                family, b_enum = _freeze_random_bundle(x, y, slots, prop_seed, incumbent)
            elif arm == "exact_full_enum_small":
                family, b_enum = _freeze_exact_enum_small(x, y, slots, incumbent)
            elif arm == "joint_no_proposal":
                family, b_enum = _freeze_no_proposal(x, y, slots, prop_seed, incumbent)
            else:
                family, b_enum = (), 0
            enum_masks_total += b_enum
            sp_prop.set_work_units(b_enum * max(1, pre_count // ARMS))

        # Phase: crossfit_stat (Bonferroni confirmation strictly on suffix slots >= CUT)
        passed: tuple[Pair, ...] = ()
        b_tested = 0
        b_accepted = 0
        b_false = 0
        suf_phase = int(ev["end_phase"])
        with ledger.phase("crossfit_stat", rows=len(family), work_units=len(family)) as sp_cf:
            if arm in (
                "unary_screen",
                "random_bundle_joint",
                "exact_full_enum_small",
                "joint_no_proposal",
                "joint_no_attention",
            ):
                passed_list: list[Pair] = []
                fam_len = len(family)
                for pair in family:
                    a = pair.arm
                    sup_mask = (slots[a] >= CUT) & pair.support(x[a])
                    cnt = int(sup_mask.sum())
                    wins = int(y[a, sup_mask].sum())
                    p_raw = _prosp._tail(wins, cnt)
                    p_adj = min(1.0, p_raw * fam_len * looks)
                    b_tested += 1
                    ctx_sup = CUBE[pair.support(CUBE)]
                    p_true_sup = float(probabilities[suf_phase, a + 1, ctx_sup].mean())
                    is_null_sup = p_true_sup <= BASE + 1e-12
                    if cnt > 0:
                        p_hat = wins / float(cnt)
                        cand_p_hat.append(p_hat)
                        cand_p_true.append(p_true_sup)
                        cand_brier_sum += (p_hat - p_true_sup) ** 2
                        cand_abs_err_sum += abs(p_hat - p_true_sup)
                    if p_adj <= ALPHA:
                        passed_list.append(pair)
                        b_accepted += 1
                        if is_null_sup:
                            b_false += 1
                    if arm == "exact_full_enum_small":
                        p_adj35 = min(1.0, p_raw * len(PAIR_TRIPLE_MASKS) * ARMS * looks)
                        if p_adj35 <= ALPHA:
                            accepted_enum35_total += 1
                            if is_null_sup:
                                false_disc_enum35_total += 1
                passed = tuple(passed_list)
            sp_cf.set_work_units(b_tested)

        tested_total += b_tested
        accepted_total += b_accepted
        false_disc_total += b_false

        # Phase: graph_attention & interact_reconstruct
        b_paid = 0
        b_attn_calls = 0
        candidate = direct
        cand_pred = direct_best
        if arm in ("unary_screen", "random_bundle_joint", "exact_full_enum_small", "joint_no_proposal"):
            with ledger.phase("graph_attention", rows=len(passed)) as sp_att:
                precomp: list[tuple[Pair, np.ndarray, np.ndarray]] = []
                for pair in passed:
                    positive = CUBE[pair.support(CUBE)]
                    for value in np.unique(positive & pair.mask):
                        rows = positive[(positive & pair.mask) == value]
                        rec = _prosp._attention(X[rows]) @ scores[pair.arm, rows]
                        precomp.append((pair, rows, rec))
                        b_attn_calls += 1
                sp_att.set_work_units(b_attn_calls)
            with ledger.phase("interact_reconstruct", rows=len(precomp), work_units=len(precomp)):
                candidate = direct.copy()
                cand_pred = direct_best.copy()
                for pair, rows, rec in precomp:
                    b_paid += 1
                    improve = rec > cand_pred[rows]
                    candidate[rows[improve]] = pair.arm + 1
                    cand_pred[rows[improve]] = rec[improve]
        elif arm == "joint_no_attention":
            with ledger.phase("graph_attention", rows=0, work_units=0):
                _ = 0
            with ledger.phase("interact_reconstruct", rows=len(passed)) as sp_ir:
                candidate, cand_pred, b_paid, _ = _reconstruct_with_mode(
                    scores, passed, use_attention=False
                )
                sp_ir.set_work_units(b_paid)
        elif arm == "cheap_proxy":
            with ledger.phase("graph_attention", rows=0, work_units=0):
                _ = 0
            with ledger.phase("interact_reconstruct", rows=N, work_units=1):
                candidate, cand_pred = _cheap_proxy_prefix(scores, x, y, slots)
        else:
            # direct_reinvest
            with ledger.phase("graph_attention", rows=0, work_units=0):
                _ = 0
            with ledger.phase("interact_reconstruct", rows=0, work_units=0):
                _ = 0

        # Phase: backward_opt (direct_reinvest spends leftover cumulative matched budget on extra Adam steps)
        b_extra_steps = 0
        if arm == "direct_reinvest" and target_block_work_ns is not None and b in target_block_work_ns:
            now_ns = time.perf_counter_ns()
            cum_target_ns = sum(int(target_block_work_ns[k]) for k in range(b + 1) if k in target_block_work_ns)
            target_end_ns = ledger.window_start_ns + cum_target_ns if ledger.window_start_ns is not None else b_t0 + int(target_block_work_ns[b])
            margin_ns = 150_000
            if now_ns + margin_ns < target_end_ns:
                runner = ResidualBudgetRunner(
                    ledger,
                    work_kind="sgd_replay_update",
                    phase_name="backward_opt",
                    max_steps=MAX_EXTRA_SGD_STEPS_PER_BLOCK,
                    stream="cpu",
                )

                def _sgd_step(_idx: int) -> ResidualStepResult:
                    first_p = next(net.parameters())
                    snap = first_p.detach().clone()
                    logits = net(grid_cpu)
                    loss = F.binary_cross_entropy_with_logits(logits.T.gather(1, idx_t), lbl_t)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    changed = bool(not torch.equal(first_p.detach(), snap))
                    return ResidualStepResult(
                        work_units=1,
                        work_kind="sgd_replay_update",
                        rows=int(x.size),
                        state_changed=changed,
                    )

                rep = runner.run(
                    _sgd_step,
                    stage_deadline_ns=target_end_ns,
                    min_steps=1,
                    safety_margin_ns=margin_ns,
                )
                b_extra_steps = rep.steps
                extra_steps_total += rep.steps
                extra_units_total += rep.productive_work_units
                with ledger.phase("device_transfer_sync", rows=N * ARMS, work_units=1):
                    scores = _eval_net_scores(net, grid_cpu)
                    candidate = action(scores)
                    cand_pred = np.maximum(BASE, scores.max(axis=0)).astype(np.float64)
            else:
                with ledger.phase("backward_opt", rows=0, work_units=0):
                    _ = 0
        else:
            with ledger.phase("backward_opt", rows=0, work_units=0):
                _ = 0

        # Phase: iterative_refine (bookkeeping check)
        with ledger.phase("iterative_refine", rows=0, work_units=0):
            _ = 0

        # Phase: memory_cache (update incumbent cache + track withdrawn history)
        prev_set = set(incumbent)
        pass_set = set(passed)
        expired_set = prev_set - pass_set
        retained_set = prev_set & pass_set
        reentered_set = pass_set & withdrawn_ever
        with ledger.phase("memory_cache", rows=len(pass_set), work_units=len(pass_set)):
            b_expired = len(expired_set)
            b_retained = len(retained_set)
            b_reentered = len(reentered_set)
            withdrawn_ever |= expired_set
            withdrawn_ever -= reentered_set
            if b < first_cut_block:
                pre_shift_accepted |= pass_set
            elif (
                (world_name == "sign_reversal" and b >= first_cut_block)
                or (world_name == "disappear_reenter" and first_cut_block <= b < second_cut_block)
            ):
                stale_post_shift_total += len(pass_set & pre_shift_accepted)

        # Phase: withdraw_switch_reentry (1-block expiry & deploy switch)
        with ledger.phase("withdraw_switch_reentry", rows=N, work_units=b_expired + b_reentered):
            b_changed = int((direct != candidate).sum())
            changed_total += b_changed
            paid_total += b_paid
            expired_total += b_expired
            retained_total += b_retained
            reentered_total += b_reentered
            direct_prev = direct
            deployed = candidate
            pred_probs = cand_pred
            prev_had_paid = b_paid > 0
            incumbent = passed

        b_wall_ns = time.perf_counter_ns() - b_t0
        block_work_ns[b] = int(b_wall_ns)
        per_block.append(
            {
                "b": b,
                "hits": hits,
                "pred_mean": round(ev["mean_pred"], 4),
                "hit_rate": round(ev["hit_rate"], 4),
                "cal_err": round(ev["cal_err"], 4),
                "brier": round(ev["brier"], 4),
                "paid": b_paid,
                "changed": b_changed,
                "audits": b_audits,
                "failures": b_failures,
                "tested": b_tested,
                "accepted": b_accepted,
                "false_disc": b_false,
                "expired": b_expired,
                "retained": b_retained,
                "reentered": b_reentered,
                "family_n": len(family),
                "extra_steps": b_extra_steps,
                "wall_ms": round(b_wall_ns / 1e6, 3),
            }
        )

    ledger.stop()
    msum = ledger.summary()

    if paid_total == 0:
        act_effect: Any = UNESTIMATED_ZERO_EXPOSURE
    else:
        act_effect = {
            "oracle_override_gain_sum": round(oracle_override_sum_paid, 6),
            "oracle_override_gain_mean_per_tick": round(
                oracle_override_sum_paid / float(override_ticks_paid), 6
            )
            if override_ticks_paid > 0
            else None,
            "override_ticks_paid": override_ticks_paid,
            "oracle_gain_all_ticks_sum": round(oracle_gain_all_sum, 6),
        }

    ece, ece_bins = _compute_ece_5bin(cand_p_hat, cand_p_true)
    fdp = (false_disc_total / float(accepted_total)) if accepted_total > 0 else 0.0
    deployed_reads = looks * T
    all_reads = blocks * T

    return {
        "record_type": "run",
        "world": world_name,
        "seed": int(seed),
        "arm": arm,
        "blocks": blocks,
        "looks": looks,
        "steps": steps,
        "reads": all_reads,
        "deployed_reads": deployed_reads,
        "probe_reads": blocks * ARMS * N_PROBES_PER_ARM,
        "prefix_digest_sha256": prefix_hasher.hexdigest(),
        "hits_all_blocks": hits_all,
        "hits_deployed_blocks": hits_dep,
        "acc_all_blocks": round(hits_all / float(all_reads), 6),
        "acc_deployed_blocks": round(hits_dep / float(deployed_reads), 6),
        "extra_mlp_steps": extra_steps_total,
        "extra_mlp_work_units": extra_units_total,
        "enum_masks_checked": enum_masks_total,
        "paid": paid_total,
        "audits": audits_total,
        "failures": failures_total,
        "changed": changed_total,
        "activated_reconstruction_effect": act_effect,
        "tested_candidates": tested_total,
        "accepted_candidates": accepted_total,
        "false_discoveries": false_disc_total,
        "accepted_enum35_bonf": accepted_enum35_total if arm == "exact_full_enum_small" else None,
        "false_disc_enum35_bonf": false_disc_enum35_total if arm == "exact_full_enum_small" else None,
        "fdp": round(fdp, 6),
        "any_false_discovery": false_disc_total > 0,
        "candidate_calibration": {
            "n_scored": len(cand_p_hat),
            "mean_abs_err": round(cand_abs_err_sum / len(cand_p_hat), 6) if cand_p_hat else None,
            "mean_brier": round(cand_brier_sum / len(cand_p_hat), 6) if cand_p_hat else None,
            "ece_5bin": round(ece, 6) if cand_p_hat else None,
        },
        "retained_count": retained_total,
        "expired_count": expired_total,
        "reentered_count": reentered_total,
        "stale_incumbent_post_shift": stale_post_shift_total,
        "per_block": per_block,
        "meter": {
            "wall_union_ms": msum["wall_union_ms"],
            "total_span_ms": msum["total_span_ms"],
            "cpu_ms": msum["cpu_ms"],
            "gpu_event_ms": msum["gpu_event_ms"],
            "unaccounted_gap_ms": msum["unaccounted_gap_ms"],
            "peak_rss_mib": msum["peak_rss_mib"],
            "peak_cuda_mib": msum["peak_cuda_mib"],
            "calls": msum["calls"],
            "failures": msum["failures"],
            "productive_work_units": msum["productive_work_units"],
            "phase_count_seen": msum["phase_count_seen"],
            "missing_phases": msum["missing_phases"],
            "section5_lock_phase_count": msum["section5_lock_phase_count"],
            "detection_flags": msum["detection_flags"],
            "status": msum["status"],
            "eligible_for_superiority": msum["eligible_for_superiority"],
            "phases_wall_ms": {k: round(v["wall_ms"], 3) for k, v in msum["phases"].items()},
        },
        "_block_work_ns": block_work_ns,
    }


def clopper_pearson_95(k: int, n_trials: int) -> list[float]:
    """Exact two-sided 95% Clopper-Pearson binomial confidence interval."""
    if n_trials <= 0:
        return [0.0, 1.0]
    lo = 0.0 if k == 0 else float(scipy.stats.beta.ppf(0.025, k, n_trials - k + 1))
    hi = 1.0 if k == n_trials else float(scipy.stats.beta.ppf(0.975, k + 1, n_trials - k))
    return [round(lo, 6), round(hi, 6)]


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Exact step-down Holm-Bonferroni adjusted p-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(p_values[idx]))
        running_max = max(running_max, val)
        adj[idx] = round(running_max, 6)
    return adj


def cluster_bootstrap_contrasts(
    records: list[dict[str, Any]],
    *,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = 44049999,
    alpha: float = ALPHA,
    delta_min: float = DELTA_MIN_ACC,
) -> dict[str, Any]:
    """Paired cluster-bootstrap simultaneous 95% CIs (B=4000) + Holm-Bonferroni."""
    by_key: dict[tuple[str, int, str], float] = {
        (r["world"], int(r["seed"]), r["arm"]): float(r["hits_deployed_blocks"]) / float(r["deployed_reads"])
        for r in records
    }
    worlds_present = [w for w in WORLDS if any(r["world"] == w for r in records)]
    comparators = [a for a in ARMS_J2 if a != "random_bundle_joint"]

    rng = np.random.default_rng(int(bootstrap_seed))
    primary_entries: list[dict[str, Any]] = []
    boot_mat_by_world: dict[str, np.ndarray] = {}
    obs_by_world: dict[str, np.ndarray] = {}
    se_by_world: dict[str, np.ndarray] = {}

    for w in worlds_present:
        seeds = sorted({int(r["seed"]) for r in records if r["world"] == w})
        n_c = len(seeds)
        diffs = np.empty((len(comparators), n_c), dtype=np.float64)
        for j, comp in enumerate(comparators):
            diffs[j] = [
                by_key[(w, s, "random_bundle_joint")] - by_key[(w, s, comp)] for s in seeds
            ]
        obs = diffs.mean(axis=1)
        sd = diffs.std(axis=1, ddof=1) if n_c > 1 else np.zeros(len(comparators))
        se = np.where(sd > 0.0, sd / math.sqrt(n_c), 0.0)

        idx_draw = rng.integers(0, n_c, size=(bootstrap_resamples, n_c))
        # Shape: (len(comparators), B)
        boot_means = diffs[:, idx_draw].mean(axis=2)
        centered = boot_means - obs[:, None]
        boot_mat_by_world[w] = centered
        obs_by_world[w] = obs
        se_by_world[w] = se

        # World-level simultaneous band (sup over 6 comparators on common centered scale).
        world_sup = np.max(np.abs(centered), axis=0)
        q_world = float(np.quantile(world_sup, 1.0 - alpha))

        for j, comp in enumerate(comparators):
            b_c = centered[j]
            lo_pt, hi_pt = np.quantile(boot_means[j], [alpha / 2.0, 1.0 - alpha / 2.0])
            p_two = float((1 + np.sum(np.abs(b_c) >= abs(obs[j]) - 1e-15)) / (bootstrap_resamples + 1))
            primary_entries.append(
                {
                    "world": w,
                    "ref_arm": "random_bundle_joint",
                    "comparator": comp,
                    "n_clusters": n_c,
                    "diff_mean": round(float(obs[j]), 6),
                    "diff_sd": round(float(sd[j]), 6),
                    "ci95_pointwise": [round(float(lo_pt), 6), round(float(hi_pt), 6)],
                    "ci95_sim_world": [
                        round(float(obs[j] - q_world), 6),
                        round(float(obs[j] + q_world), 6),
                    ],
                    "p_boot_two_sided": round(p_two, 6),
                    "sim_world_q": round(q_world, 6),
                }
            )

    # Global simultaneous band (sup over all worlds * 6 comparators = 24 contrasts).
    all_centered = np.vstack([boot_mat_by_world[w] for w in worlds_present])
    q_global = float(np.quantile(np.max(np.abs(all_centered), axis=0), 1.0 - alpha))
    global_p = [e["p_boot_two_sided"] for e in primary_entries]
    global_holm = holm_bonferroni(global_p)
    for i, e in enumerate(primary_entries):
        d = e["diff_mean"]
        e["ci95_sim_global"] = [round(d - q_global, 6), round(d + q_global, 6)]
        e["p_holm_global_m24"] = global_holm[i]

    # Per-world Holm-Bonferroni (m=6).
    for w in worlds_present:
        idxs = [i for i, e in enumerate(primary_entries) if e["world"] == w]
        w_holm = holm_bonferroni([primary_entries[i]["p_boot_two_sided"] for i in idxs])
        for pos, i in enumerate(idxs):
            primary_entries[i]["p_holm_world_m6"] = w_holm[pos]
            primary_entries[i]["clears_delta_min_1pp"] = bool(
                primary_entries[i]["ci95_sim_world"][0] > delta_min
            )

    # Secondary reference contrasts for exact_full_enum_small vs simple controls + joint.
    sec_pairs = [
        ("exact_full_enum_small", "random_bundle_joint"),
        ("exact_full_enum_small", "direct_reinvest"),
        ("exact_full_enum_small", "unary_screen"),
        ("exact_full_enum_small", "cheap_proxy"),
    ]
    secondary_entries: list[dict[str, Any]] = []
    sec_p_list: list[float] = []
    for w in worlds_present:
        seeds = sorted({int(r["seed"]) for r in records if r["world"] == w})
        n_c = len(seeds)
        idx_draw = rng.integers(0, n_c, size=(bootstrap_resamples, n_c))
        for ref, comp in sec_pairs:
            d_arr = np.asarray([by_key[(w, s, ref)] - by_key[(w, s, comp)] for s in seeds], dtype=np.float64)
            obs_m = float(d_arr.mean())
            bm = d_arr[idx_draw].mean(axis=1)
            lo_pt, hi_pt = np.quantile(bm, [alpha / 2.0, 1.0 - alpha / 2.0])
            p_two = float((1 + np.sum(np.abs(bm - obs_m) >= abs(obs_m) - 1e-15)) / (bootstrap_resamples + 1))
            sec_p_list.append(p_two)
            secondary_entries.append(
                {
                    "world": w,
                    "ref_arm": ref,
                    "comparator": comp,
                    "n_clusters": n_c,
                    "diff_mean": round(obs_m, 6),
                    "ci95_pointwise": [round(float(lo_pt), 6), round(float(hi_pt), 6)],
                    "p_boot_two_sided": round(p_two, 6),
                }
            )
    sec_holm = holm_bonferroni(sec_p_list)
    for i, e in enumerate(secondary_entries):
        e["p_holm_secondary"] = sec_holm[i]

    beats_all: dict[str, bool] = {}
    for w in worlds_present:
        beats_all[w] = all(
            e["clears_delta_min_1pp"]
            for e in primary_entries
            if e["world"] == w and e["comparator"] in SIMPLE_CONTROLS
        )

    return {
        "bootstrap_resamples": int(bootstrap_resamples),
        "bootstrap_seed": int(bootstrap_seed),
        "cluster_unit": "independent_seed_cluster",
        "alpha": float(alpha),
        "delta_min": float(delta_min),
        "global_sim_q": round(q_global, 6),
        "primary_family_random_bundle_joint": primary_entries,
        "secondary_family_exact_enum": secondary_entries,
        "beats_all_simple_controls_1pp": beats_all,
    }


def _aggregate_world_arm(records: list[dict[str, Any]], world_name: str, arm: str) -> dict[str, Any]:
    sub = [r for r in records if r["world"] == world_name and r["arm"] == arm]
    n_s = len(sub)
    acc_dep = np.asarray([r["acc_deployed_blocks"] for r in sub], dtype=np.float64)
    acc_all = np.asarray([r["acc_all_blocks"] for r in sub], dtype=np.float64)
    wall = np.asarray([r["meter"]["wall_union_ms"] for r in sub], dtype=np.float64)
    paid_total = sum(int(r["paid"]) for r in sub)
    seeds_with_paid = sum(1 for r in sub if int(r["paid"]) > 0)
    changed_total = sum(int(r["changed"]) for r in sub)
    audits_total = sum(int(r["audits"]) for r in sub)
    failures_total = sum(int(r["failures"]) for r in sub)
    tested_total = sum(int(r["tested_candidates"]) for r in sub)
    accepted_total = sum(int(r["accepted_candidates"]) for r in sub)
    false_total = sum(int(r["false_discoveries"]) for r in sub)
    any_false_seeds = sum(1 for r in sub if r["any_false_discovery"])
    fdp_mean = float(np.mean([r["fdp"] for r in sub]))
    cond_fdr = (false_total / float(accepted_total)) if accepted_total > 0 else None

    if paid_total == 0:
        act_eff: Any = UNESTIMATED_ZERO_EXPOSURE
    else:
        tot_ov_ticks = sum(int(r["activated_reconstruction_effect"]["override_ticks_paid"]) for r in sub if isinstance(r["activated_reconstruction_effect"], dict))
        tot_ov_sum = sum(float(r["activated_reconstruction_effect"]["oracle_override_gain_sum"]) for r in sub if isinstance(r["activated_reconstruction_effect"], dict))
        tot_all_sum = sum(float(r["activated_reconstruction_effect"]["oracle_gain_all_ticks_sum"]) for r in sub if isinstance(r["activated_reconstruction_effect"], dict))
        act_eff = {
            "oracle_override_gain_sum": round(tot_ov_sum, 6),
            "oracle_override_gain_mean_per_tick": round(tot_ov_sum / float(tot_ov_ticks), 6) if tot_ov_ticks > 0 else None,
            "override_ticks_paid": tot_ov_ticks,
            "oracle_gain_all_ticks_sum": round(tot_all_sum, 6),
        }

    # Aggregate candidate calibration weighted by scored count.
    c_n = sum(int(r["candidate_calibration"]["n_scored"]) for r in sub)
    c_mae = (
        sum(float(r["candidate_calibration"]["mean_abs_err"]) * int(r["candidate_calibration"]["n_scored"]) for r in sub if r["candidate_calibration"]["n_scored"] > 0) / c_n
        if c_n > 0
        else None
    )
    c_brier = (
        sum(float(r["candidate_calibration"]["mean_brier"]) * int(r["candidate_calibration"]["n_scored"]) for r in sub if r["candidate_calibration"]["n_scored"] > 0) / c_n
        if c_n > 0
        else None
    )
    c_ece_vals = [float(r["candidate_calibration"]["ece_5bin"]) for r in sub if r["candidate_calibration"]["n_scored"] > 0]
    c_ece = float(np.mean(c_ece_vals)) if c_ece_vals else None

    # Aggregate per-block calibration across all blocks and seeds.
    all_blk = [blk for r in sub for blk in r["per_block"]]
    blk_cal_err = float(np.mean([blk["cal_err"] for blk in all_blk]))
    blk_brier = float(np.mean([blk["brier"] for blk in all_blk]))
    q50, q90 = np.quantile(wall, [0.5, 0.9])

    out: dict[str, Any] = {
        "world": world_name,
        "arm": arm,
        "n_seeds": n_s,
        "acc_deployed_mean": round(float(acc_dep.mean()), 6),
        "acc_deployed_sd": round(float(acc_dep.std(ddof=1)) if n_s > 1 else 0.0, 6),
        "acc_all_mean": round(float(acc_all.mean()), 6),
        "total_paid": paid_total,
        "seeds_with_paid": seeds_with_paid,
        "total_changed": changed_total,
        "total_audits": audits_total,
        "total_failures": failures_total,
        "activated_reconstruction_effect": act_eff,
        "tested_candidates_total": tested_total,
        "accepted_candidates_total": accepted_total,
        "false_discoveries_total": false_total,
        "empirical_fdr": round(fdp_mean, 6),
        "conditional_fdr": round(cond_fdr, 6) if cond_fdr is not None else None,
        "fwer": round(any_false_seeds / float(n_s), 6),
        "fwer_cp95_ci": clopper_pearson_95(any_false_seeds, n_s),
        "candidate_calibration": {
            "n_scored": c_n,
            "mean_abs_err": round(c_mae, 6) if c_mae is not None else None,
            "mean_brier": round(c_brier, 6) if c_brier is not None else None,
            "mean_seed_ece_5bin": round(c_ece, 6) if c_ece is not None else None,
        },
        "block_calibration": {
            "mean_abs_cal_err": round(blk_cal_err, 6),
            "mean_brier": round(blk_brier, 6),
        },
        "total_retained": sum(int(r["retained_count"]) for r in sub),
        "total_withdrawals": sum(int(r["expired_count"]) for r in sub),
        "total_reentries": sum(int(r["reentered_count"]) for r in sub),
        "total_stale_incumbent_post_shift": sum(int(r["stale_incumbent_post_shift"]) for r in sub),
        "total_extra_mlp_steps": sum(int(r["extra_mlp_steps"]) for r in sub),
        "total_enum_masks_checked": sum(int(r["enum_masks_checked"]) for r in sub),
        "b1_wall_union_ms": {
            "mean": round(float(wall.mean()), 6),
            "median": round(float(q50), 6),
            "p90": round(float(q90), 6),
            "min": round(float(wall.min()), 6),
            "max": round(float(wall.max()), 6),
        },
        "meter_all_valid": all(r["meter"]["status"] == "valid" for r in sub),
        "meter_missing_phase_runs": sum(1 for r in sub if r["meter"]["detection_flags"]["missing_phase"]),
        "meter_fake_wait_runs": sum(1 for r in sub if r["meter"]["detection_flags"]["fake_wait"]),
        "max_peak_rss_mib": round(max(float(r["meter"]["peak_rss_mib"]) for r in sub), 4),
    }
    if arm == "exact_full_enum_small":
        out["accepted_enum35_bonf_total"] = sum(int(r["accepted_enum35_bonf"] or 0) for r in sub)
        out["false_disc_enum35_bonf_total"] = sum(int(r["false_disc_enum35_bonf"] or 0) for r in sub)
    return out


def run_suite(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    blocks: int = BLOCKS,
    steps: int = MLP_STEPS,
    max_seeds_per_world: int | None = None,
    gpu_wait_s: float = 5.0,
) -> dict[str, Any]:
    """Run full N=32 × 4 worlds × 7 arms RC2 J2 validation suite and write evidence."""
    torch.set_num_threads(1)
    lock_info = load_j2_lock()
    gpu_gate = probe_gpu_idle_gate(wait_s=gpu_wait_s)
    versions = collect_versions_and_defaults()
    code_sha256 = {rel: sha256_file(REPO_ROOT / rel) for rel in _CODE_FILES}

    # Fixed equal warmup across MLP + bundle paths (never enters evidence).
    _ = run_one("null", lock_info["pools"]["null"][0], "random_bundle_joint", blocks=3, steps=1)
    _ = run_one("null", lock_info["pools"]["null"][0], "direct_reinvest", blocks=3, steps=1)

    config = {
        "node": NODE_ID,
        "worlds": list(WORLDS),
        "arms": list(ARMS_J2),
        "blocks": int(blocks),
        "looks": int(blocks - 1),
        "mlp_steps": int(steps),
        "bundle_g": BUNDLE_G,
        "bundle_m": BUNDLE_M,
        "delay_d": D,
        "cut_slot": CUT,
        "n_probes_per_arm": N_PROBES_PER_ARM,
        "alpha": ALPHA,
        "delta_min_acc": float(lock_info["delta_min_acc"]),
        "bootstrap_resamples": int(lock_info["bootstrap_resamples"]),
        "bootstrap_seed": int(lock_info["bootstrap_seed"]),
        "seeds_per_world": int(max_seeds_per_world) if max_seeds_per_world is not None else 32,
        "direct_reinvest_target": "matched_random_bundle_joint_per_block_wall_ns",
        "cheap_proxy_boundary": "prefix_only_slots_lt_CUT_minus_D",
        "exact_enum_masks": len(PAIR_TRIPLE_MASKS),
        "exact_enum_order_counts": {"pairs": 15, "triples": 20},
    }
    config_sha = sha256_json(config)

    suite_t0 = time.perf_counter_ns()
    records: list[dict[str, Any]] = []
    prefix_match_all = True

    for w in WORLDS:
        seeds = lock_info["pools"][w]
        if max_seeds_per_world is not None:
            seeds = seeds[: int(max_seeds_per_world)]
        for s in seeds:
            rb = run_one(w, s, "random_bundle_joint", blocks=blocks, steps=steps)
            target_ns = rb.pop("_block_work_ns")
            seed_recs = [rb]
            for arm in ARMS_J2:
                if arm == "random_bundle_joint":
                    continue
                rec = run_one(
                    w,
                    s,
                    arm,
                    blocks=blocks,
                    steps=steps,
                    target_block_work_ns=target_ns if arm == "direct_reinvest" else None,
                )
                rec.pop("_block_work_ns", None)
                seed_recs.append(rec)
            digests = {r["prefix_digest_sha256"] for r in seed_recs}
            if len(digests) != 1:
                prefix_match_all = False
                raise RuntimeError(f"prefix mismatch on ({w}, {s}): {digests}")
            # Emit arms in canonical ARMS_J2 order.
            order_map = {r["arm"]: r for r in seed_recs}
            for arm in ARMS_J2:
                records.append(order_map[arm])

    suite_wall_ms = (time.perf_counter_ns() - suite_t0) / 1e6

    per_world_arm: dict[str, dict[str, Any]] = {}
    zero_exposure_strata: list[dict[str, str]] = []
    for w in WORLDS:
        per_world_arm[w] = {}
        for arm in ARMS_J2:
            agg = _aggregate_world_arm(records, w, arm)
            per_world_arm[w][arm] = agg
            if agg["total_paid"] == 0:
                zero_exposure_strata.append({"world": w, "arm": arm})

    # Timing-ratio gates.
    arm_walls_all = {
        arm: [float(r["meter"]["wall_union_ms"]) for r in records if r["arm"] == arm]
        for arm in ARMS_J2
    }
    timing_all7 = evaluate_timing_ratio_gate(
        arm_walls_all,
        median_max=lock_info["median_ratio_max"],
        p90_max=lock_info["p90_ratio_max"],
    )
    timing_matched_overall = evaluate_timing_ratio_gate(
        {
            "direct_reinvest": arm_walls_all["direct_reinvest"],
            "random_bundle_joint": arm_walls_all["random_bundle_joint"],
        },
        median_max=lock_info["median_ratio_max"],
        p90_max=lock_info["p90_ratio_max"],
    )
    timing_matched_by_world = {
        w: evaluate_timing_ratio_gate(
            {
                "direct_reinvest": [
                    float(r["meter"]["wall_union_ms"])
                    for r in records
                    if r["world"] == w and r["arm"] == "direct_reinvest"
                ],
                "random_bundle_joint": [
                    float(r["meter"]["wall_union_ms"])
                    for r in records
                    if r["world"] == w and r["arm"] == "random_bundle_joint"
                ],
            },
            median_max=lock_info["median_ratio_max"],
            p90_max=lock_info["p90_ratio_max"],
        )
        for w in WORLDS
    }

    stats = cluster_bootstrap_contrasts(
        records,
        bootstrap_resamples=int(lock_info["bootstrap_resamples"]),
        bootstrap_seed=int(lock_info["bootstrap_seed"]),
        alpha=ALPHA,
        delta_min=float(lock_info["delta_min_acc"]),
    )

    null_fdr_all_le_005 = all(
        per_world_arm["null"][arm]["empirical_fdr"] <= 0.05 for arm in ARMS_J2
    )
    all_meters_valid = all(r["meter"]["status"] == "valid" for r in records)

    metadata: dict[str, Any] = {
        "record_type": "metadata",
        "schema": SCHEMA_VERSION,
        "node": NODE_ID,
        "default_promotion_allowed": False,
        "publication": "held_before_tag",
        "config": config,
        "config_sha256": config_sha,
        "code_sha256": code_sha256,
        "input_sha256": {
            LOCK_RELPATH: lock_info["lock_sha256"],
            PLAN_RELPATH: lock_info["plan_sha256"],
        },
        "environment": versions,
        "gpu_idle_gate": gpu_gate,
        "prefix_match_verified": prefix_match_all,
        "total_runs": len(records),
        "suite_wall_ms": round(suite_wall_ms, 3),
    }

    summary: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "node": NODE_ID,
        "default_promotion_allowed": False,
        "publication": "held_before_tag",
        "config": config,
        "config_sha256": config_sha,
        "code_sha256": code_sha256,
        "input_sha256": metadata["input_sha256"],
        "environment": versions,
        "gpu_idle_gate": gpu_gate,
        "prefix_match_verified": prefix_match_all,
        "total_runs": len(records),
        "suite_wall_ms": round(suite_wall_ms, 3),
        "all_meters_valid": all_meters_valid,
        "per_world_arm": per_world_arm,
        "timing_ratio_gates": {
            "direct_reinvest_vs_random_bundle_joint_overall": timing_matched_overall,
            "direct_reinvest_vs_random_bundle_joint_by_world": timing_matched_by_world,
            "all_7_arms_raw_unmatched": timing_all7,
        },
        "cluster_bootstrap_holm": stats,
        "honest_verdict": {
            "null_fdr_all_arms_le_005": null_fdr_all_le_005,
            "beats_all_simple_controls_1pp_by_world": stats["beats_all_simple_controls_1pp"],
            "zero_exposure_strata": zero_exposure_strata,
            "zero_exposure_rule": UNESTIMATED_ZERO_EXPOSURE,
            "default_promotion_allowed": False,
            "exploratory_note": (
                "Any stratum with paid == 0 is reported strictly as unestimated_zero_exposure; "
                "runtime defaults (direct / mlp / observe_only / active=OFF) remain unchanged."
            ),
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    jsonl_path = out_dir / "joint.jsonl"

    summary_bytes = (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode("utf-8")
    summary_path.write_bytes(summary_bytes)
    summary_sha = hashlib.sha256(summary_bytes).hexdigest()

    footer = {
        "record_type": "summary_pointer",
        "summary_file": "summary.json",
        "summary_sha256": summary_sha,
        "total_runs": len(records),
        "all_meters_valid": all_meters_valid,
        "null_fdr_all_arms_le_005": null_fdr_all_le_005,
        "beats_all_simple_controls_1pp_by_world": stats["beats_all_simple_controls_1pp"],
        "zero_exposure_strata_count": len(zero_exposure_strata),
    }

    with jsonl_path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(metadata, sort_keys=True, separators=(",", ":")) + "\n")
        for rec in records:
            fh.write(json.dumps(rec, sort_keys=True, separators=(",", ":")) + "\n")
        fh.write(json.dumps(footer, sort_keys=True, separators=(",", ":")) + "\n")

    return {
        "jsonl_path": str(jsonl_path),
        "jsonl_bytes": int(jsonl_path.stat().st_size),
        "jsonl_sha256": sha256_file(jsonl_path),
        "summary_path": str(summary_path),
        "summary_sha256": summary_sha,
        "total_runs": len(records),
        "suite_wall_ms": round(suite_wall_ms, 3),
        "all_meters_valid": all_meters_valid,
        "null_fdr_all_arms_le_005": null_fdr_all_le_005,
        "beats_all_simple_controls_1pp_by_world": stats["beats_all_simple_controls_1pp"],
        "timing_matched_overall": timing_matched_overall["passed"],
        "timing_matched_median_ratio": timing_matched_overall["median_ratio"],
        "timing_matched_p90_ratio": timing_matched_overall["p90_ratio"],
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--blocks", type=int, default=BLOCKS)
    parser.add_argument("--steps", type=int, default=MLP_STEPS)
    parser.add_argument("--max-seeds", type=int, default=None)
    parser.add_argument("--gpu-wait-s", type=float, default=5.0)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    res = run_suite(
        out_dir=args.out_dir,
        blocks=args.blocks,
        steps=args.steps,
        max_seeds_per_world=args.max_seeds,
        gpu_wait_s=args.gpu_wait_s,
    )
    print(json.dumps(res, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
