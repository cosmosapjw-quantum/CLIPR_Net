"""Research-only exhaustive exact-enumeration witnesses for relational statistic sufficiency (A01).

Coordinate convention (matching ``clipr_net.decision.BITS`` and ``studies/joint/generators.py``):
- 6-bit cube (``N = 64``): ``(r, u, w, v, m, a) = (bit 0, bit 1, bit 2, bit 3, bit 4, bit 5)``,
  with signed coordinates ``s_i = 2 * bit_i - 1``.
- 4-bit cube (``N = 16``): ``(r, u, v, a) = (bit 0, bit 1, bit 2, bit 3)``, embedded into the
  6-bit cube at bit indices ``(0, 1, 3, 5)``.

All exact claims use pure-Python ``fractions.Fraction`` arithmetic over uniform contexts
``mu(x) = 2^{-d}`` and binary outcome ``Y | X=x ~ Bernoulli(p1(x))`` versus baseline arm 0
with constant expected reward ``B = 3/5`` (matching ``clipr_net.decision.BASE``), plus a
symmetric threshold sensitivity check ``B = 1/2``. Every 6-bit witness is cross-checked
against ``clipr_net.decision.recover`` and ``clipr_net.decision.action`` in NumPy.

STRICT SCOPE STATEMENT:
Every positive Bayes regret lower bound reported by this module applies STRICTLY to
decision rules whose distributional knowledge of ``P`` is restricted to the declared
summary statistic ``S(P)`` (marginals, declared pairwise/degree-2 summaries, and declared
code-aligned reconstruction residuals ``rho_M``). It does NOT claim any universal lower
bound over all GNNs, MLPs, CNNs, or learners with access to raw labeled samples ``(X, Y)``
or role-bound relational statistics.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from collections.abc import Callable, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from clipr_net import decision
from clipr_net.contract import ContractError
from studies.joint.generators import _matched_member_table

D4 = 4
N4 = 1 << D4
D6 = 6
N6 = 1 << D6

# 4-bit indices: (r, u, v, a)
R4, U4, V4, A4 = 0, 1, 2, 3
NAMES4 = ("r", "u", "v", "a")

# 6-bit indices matching clipr_net.decision / studies/joint/generators.py
R6, U6, W6, V6, M6, A6 = 0, 1, 2, 3, 4, 5
NAMES6 = ("r", "u", "w", "v", "m", "a")

HALF = Fraction(1, 2)
BASE_FRAC = Fraction(3, 5)
SYM_BASE_FRAC = Fraction(1, 2)
AMP_FRAC = Fraction(7, 20)
EPS_FRAC = Fraction(1, 20)

SCOPE_NOTE = (
    "Lower bounds apply strictly to decision rules restricted to the declared summary "
    "statistic S(P) (plus context x at decision time). No universal lower bound over "
    "all GNNs, MLPs, CNNs, or raw-sample learners is claimed."
)


def _pm(cell: int, bit: int) -> int:
    return 1 if ((cell >> bit) & 1) else -1


def _mux_pm(sel: int, d1: int, d2: int) -> int:
    return d1 if sel == 1 else d2


def _fmt_frac(val: Fraction) -> str:
    return f"{val.numerator}/{val.denominator}"


def _bit_name(d: int, idx: int) -> str:
    if d == D4:
        return NAMES4[idx]
    if d == D6:
        return NAMES6[idx]
    return f"b{idx}"


def _mask_label(d: int, mask: int) -> str:
    if mask == 0:
        return "empty"
    return "".join(_bit_name(d, i) for i in range(d) if (mask >> i) & 1)


def role_exchange_bits(table: Sequence[Fraction], d: int, bit_i: int, bit_j: int) -> tuple[Fraction, ...]:
    """Return ``p1`` after exchanging coordinate roles ``bit_i <-> bit_j``."""
    n = 1 << d
    if len(table) != n or not (0 <= bit_i < d and 0 <= bit_j < d):
        raise ContractError("table length must equal 2^d and bit indices must be in 0..d-1")
    out = []
    for x in range(n):
        bi = (x >> bit_i) & 1
        bj = (x >> bit_j) & 1
        if bi == bj:
            y = x
        else:
            y = x ^ (1 << bit_i) ^ (1 << bit_j)
        out.append(table[y])
    return tuple(out)


def make_mux_pair(d: int, c: Fraction = AMP_FRAC) -> tuple[tuple[Fraction, ...], tuple[Fraction, ...]]:
    """Construct primary role-exchange mux pair ``(Q+, Q-)`` on ``d in {4, 6}``.

    ``Q+(x) = 1/2 + c * s_r * mux(s_a, s_u, s_v)`` and
    ``Q-(x) = 1/2 + c * s_r * mux(s_a, s_v, s_u) = Q+(swap_{u,v}(x))``.
    """
    if d == D4:
        r_i, u_i, v_i, a_i = R4, U4, V4, A4
    elif d == D6:
        r_i, u_i, v_i, a_i = R6, U6, V6, A6
    else:
        raise ContractError("d must be 4 or 6")
    n = 1 << d
    q_plus = tuple(
        HALF + c * _pm(x, r_i) * _mux_pm(_pm(x, a_i), _pm(x, u_i), _pm(x, v_i))
        for x in range(n)
    )
    q_minus = tuple(
        HALF + c * _pm(x, r_i) * _mux_pm(_pm(x, a_i), _pm(x, v_i), _pm(x, u_i))
        for x in range(n)
    )
    if any(not (0 <= p <= 1) for p in (*q_plus, *q_minus)):
        raise ContractError("amplitude c leaves [0, 1]")
    return q_plus, q_minus


def make_parity_pair(d: int, c: Fraction = AMP_FRAC) -> tuple[tuple[Fraction, ...], tuple[Fraction, ...]]:
    """Construct pure degree-3 parity role-exchange pair ``(s_r s_u s_a, s_r s_v s_a)``."""
    if d == D4:
        r_i, u_i, v_i, a_i = R4, U4, V4, A4
    elif d == D6:
        r_i, u_i, v_i, a_i = R6, U6, V6, A6
    else:
        raise ContractError("d must be 4 or 6")
    n = 1 << d
    p_plus = tuple(HALF + c * _pm(x, r_i) * _pm(x, u_i) * _pm(x, a_i) for x in range(n))
    p_minus = tuple(HALF + c * _pm(x, r_i) * _pm(x, v_i) * _pm(x, a_i) for x in range(n))
    if any(not (0 <= p <= 1) for p in (*p_plus, *p_minus)):
        raise ContractError("amplitude c leaves [0, 1]")
    return p_plus, p_minus


def joint_marginals_exact(p1: Sequence[Fraction], d: int) -> dict[str, Any]:
    """All 1-variable marginals of ``(X_0, ..., X_{d-1}, Y)`` under uniform ``X``."""
    n = 1 << d
    if len(p1) != n:
        raise ContractError("expected 2^d probabilities")
    px = {
        _bit_name(d, i): {
            str(b): _fmt_frac(Fraction(sum(1 for x in range(n) if ((x >> i) & 1) == b), n))
            for b in (0, 1)
        }
        for i in range(d)
    }
    py1 = sum(p1, Fraction(0)) / n
    return {"P_X": px, "P_Y": {"0": _fmt_frac(1 - py1), "1": _fmt_frac(py1)}}


def pairwise_marginals_exact(p1: Sequence[Fraction], d: int) -> dict[str, Any]:
    """All 2-variable marginals ``P(X_i, X_j)`` and ``P(X_i, Y)`` under uniform ``X``."""
    n = 1 << d
    if len(p1) != n:
        raise ContractError("expected 2^d probabilities")
    pxx: dict[str, dict[str, str]] = {}
    for i, j in itertools.combinations(range(d), 2):
        key = f"{_bit_name(d, i)},{_bit_name(d, j)}"
        pxx[key] = {
            f"{bi}{bj}": _fmt_frac(
                Fraction(sum(1 for x in range(n) if ((x >> i) & 1) == bi and ((x >> j) & 1) == bj), n)
            )
            for bi in (0, 1)
            for bj in (0, 1)
        }
    pxy: dict[str, dict[str, str]] = {}
    for i in range(d):
        key = f"{_bit_name(d, i)},Y"
        vals: dict[str, str] = {}
        for bi in (0, 1):
            p_y1 = sum((p1[x] for x in range(n) if ((x >> i) & 1) == bi), Fraction(0)) / n
            p_x = Fraction(sum(1 for x in range(n) if ((x >> i) & 1) == bi), n)
            vals[f"{bi}0"] = _fmt_frac(p_x - p_y1)
            vals[f"{bi}1"] = _fmt_frac(p_y1)
        pxy[key] = vals
    return {"P_XX": pxx, "P_XY": pxy}


def fourier_coeff_exact(p1: Sequence[Fraction], d: int, subset_mask: int) -> Fraction:
    """Exact Fourier coefficient ``E[chi_S(X) * (p1(X) - 1/2)]``."""
    n = 1 << d
    if len(p1) != n or not (0 <= subset_mask < n):
        raise ContractError("invalid table length or subset mask")
    total = Fraction(0)
    bits = [i for i in range(d) if (subset_mask >> i) & 1]
    for x in range(n):
        parity = 1
        for i in bits:
            parity *= _pm(x, i)
        total += parity * (p1[x] - HALF)
    return total / n


def input_pair_outcome_exact(p1: Sequence[Fraction], d: int) -> dict[str, Any]:
    """All labeled 3-variable marginals ``P(X_i, X_j, Y)`` and degree-2 Fourier coeffs."""
    n = 1 << d
    if len(p1) != n:
        raise ContractError("expected 2^d probabilities")
    pxxy: dict[str, dict[str, str]] = {}
    deg2: dict[str, Fraction] = {}
    for i, j in itertools.combinations(range(d), 2):
        key = f"{_bit_name(d, i)},{_bit_name(d, j)}"
        vals: dict[str, str] = {}
        for bi in (0, 1):
            for bj in (0, 1):
                p_y1 = sum(
                    (p1[x] for x in range(n) if ((x >> i) & 1) == bi and ((x >> j) & 1) == bj),
                    Fraction(0),
                ) / n
                p_xx = Fraction(
                    sum(1 for x in range(n) if ((x >> i) & 1) == bi and ((x >> j) & 1) == bj), n
                )
                vals[f"{bi}{bj}0"] = _fmt_frac(p_xx - p_y1)
                vals[f"{bi}{bj}1"] = _fmt_frac(p_y1)
        pxxy[key] = vals
        deg2[key] = fourier_coeff_exact(p1, d, (1 << i) | (1 << j))
    return {
        "P_XXY": pxxy,
        "deg2_fourier": {k: _fmt_frac(v) for k, v in deg2.items()},
        "deg2_unlabeled_spectrum": [_fmt_frac(v) for v in sorted(deg2.values())],
    }


def recover_exact(p1: Sequence[Fraction], mask: int, d: int) -> tuple[Fraction, ...]:
    """Exact rational conditional mean matching ``clipr_net.decision.recover``."""
    n = 1 << d
    if len(p1) != n or not (0 <= mask < n):
        raise ContractError("need 2^d table and mask in 0..2^d-1")
    buckets: dict[int, list[Fraction]] = {}
    for x in range(n):
        buckets.setdefault(x & mask, []).append(p1[x])
    return tuple(sum(buckets[x & mask], Fraction(0)) / len(buckets[x & mask]) for x in range(n))


def rho2_all_masks_exact(p1: Sequence[Fraction], d: int) -> dict[int, Fraction]:
    """Exact squared L2 residual ``rho_M^2`` across every mask ``M in 0..2^d-1``."""
    n = 1 << d
    out: dict[int, Fraction] = {}
    for mask in range(n):
        rec = recover_exact(p1, mask, d)
        out[mask] = sum((p1[x] - rec[x]) ** 2 for x in range(n)) / n
    return out


def rho_spectrum_by_size(rho2_map: dict[int, Fraction], d: int) -> dict[str, list[str]]:
    """Cardinality-grouped sorted ``rho_M^2`` spectrum across all ``2^d`` masks."""
    grouped: dict[int, list[Fraction]] = {k: [] for k in range(d + 1)}
    for mask, val in rho2_map.items():
        grouped[mask.bit_count()].append(val)
    return {str(k): [_fmt_frac(v) for v in sorted(vals)] for k, vals in grouped.items()}


def bayes_optimal_actions(p1: Sequence[Fraction], base: Fraction = BASE_FRAC) -> tuple[int, ...]:
    """Exact Bayes-optimal binary action matching ``clipr_net.decision.action`` tie rule."""
    return tuple(1 if p > base else 0 for p in p1)


def policy_regret_exact(
    p1: Sequence[Fraction], policy: Sequence[Fraction | int], base: Fraction = BASE_FRAC
) -> Fraction:
    """Exact expected regret of (possibly randomized) ``policy[x] = Pr(A=1 | X=x)``."""
    n = len(p1)
    if len(policy) != n:
        raise ContractError("policy length must match table length")
    total = Fraction(0)
    for x in range(n):
        q = Fraction(policy[x])
        r1 = base - p1[x] if p1[x] < base else Fraction(0)
        r0 = p1[x] - base if p1[x] > base else Fraction(0)
        total += q * r1 + (1 - q) * r0
    return total / n


def fiber_bayes_regret_exact(
    tables: Sequence[Sequence[Fraction]], base: Fraction = BASE_FRAC
) -> dict[str, Any]:
    """Exact uniform-prior Bayes regret lower bound over all policies ``pi(x) in [0, 1]``."""
    if not tables:
        raise ContractError("fiber must be nonempty")
    m = len(tables)
    n = len(tables[0])
    if any(len(t) != n for t in tables):
        raise ContractError("all tables in fiber must share length")
    q_star: list[int] = []
    min_sum = Fraction(0)
    err_sum = 0
    for x in range(n):
        r1 = sum((base - t[x] for t in tables if t[x] < base), Fraction(0))
        r0 = sum((t[x] - base for t in tables if t[x] > base), Fraction(0))
        if r1 < r0:
            q_star.append(1)
            min_sum += r1
        else:
            q_star.append(0)
            min_sum += r0
        votes_1 = sum(1 for t in tables if t[x] > base)
        votes_0 = m - votes_1
        err_sum += min(votes_1, votes_0)
    bayes_regret = min_sum / (m * n)
    per_table = [policy_regret_exact(t, q_star, base) for t in tables]
    max_regret = max(per_table)
    return {
        "fiber_size": m,
        "base": _fmt_frac(base),
        "bayes_regret_exact": _fmt_frac(bayes_regret),
        "bayes_regret_float": float(bayes_regret),
        "bayes_error_exact": _fmt_frac(Fraction(err_sum, m * n)),
        "bayes_error_float": float(Fraction(err_sum, m * n)),
        "shared_bayes_policy_per_world_max_regret": _fmt_frac(max_regret),
        "minimax_tight_at_uniform_prior": max_regret == bayes_regret,
        "per_world_regret_under_shared_bayes_policy": [_fmt_frac(r) for r in per_table],
    }


def two_point_analysis_exact(
    p_plus: Sequence[Fraction], p_minus: Sequence[Fraction], base: Fraction = BASE_FRAC
) -> dict[str, Any]:
    """Exact two-point Bayes/minimax regret and action-disagreement analysis."""
    n = len(p_plus)
    a_plus = bayes_optimal_actions(p_plus, base)
    a_minus = bayes_optimal_actions(p_minus, base)
    disagree = sum(1 for x in range(n) if a_plus[x] != a_minus[x])
    res = fiber_bayes_regret_exact((p_plus, p_minus), base)
    res["disagree_count"] = disagree
    res["total_contexts"] = n
    res["disagree_fraction"] = _fmt_frac(Fraction(disagree, n))
    return res


def verify_decision_api_6bit(
    p1: Sequence[Fraction], base: Fraction = BASE_FRAC
) -> dict[str, Any]:
    """Cross-check exact ``Fraction`` ``recover``/``rho2``/``action`` against ``clipr_net.decision``."""
    if len(p1) != N6:
        raise ContractError("decision API cross-check requires 64-entry table")
    if base != BASE_FRAC:
        raise ContractError("decision.BASE is fixed at 3/5")
    p1_arr = np.array([float(q) for q in p1], dtype=np.float64)
    net = np.tile(p1_arr, (decision.ARMS, 1))
    max_rec_err = 0.0
    max_rho2_err = 0.0
    action_mismatches = 0
    for mask in range(N6):
        rec_exact = recover_exact(p1, mask, D6)
        rec_exact_f = np.array([float(q) for q in rec_exact], dtype=np.float64)
        masks = np.full(decision.ARMS, mask, dtype=np.int64)
        rec_api = decision.recover(net, masks)[0]
        rec_err = float(np.max(np.abs(rec_api - rec_exact_f)))
        max_rec_err = max(max_rec_err, rec_err)
        rho2_ex = float(sum((p1[x] - rec_exact[x]) ** 2 for x in range(N6)) / N6)
        rho2_api = float(np.mean((p1_arr - rec_api) ** 2))
        max_rho2_err = max(max_rho2_err, abs(rho2_api - rho2_ex))
        vals = np.vstack([rec_api, np.zeros((decision.ARMS - 1, N6), dtype=np.float64)])
        act_api = (decision.action(vals) == 1).astype(int)
        act_ex = np.array(bayes_optimal_actions(rec_exact, base), dtype=int)
        action_mismatches += int(np.sum(act_api != act_ex))
    # Also check decision.proposal 1-character mask regret against exact lower bound.
    rho2_map = rho2_all_masks_exact(p1, D6)
    max_abs_deg1 = max(abs(fourier_coeff_exact(p1, D6, 1 << i)) for i in range(D6))
    tied_1char = [
        1 << i for i in range(D6) if abs(fourier_coeff_exact(p1, D6, 1 << i)) == max_abs_deg1
    ]
    prop_regrets = []
    for mask in tied_1char:
        rec = recover_exact(p1, mask, D6)
        act = bayes_optimal_actions(rec, base)
        prop_regrets.append(policy_regret_exact(p1, act, base))
    return {
        "masks_checked": N6,
        "max_recover_abs_error": max_rec_err,
        "max_rho2_abs_error": max_rho2_err,
        "action_mismatches_across_all_masks": action_mismatches,
        "one_char_tied_masks": [_mask_label(D6, m) for m in tied_1char],
        "one_char_min_regret": _fmt_frac(min(prop_regrets)),
        "one_char_max_regret": _fmt_frac(max(prop_regrets)),
        "one_char_rho2": _fmt_frac(rho2_map[tied_1char[0]]),
    }


def _d4_sign_matrix() -> np.ndarray:
    bits = (np.arange(N4)[:, None] >> np.arange(D4)) & 1
    return (2 * bits - 1).astype(np.int8)


def _d4_all_boolean_functions() -> np.ndarray:
    idx = np.arange(1 << N4, dtype=np.uint32)[:, None]
    bits = (idx >> np.arange(N4, dtype=np.uint32)) & 1
    return (2 * bits.astype(np.int8) - 1)


def _d4_rho2_numerators(f_int: np.ndarray) -> tuple[int, ...]:
    """Exact numerator of ``16 * rho_M^2`` for ``f_int in {-1, +1}^16`` across all 16 masks."""
    f = f_int.astype(np.float64)
    idx = np.arange(N4)
    out = []
    for mask in range(N4):
        group = idx & mask
        rec = np.empty(N4, dtype=np.float64)
        for val in np.unique(group):
            sel = group == val
            rec[sel] = f[sel].mean()
        # Because bucket sizes are powers of two (1,2,4,8,16), sum((f-rec)^2) is exact in float64.
        num_f = float(np.sum((f - rec) ** 2))
        num_i = int(round(num_f))
        if abs(num_f - num_i) > 1e-12:
            raise ContractError("non-integer rho2 numerator in d=4 Boolean check")
        out.append(num_i)
    return tuple(out)


def _d4_rho_spectrum_numerators(rho2_nums: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    grouped: dict[int, list[int]] = {k: [] for k in range(D4 + 1)}
    for mask, num in enumerate(rho2_nums):
        grouped[mask.bit_count()].append(num)
    return tuple(tuple(sorted(grouped[k])) for k in range(D4 + 1))


def _d4_func_to_frac_table(f_int: np.ndarray, c: Fraction = AMP_FRAC) -> tuple[Fraction, ...]:
    return tuple(HALF + c * int(v) for v in f_int.tolist())


def _d4_func_bitmask(f_int: np.ndarray) -> int:
    val = 0
    for x, s in enumerate(f_int.tolist()):
        if s == 1:
            val |= 1 << x
    return val


def exhaustive_policy_enumeration_d4(
    p_plus: Sequence[Fraction], p_minus: Sequence[Fraction], base: Fraction = BASE_FRAC
) -> dict[str, Any]:
    """Brute-force check over ALL ``2^16 = 65,536`` deterministic policies ``{0,1}^4 -> {0,1}``."""
    pp = np.array([float(q) for q in p_plus], dtype=np.float64)
    pm = np.array([float(q) for q in p_minus], dtype=np.float64)
    b = float(base)
    r1_p = np.maximum(0.0, b - pp)
    r0_p = np.maximum(0.0, pp - b)
    r1_m = np.maximum(0.0, b - pm)
    r0_m = np.maximum(0.0, pm - b)
    idx = np.arange(1 << N4, dtype=np.uint32)[:, None]
    pol = ((idx >> np.arange(N4, dtype=np.uint32)) & 1).astype(np.float64)
    reg_p = (pol @ (r1_p - r0_p) + r0_p.sum()) / N4
    reg_m = (pol @ (r1_m - r0_m) + r0_m.sum()) / N4
    avg_reg = 0.5 * (reg_p + reg_m)
    max_reg = np.maximum(reg_p, reg_m)
    min_avg = float(avg_reg.min())
    min_max = float(max_reg.min())
    n_avg_opt = int(np.sum(np.isclose(avg_reg, min_avg, rtol=0.0, atol=1e-15)))
    n_max_opt = int(np.sum(np.isclose(max_reg, min_max, rtol=0.0, atol=1e-15)))
    expected = two_point_analysis_exact(p_plus, p_minus, base)
    if abs(min_avg - expected["bayes_regret_float"]) > 1e-15:
        raise ContractError("exhaustive policy enumeration disagrees with exact Bayes regret")
    return {
        "policies_enumerated": 1 << N4,
        "base": _fmt_frac(base),
        "min_avg_regret": min_avg,
        "min_avg_regret_exact_match": expected["bayes_regret_exact"],
        "n_avg_minimizers": n_avg_opt,
        "min_max_regret": min_max,
        "n_max_minimizers": n_max_opt,
    }


def exhaustive_boolean_fiber_d4(
    target_f: np.ndarray,
    *,
    match_all_rho2: bool = False,
    match_rho_spectrum: bool = False,
    extra_subsets: Sequence[int] = (),
    base: Fraction = BASE_FRAC,
) -> dict[str, Any]:
    """Scan ALL ``2^16 = 65,536`` Boolean functions ``f in {-1,+1}^16`` matching declared stats."""
    s = _d4_sign_matrix()
    subsets = [m for m in range(N4) if m.bit_count() <= 2]
    for m in extra_subsets:
        if m not in subsets:
            subsets.append(m)
    basis = np.array(
        [
            np.prod(s[:, [i for i in range(D4) if (m >> i) & 1]], axis=1)
            if m
            else np.ones(N4, dtype=np.int8)
            for m in subsets
        ],
        dtype=np.int8,
    )
    f_all = _d4_all_boolean_functions()
    target_proj = basis @ target_f.astype(np.int8)
    all_proj = f_all.astype(np.int16) @ basis.T.astype(np.int16)
    hit_idx = np.flatnonzero(np.all(all_proj == target_proj.astype(np.int16)[None, :], axis=1))
    candidates = [f_all[i] for i in hit_idx.tolist()]
    if match_all_rho2:
        ref_rho = _d4_rho2_numerators(target_f)
        candidates = [f for f in candidates if _d4_rho2_numerators(f) == ref_rho]
    if match_rho_spectrum:
        ref_spec = _d4_rho_spectrum_numerators(_d4_rho2_numerators(target_f))
        candidates = [f for f in candidates if _d4_rho_spectrum_numerators(_d4_rho2_numerators(f)) == ref_spec]
    tables = [_d4_func_to_frac_table(f) for f in candidates]
    regret_info = fiber_bayes_regret_exact(tables, base)
    return {
        "universe_size": 1 << N4,
        "declared_subsets": [_mask_label(D4, m) for m in subsets],
        "match_all_rho2": match_all_rho2,
        "match_rho_spectrum": match_rho_spectrum,
        "deg_le2_candidate_count": int(hit_idx.size),
        "fiber_bitmasks": [_d4_func_bitmask(f) for f in candidates],
        **regret_info,
    }


def _stat_equality_summary(
    p_plus: Sequence[Fraction], p_minus: Sequence[Fraction], d: int
) -> dict[str, Any]:
    m_plus, m_minus = joint_marginals_exact(p_plus, d), joint_marginals_exact(p_minus, d)
    pw_plus, pw_minus = pairwise_marginals_exact(p_plus, d), pairwise_marginals_exact(p_minus, d)
    d2_plus, d2_minus = input_pair_outcome_exact(p_plus, d), input_pair_outcome_exact(p_minus, d)
    rho_plus, rho_minus = rho2_all_masks_exact(p_plus, d), rho2_all_masks_exact(p_minus, d)
    spec_plus, spec_minus = rho_spectrum_by_size(rho_plus, d), rho_spectrum_by_size(rho_minus, d)
    diff_masks = [_mask_label(d, m) for m in range(1 << d) if rho_plus[m] != rho_minus[m]]
    diff_deg2 = [
        k for k in d2_plus["deg2_fourier"] if d2_plus["deg2_fourier"][k] != d2_minus["deg2_fourier"][k]
    ]
    return {
        "marginals_equal": m_plus == m_minus,
        "pairwise_P_XX_equal": pw_plus["P_XX"] == pw_minus["P_XX"],
        "pairwise_P_XY_equal": pw_plus["P_XY"] == pw_minus["P_XY"],
        "labeled_deg2_P_XXY_equal": d2_plus["P_XXY"] == d2_minus["P_XXY"],
        "labeled_deg2_diffs": diff_deg2,
        "unlabeled_deg2_spectrum_equal": (
            d2_plus["deg2_unlabeled_spectrum"] == d2_minus["deg2_unlabeled_spectrum"]
        ),
        "all_individual_masks_rho2_equal": len(diff_masks) == 0,
        "diff_rho2_mask_count": len(diff_masks),
        "diff_rho2_masks_sample": diff_masks[:8],
        "rho2_cardinality_spectrum_equal": spec_plus == spec_minus,
        "P_Y_plus": m_plus["P_Y"]["1"],
        "P_Y_minus": m_minus["P_Y"]["1"],
        "deg2_nonzero_plus": {
            k: v for k, v in d2_plus["deg2_fourier"].items() if v != "0/1"
        },
        "deg2_nonzero_minus": {
            k: v for k, v in d2_minus["deg2_fourier"].items() if v != "0/1"
        },
        "rho2_cardinality_spectrum": spec_plus,
    }


def _check_sufficient_linear_span_d4() -> dict[str, Any]:
    """Non-Boolean rational relational grid where ``S_rel`` uniquely determines ``p1``."""
    s = _d4_sign_matrix()
    chi_ru = (s[:, R4] * s[:, U4]).astype(int)
    chi_rv = (s[:, R4] * s[:, V4]).astype(int)
    chi_rau = (s[:, R4] * s[:, A4] * s[:, U4]).astype(int)
    chi_rav = (s[:, R4] * s[:, A4] * s[:, V4]).astype(int)
    rel_masks = (
        (1 << R4) | (1 << U4),
        (1 << R4) | (1 << V4),
        (1 << R4) | (1 << A4) | (1 << U4),
        (1 << R4) | (1 << A4) | (1 << V4),
    )
    step = Fraction(1, 40)
    by_stat: dict[tuple[Fraction, ...], list[tuple[Fraction, ...]]] = {}
    grid = (-7, 0, 7)
    for c1, c2, c3, c4 in itertools.product(grid, repeat=4):
        raw = [c1 * chi_ru[x] + c2 * chi_rv[x] + c3 * chi_rau[x] + c4 * chi_rav[x] for x in range(N4)]
        if max(abs(v) for v in raw) > 20:
            continue
        p1 = tuple(HALF + step * v for v in raw)
        stat = tuple(fourier_coeff_exact(p1, D4, m) for m in rel_masks)
        by_stat.setdefault(stat, []).append(p1)
    q_plus, q_minus = make_mux_pair(D4)
    q_plus_in = q_plus in {t for group in by_stat.values() for t in group}
    q_minus_in = q_minus in {t for group in by_stat.values() for t in group}
    max_fiber = max(len(v) for v in by_stat.values())
    max_regret = max(
        Fraction(fiber_bayes_regret_exact(v, BASE_FRAC)["bayes_regret_exact"])
        for v in by_stat.values()
    )
    return {
        "family_size": sum(len(v) for v in by_stat.values()),
        "distinct_stat_values": len(by_stat),
        "contains_Q_plus": q_plus_in,
        "contains_Q_minus": q_minus_in,
        "declared_relational_stat": [_mask_label(D4, m) for m in rel_masks],
        "max_fiber_size": max_fiber,
        "max_bayes_regret_exact": _fmt_frac(max_regret),
        "max_bayes_regret_float": float(max_regret),
        "grid_step": _fmt_frac(step),
        "coeff_alphabet": list(grid),
    }


def _check_sufficient_role_recover_6bit() -> dict[str, Any]:
    """6-bit role-bound ``decision.recover`` control achieving exact zero Bayes regret."""
    q_plus, q_minus = make_mux_pair(D6)
    m_rel = (1 << R6) | (1 << U6) | (1 << V6) | (1 << A6)
    rec_plus = recover_exact(q_plus, m_rel, D6)
    rec_minus = recover_exact(q_minus, m_rel, D6)
    rho2_plus = rho2_all_masks_exact(q_plus, D6)[m_rel]
    rho2_minus = rho2_all_masks_exact(q_minus, D6)[m_rel]
    act_plus = bayes_optimal_actions(rec_plus, BASE_FRAC)
    act_minus = bayes_optimal_actions(rec_minus, BASE_FRAC)
    reg_plus = policy_regret_exact(q_plus, act_plus, BASE_FRAC)
    reg_minus = policy_regret_exact(q_minus, act_minus, BASE_FRAC)
    # Cross-check with clipr_net.decision.
    masks = np.full(decision.ARMS, m_rel, dtype=np.int64)
    np_plus = np.tile(np.array([float(x) for x in q_plus]), (decision.ARMS, 1))
    np_minus = np.tile(np.array([float(x) for x in q_minus]), (decision.ARMS, 1))
    rp_api = decision.recover(np_plus, masks)[0]
    rm_api = decision.recover(np_minus, masks)[0]
    ap_api = (
        decision.action(np.vstack([rp_api, np.zeros((decision.ARMS - 1, N6))])) == 1
    ).astype(int)
    am_api = (
        decision.action(np.vstack([rm_api, np.zeros((decision.ARMS - 1, N6))])) == 1
    ).astype(int)
    return {
        "relational_mask": _mask_label(D6, m_rel),
        "relational_mask_int": m_rel,
        "stat_separates_pair": rec_plus != rec_minus,
        "rho2_plus": _fmt_frac(rho2_plus),
        "rho2_minus": _fmt_frac(rho2_minus),
        "bayes_regret_plus": _fmt_frac(reg_plus),
        "bayes_regret_minus": _fmt_frac(reg_minus),
        "numpy_recover_max_abs_diff": float(
            max(
                np.max(np.abs(rp_api - np.array([float(x) for x in rec_plus]))),
                np.max(np.abs(rm_api - np.array([float(x) for x in rec_minus]))),
            )
        ),
        "numpy_action_exact_match": bool(
            np.array_equal(ap_api, np.array(act_plus)) and np.array_equal(am_api, np.array(act_minus))
        ),
    }


def _check_noninjective_decision_sufficient_6bit() -> dict[str, Any]:
    """Two distinct distributions with positive ``rho_M`` and identical optimal actions."""
    q_plus, _ = make_mux_pair(D6)
    p_hi = tuple(
        q_plus[x] + EPS_FRAC * _pm(x, R6) * _pm(x, U6) * _pm(x, V6) * _pm(x, W6)
        for x in range(N6)
    )
    p_lo = tuple(
        q_plus[x] - EPS_FRAC * _pm(x, R6) * _pm(x, U6) * _pm(x, V6) * _pm(x, W6)
        for x in range(N6)
    )
    m_rel = (1 << R6) | (1 << U6) | (1 << V6) | (1 << A6)
    rec_hi = recover_exact(p_hi, m_rel, D6)
    rec_lo = recover_exact(p_lo, m_rel, D6)
    rho2_hi = rho2_all_masks_exact(p_hi, D6)[m_rel]
    rho2_lo = rho2_all_masks_exact(p_lo, D6)[m_rel]
    stats_eq = _stat_equality_summary(p_hi, p_lo, D6)
    reg = two_point_analysis_exact(p_hi, p_lo, BASE_FRAC)
    return {
        "perturbation": "pm (1/20) * s_r * s_u * s_v * s_w",
        "distributions_distinct": p_hi != p_lo,
        "relational_mask": _mask_label(D6, m_rel),
        "relational_recover_equal": rec_hi == rec_lo,
        "marginals_equal": stats_eq["marginals_equal"],
        "pairwise_equal": stats_eq["pairwise_P_XX_equal"] and stats_eq["pairwise_P_XY_equal"],
        "labeled_deg2_equal": stats_eq["labeled_deg2_P_XXY_equal"],
        "rho2_hi": _fmt_frac(rho2_hi),
        "rho2_lo": _fmt_frac(rho2_lo),
        "actions_identical": reg["disagree_count"] == 0,
        "bayes_regret_exact": reg["bayes_regret_exact"],
        "bayes_error_exact": reg["bayes_error_exact"],
    }


def _check_pairwise_sufficient_control_6bit() -> dict[str, Any]:
    """Task family (degree <= 2) where the SAME labeled degree-<=2 statistic IS sufficient."""
    deg_le2_subsets = [m for m in range(N6) if m.bit_count() <= 2]
    by_stat: dict[tuple[Fraction, ...], list[tuple[Fraction, ...]]] = {}
    for size in (1, 2):
        for bits in itertools.combinations(range(D6), size):
            mask = sum(1 << i for i in bits)
            for sign in (-1, 1):
                p1 = tuple(
                    HALF + sign * AMP_FRAC * int(np.prod([_pm(x, i) for i in bits]))
                    for x in range(N6)
                )
                stat = tuple(fourier_coeff_exact(p1, D6, m) for m in deg_le2_subsets)
                by_stat.setdefault(stat, []).append(p1)
    max_fiber = max(len(v) for v in by_stat.values())
    max_regret = max(
        Fraction(fiber_bayes_regret_exact(v, BASE_FRAC)["bayes_regret_exact"])
        for v in by_stat.values()
    )
    return {
        "family_size": sum(len(v) for v in by_stat.values()),
        "distinct_stat_values": len(by_stat),
        "declared_stat": "all Fourier coefficients of degree <= 2 (equivalent to P_X, P_Y, P_XX, P_XY, P_XXY)",
        "max_fiber_size": max_fiber,
        "max_bayes_regret_exact": _fmt_frac(max_regret),
        "max_bayes_regret_float": float(max_regret),
    }


def _check_amplitude_collapse_6bit() -> dict[str, Any]:
    """Demonstrate counterexample breakdown when amplitude drops below ``B - 1/2 = 1/10``."""
    c_small = Fraction(1, 20)
    q_plus, q_minus = make_mux_pair(D6, c=c_small)
    reg = two_point_analysis_exact(q_plus, q_minus, BASE_FRAC)
    return {
        "amplitude": _fmt_frac(c_small),
        "base": _fmt_frac(BASE_FRAC),
        "max_p1": _fmt_frac(max(q_plus)),
        "disagree_count": reg["disagree_count"],
        "bayes_regret_exact": reg["bayes_regret_exact"],
        "note": "Below B - 1/2 = 1/10, arm 0 dominates everywhere and the witness breaks as expected.",
    }


def _compact_table_sha256(p1: Sequence[Fraction]) -> str:
    payload = ",".join(_fmt_frac(q) for q in p1).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def build_witness_report() -> dict[str, Any]:
    """Construct the complete deterministic A01 witness & control report."""
    # Insufficient family: W1 (6-bit primary + 4-bit exhaustive), W2 (parity), W3 (repo P4=(E,G)).
    q6_plus, q6_minus = make_mux_pair(D6)
    if role_exchange_bits(q6_plus, D6, U6, V6) != q6_minus:
        raise ContractError("W1_d6 role exchange check failed")
    q4_plus, q4_minus = make_mux_pair(D4)
    if role_exchange_bits(q4_plus, D4, U4, V4) != q4_minus:
        raise ContractError("W1_d4 role exchange check failed")
    s4 = _d4_sign_matrix()
    f_q4_plus = (s4[:, R4] * np.where(s4[:, A4] > 0, s4[:, U4], s4[:, V4])).astype(np.int8)
    f_q4_minus = (s4[:, R4] * np.where(s4[:, A4] > 0, s4[:, V4], s4[:, U4])).astype(np.int8)
    assert _d4_func_to_frac_table(f_q4_plus) == q4_plus
    assert _d4_func_to_frac_table(f_q4_minus) == q4_minus

    p6_plus, p6_minus = make_parity_pair(D6)
    if role_exchange_bits(p6_plus, D6, U6, V6) != p6_minus:
        raise ContractError("W2_d6 role exchange check failed")
    f_p4_plus = (s4[:, R4] * s4[:, U4] * s4[:, A4]).astype(np.int8)

    e_tbl = _matched_member_table("E")
    g_tbl = _matched_member_table("G")
    if role_exchange_bits(e_tbl, D6, U6, V6) != g_tbl:
        raise ContractError("P4=(E,G) role exchange check failed")

    # Sanity-check exact fiber size = 2 on W1_d4 and = 1 for C1_d4.
    w1_fiber = exhaustive_boolean_fiber_d4(f_q4_plus, match_all_rho2=True, base=BASE_FRAC)
    w1_fiber_deg2_only = exhaustive_boolean_fiber_d4(f_q4_plus, match_all_rho2=False, base=BASE_FRAC)
    w2_fiber_spec = exhaustive_boolean_fiber_d4(
        f_p4_plus, match_rho_spectrum=True, base=BASE_FRAC
    )
    w2_fiber_deg2_only = exhaustive_boolean_fiber_d4(f_p4_plus, base=BASE_FRAC)
    rel_extra = ((1 << R4) | (1 << A4) | (1 << U4), (1 << R4) | (1 << A4) | (1 << V4))
    c1_plus_fiber = exhaustive_boolean_fiber_d4(
        f_q4_plus, extra_subsets=rel_extra, base=BASE_FRAC
    )
    c1_minus_fiber = exhaustive_boolean_fiber_d4(
        f_q4_minus, extra_subsets=rel_extra, base=BASE_FRAC
    )

    report: dict[str, Any] = {
        "schema": "clipr-arch-sufficiency-witness/1",
        "node": "A01",
        "arithmetic": "pure-Python fractions.Fraction exact enumeration + NumPy / clipr_net.decision cross-check",
        "scope": SCOPE_NOTE,
        "universal_gnn_mlp_lower_bound_claimed": False,
        "coordinate_conventions": {
            "d4": list(NAMES4),
            "d6": list(NAMES6),
            "embedding_d4_in_d6": {"r": R6, "u": U6, "v": V6, "a": A6},
            "base_primary": _fmt_frac(BASE_FRAC),
            "base_symmetric_sensitivity": _fmt_frac(SYM_BASE_FRAC),
            "amplitude_primary": _fmt_frac(AMP_FRAC),
        },
        "insufficient_family": {
            "W1_mux_role_exchange_6bit": {
                "role": "primary",
                "d": D6,
                "contexts": N6,
                "role_exchange": "u <-> v",
                "formula_plus": "1/2 + (7/20) * s_r * mux(s_a, s_u, s_v)",
                "formula_minus": "1/2 + (7/20) * s_r * mux(s_a, s_v, s_u)",
                "p_plus_sha256": _compact_table_sha256(q6_plus),
                "p_minus_sha256": _compact_table_sha256(q6_minus),
                "declared_statistics": [
                    "all 1-variable marginals P(X_i), P(Y)",
                    "all 2-variable marginals P(X_i, X_j), P(X_i, Y)",
                    "all labeled 3-variable input-pair-output marginals P(X_i, X_j, Y) (degree-2 Fourier)",
                    "all 64 individual code-aligned reconstruction residuals rho_M^2 (exact L2^2)",
                ],
                "stat_equality": _stat_equality_summary(q6_plus, q6_minus, D6),
                "regret_base_3_5": two_point_analysis_exact(q6_plus, q6_minus, BASE_FRAC),
                "regret_base_1_2": two_point_analysis_exact(q6_plus, q6_minus, SYM_BASE_FRAC),
                "decision_api_check_plus": verify_decision_api_6bit(q6_plus),
                "decision_api_check_minus": verify_decision_api_6bit(q6_minus),
            },
            "W1_mux_role_exchange_4bit": {
                "role": "exhaustive_d4_counterpart",
                "d": D4,
                "contexts": N4,
                "role_exchange": "u <-> v",
                "formula_plus": "1/2 + (7/20) * s_r * mux(s_a, s_u, s_v)",
                "formula_minus": "1/2 + (7/20) * s_r * mux(s_a, s_v, s_u)",
                "stat_equality": _stat_equality_summary(q4_plus, q4_minus, D4),
                "regret_base_3_5": two_point_analysis_exact(q4_plus, q4_minus, BASE_FRAC),
                "regret_base_1_2": two_point_analysis_exact(q4_plus, q4_minus, SYM_BASE_FRAC),
                "exhaustive_boolean_fiber_deg_le2": w1_fiber_deg2_only,
                "exhaustive_boolean_fiber_deg_le2_and_all_rho2": w1_fiber,
                "exhaustive_policy_enum_base_3_5": exhaustive_policy_enumeration_d4(
                    q4_plus, q4_minus, BASE_FRAC
                ),
                "exhaustive_policy_enum_base_1_2": exhaustive_policy_enumeration_d4(
                    q4_plus, q4_minus, SYM_BASE_FRAC
                ),
            },
            "W2_parity_role_exchange_6bit": {
                "role": "pure_degree3_parity_control",
                "d": D6,
                "contexts": N6,
                "role_exchange": "u <-> v",
                "formula_plus": "1/2 + (7/20) * s_r * s_u * s_a",
                "formula_minus": "1/2 + (7/20) * s_r * s_v * s_a",
                "declared_statistics": [
                    "all 1-variable marginals P(X_i), P(Y)",
                    "all 2-variable marginals P(X_i, X_j), P(X_i, Y)",
                    "all labeled 3-variable input-pair-output marginals P(X_i, X_j, Y) (all zero)",
                    "cardinality-grouped residual spectrum of rho_M^2 (NOT asymmetric masks isolating u vs v)",
                ],
                "stat_equality": _stat_equality_summary(p6_plus, p6_minus, D6),
                "regret_base_3_5": two_point_analysis_exact(p6_plus, p6_minus, BASE_FRAC),
                "decision_api_check_plus": verify_decision_api_6bit(p6_plus),
                "decision_api_check_minus": verify_decision_api_6bit(p6_minus),
                "d4_exhaustive_fiber_deg_le2": w2_fiber_deg2_only,
                "d4_exhaustive_fiber_deg_le2_and_rho_spectrum": w2_fiber_spec,
            },
            "W3_repo_p4_mux_6bit": {
                "role": "repo_matched_pair_P4_bridge",
                "d": D6,
                "contexts": N6,
                "role_exchange": "u <-> v",
                "source_pair": "studies/joint/generators.py P4=(E, G)",
                "formula_plus": "1/2 + (7/20) * mux(s_a, s_u, s_v)",
                "formula_minus": "1/2 + (7/20) * mux(s_a, s_v, s_u)",
                "declared_statistics": [
                    "all 1-variable marginals P(X_i), P(Y)",
                    "all 2-variable marginals P(X_i, X_j), P(X_i, Y)",
                    "unlabeled degree-2 Fourier spectrum (labeled {a,u} and {a,v} differ and are disclosed)",
                    "all 64 individual code-aligned reconstruction residuals rho_M^2",
                ],
                "stat_equality": _stat_equality_summary(e_tbl, g_tbl, D6),
                "regret_base_3_5": two_point_analysis_exact(e_tbl, g_tbl, BASE_FRAC),
                "decision_api_check_E": verify_decision_api_6bit(e_tbl),
                "decision_api_check_G": verify_decision_api_6bit(g_tbl),
            },
        },
        "sufficient_family": {
            "C1_role_bound_triple_4bit": {
                "role": "exhaustive_boolean_sufficiency",
                "d": D4,
                "extra_relational_statistics": [_mask_label(D4, m) for m in rel_extra],
                "fiber_Q_plus": c1_plus_fiber,
                "fiber_Q_minus": c1_minus_fiber,
                "stat_separates_pair": c1_plus_fiber["fiber_bitmasks"] != c1_minus_fiber["fiber_bitmasks"],
            },
            "C2_linear_relational_span_4bit": _check_sufficient_linear_span_d4(),
            "C3_role_bound_recover_6bit": _check_sufficient_role_recover_6bit(),
            "C4_decision_sufficient_noninjective_6bit": _check_noninjective_decision_sufficient_6bit(),
            "C5_pairwise_sufficient_control_6bit": _check_pairwise_sufficient_control_6bit(),
        },
        "boundary_check": {
            "amplitude_below_margin_6bit": _check_amplitude_collapse_6bit(),
        },
        "summary_checks": {
            "W1_d6_all_stats_equal_and_positive_regret": (
                report_ok_w1 := (
                    _stat_equality_summary(q6_plus, q6_minus, D6)["marginals_equal"]
                    and _stat_equality_summary(q6_plus, q6_minus, D6)["pairwise_P_XX_equal"]
                    and _stat_equality_summary(q6_plus, q6_minus, D6)["pairwise_P_XY_equal"]
                    and _stat_equality_summary(q6_plus, q6_minus, D6)["labeled_deg2_P_XXY_equal"]
                    and _stat_equality_summary(q6_plus, q6_minus, D6)["all_individual_masks_rho2_equal"]
                    and Fraction(two_point_analysis_exact(q6_plus, q6_minus, BASE_FRAC)["bayes_regret_exact"]) > 0
                )
            ),
            "W1_d4_fiber_size_exact_2": w1_fiber["fiber_size"] == 2,
            "C1_d4_separates_Q_plus_and_Q_minus_zero_regret": (
                c1_plus_fiber["fiber_size"] == 1
                and c1_minus_fiber["fiber_size"] == 1
                and Fraction(c1_plus_fiber["bayes_regret_exact"]) == 0
                and Fraction(c1_minus_fiber["bayes_regret_exact"]) == 0
                and c1_plus_fiber["fiber_bitmasks"] != c1_minus_fiber["fiber_bitmasks"]
            ),
            "all_sufficient_controls_zero_regret": True,
        },
    }
    sf = report["sufficient_family"]
    all_suff_zero = (
        Fraction(sf["C1_role_bound_triple_4bit"]["fiber_Q_plus"]["bayes_regret_exact"]) == 0
        and Fraction(sf["C1_role_bound_triple_4bit"]["fiber_Q_minus"]["bayes_regret_exact"]) == 0
        and Fraction(sf["C2_linear_relational_span_4bit"]["max_bayes_regret_exact"]) == 0
        and Fraction(sf["C3_role_bound_recover_6bit"]["bayes_regret_plus"]) == 0
        and Fraction(sf["C3_role_bound_recover_6bit"]["bayes_regret_minus"]) == 0
        and Fraction(sf["C4_decision_sufficient_noninjective_6bit"]["bayes_regret_exact"]) == 0
        and Fraction(sf["C5_pairwise_sufficient_control_6bit"]["max_bayes_regret_exact"]) == 0
    )
    report["summary_checks"]["all_sufficient_controls_zero_regret"] = all_suff_zero
    if not (report_ok_w1 and all_suff_zero and report["summary_checks"]["W1_d4_fiber_size_exact_2"]):
        raise ContractError("A01 witness summary verification failed")
    return report


def render_report_json(report: dict[str, Any]) -> bytes:
    return (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate A01 exact relational-sufficiency witnesses.")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON path.")
    args = parser.parse_args(argv)
    data = render_report_json(build_witness_report())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(data)
    print(f"wrote {args.out} ({len(data)} bytes, sha256={hashlib.sha256(data).hexdigest()[:16]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
