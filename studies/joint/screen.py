"""Exploratory one-arm relation screen for independent, already released probes.

No gates in the installed package use this module. Inputs are packed context
indices and the observed bit of the single arm probed at each of those ticks.
"""
from dataclasses import dataclass
import json
from math import exp, log, sqrt

import numpy as np


def chars(x, masks):
    """Walsh characters in a bounded dictionary, without building a cube table."""
    q = np.bitwise_and(np.asarray(x)[:, None], np.asarray(masks, dtype=np.int64))
    for shift in (32, 16, 8, 4, 2, 1):
        q ^= q >> shift
    return 1.0 - 2.0 * (q & 1)


@dataclass(frozen=True)
class Proposal:
    masks: tuple
    coefficients: tuple
    intercept: float
    base: float

    def ask(self, x, single=False):
        k = 1 if single else len(self.masks)
        delta = chars(x, self.masks[:k]) @ np.asarray(self.coefficients[:k])
        return self.intercept + delta > self.base


def _positive_int(k):
    return isinstance(k, (int, np.integer)) and not isinstance(k, (bool, np.bool_)) and k > 0


def _data(context, bit, width):
    if not _positive_int(width) or width > 62:
        raise ValueError("need 1 to 62 context bits")
    x, y = np.asarray(context), np.asarray(bit)
    if (x.ndim != 1 or not x.size or x.dtype.kind not in "iu" or
            (x < 0).any() or (x >= 1 << int(width)).any()):
        raise ValueError("invalid context indices")
    if y.shape != x.shape or y.dtype.kind not in "biuf" or not np.isin(y, (0, 1)).all():
        raise ValueError("one released correctness bit per probe required")
    return x.astype(np.int64), y.astype(float)


def _discover(x, y, width, budget, terms, base, seed):
    n_masks = (1 << int(width)) - 1
    count = min(budget, n_masks)
    if count == n_masks:
        masks = np.arange(1, count + 1, dtype=np.int64)
    else:
        # Exogenous dictionary. It can miss the entire support on a large cube.
        masks = np.sort(np.random.default_rng(seed).choice(n_masks, count, replace=False) + 1)
    phi = chars(x, masks)
    beta = (y - 0.5) @ phi / len(y)
    rank = np.argsort(-np.abs(beta), kind="stable")[:terms]
    # No term has to clear a usefulness threshold before summation.
    scores = y.mean() + np.cumsum(phi[:, rank] * beta[rank], axis=1)
    gains = ((scores > base) * (y - base)[:, None]).sum(axis=0)
    kept = rank[:int(np.argmax(gains)) + 1]
    return Proposal(tuple(map(int, masks[kept])), tuple(map(float, beta[kept])),
                    float(y.mean()), base)


def _test(g, h, y, base, span):
    diff = g.astype(float) - h.astype(float)
    n = int(np.count_nonzero(diff))
    total = float((y - base) @ diff)
    # For a frozen pair, conditional on the number of disagreements, their
    # observed contrasts are iid from the disagreement population.
    upper_p = exp(-2 * max(0.0, total) ** 2 / (n * span ** 2)) if n else 1.0
    return dict(disagreements=n, advantage=total / len(y), p_bound=upper_p)


def screen(context, bit, *, width=6, budget=63, terms=8, base=0.60, alpha=0.05, seed=0):
    """One fixed-look test. Freeze the proposal before evaluating the suffix.

    Require iid probes and a known constant default mean. Do not rescreen at
    this alpha after inspecting any suffix or choosing a preferred seed.
    """
    x, y = _data(context, bit, width)
    if not _positive_int(budget) or not _positive_int(terms) or len(y) < 2:
        raise ValueError("need a positive budget, term cap and two or more probes")
    if not (0 < base < 1 and 0 < alpha < 1):
        raise ValueError("base and alpha must lie in (0, 1)")
    split = len(y) // 2
    frozen = _discover(x[:split], y[:split], width, budget, terms, base, seed)
    x, y = x[split:], y[split:]
    g = frozen.ask(x)
    tests = {
        "default": _test(g, np.zeros_like(g), y, base, 1.0),
        "always": _test(g, np.ones_like(g), y, base, 1.0),
        "single": _test(g, frozen.ask(x, single=True), y, base, 2 * max(base, 1 - base)),
    }
    return frozen, tests, all(t["p_bound"] <= alpha for t in tests.values())


def demo(repetitions=64):
    """Toy diagnostic. Ground truth is confined to the simulator and audit."""
    report = {"runs_per_cell": repetitions,
              "legacy_cutoff_128": 0.1 + sqrt(log(126) / 256)}
    for n in (128, 512):
        for kind in ("fair", "constant_high", "single", "mux"):
            accepted = 0
            sizes = []
            for seed in range(repetitions):
                rng = np.random.default_rng([15100, n, seed])
                x = rng.integers(64, size=n)
                indices = rng.choice(6, 3, replace=False)
                signs = rng.choice([-1, 1], 3)
                a, b, c = (chars(x, 1 << indices) * signs).T
                f = {"fair": 0, "constant_high": 1, "single": a, "mux": np.where(a > 0, b, c)}[kind]
                y = rng.random(n) < 0.5 + 0.35 * f
                proposal, _, accept = screen(x, y)
                accepted += int(accept)
                sizes.append(len(proposal.masks))
            report[f"{kind}_{n}"] = dict(accepted=accepted, mean_terms=float(np.mean(sizes)))
    return report


# ---------------------------------------------------------------------------
# J02 research-only v2 extensions (two-arm D3, streaming histograms,
# I1/I2 stratification, random bundles, signed sketch/count-sketch, G20).
# Nothing above this line is altered; existing tests/test_joint_screen.py
# behavior remains unchanged.
# ---------------------------------------------------------------------------

import argparse
import csv
import hashlib
import math
from pathlib import Path
import time
import tracemalloc

from clipr_net import joint as _joint
from clipr_net.contract import ContractError
from studies.joint import generators as _gen

J02_SEED_ROOTS = {
    "dev": 117430307,
    "confirm": 117430319,
    "theory": 117430331,
}
_J02_SCOPE_TAG = 1102
_SPLIT_CODES = {"dev": 1, "confirm": 2, "theory": 3}


def _fwht_bits_to_signs(table):
    """Exact integer Walsh-Hadamard transform with bit 0 -> -1, bit 1 -> +1."""
    arr = np.asarray(table, dtype=np.int64).copy()
    length = arr.shape[-1]
    if length < 1 or (length & (length - 1)) != 0:
        raise ContractError(f"FWHT length must be a power of 2, got {length}")
    k = length.bit_length() - 1
    for b in range(k):
        step = 1 << b
        view = arr.reshape(*arr.shape[:-1], length // (2 * step), 2, step)
        u = view[..., 0, :].copy()
        v = view[..., 1, :].copy()
        view[..., 0, :] = u + v
        view[..., 1, :] = v - u
    return arr


def _validate_bit_matrix(context_bits, *, max_d=128):
    arr = np.asarray(context_bits)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ContractError("context_bits must be a nonempty 2-D (n, d) bit array")
    if arr.dtype.kind not in "biu":
        raise ContractError("context_bits must have integer/bool dtype")
    if arr.dtype.kind == "i" and ((arr < 0).any() or (arr > 1).any()):
        raise ContractError("context_bits entries must be strictly 0 or 1")
    if arr.dtype.kind == "u" and (arr > 1).any():
        raise ContractError("context_bits entries must be strictly 0 or 1")
    if arr.shape[1] > max_d:
        raise ContractError(f"context dimension d={arr.shape[1]} exceeds limit {max_d}")
    return arr.astype(np.uint8, copy=False)


def _validate_int_weights(weights, n):
    arr = np.asarray(weights)
    if arr.ndim != 1 or arr.shape[0] != n or arr.dtype.kind not in "iu":
        raise ContractError("weights must be a 1-D integer array matching context rows")
    if not np.isin(arr, (-1, 1)).all():
        raise ContractError("D3 integer weights must lie strictly in {-1, +1}")
    return arr.astype(np.int8, copy=False)


def _validate_dtos_to_arrays(probes, releases, *, require_fixed_pi=True):
    checked_p, checked_r = _joint.validate_release_sequence(
        probes, releases, require_fixed_pi=require_fixed_pi
    )
    if len(checked_r) != len(checked_p):
        raise ContractError("all issued probes must be released before batch screening")
    x = np.asarray([p.context_bits for p in checked_p], dtype=np.uint8)
    arms = np.asarray([p.chosen_arm for p in checked_p], dtype=np.int8)
    rewards = np.asarray([r.reward_bit for r in checked_r], dtype=np.int8)
    props = np.asarray([p.propensity for p in checked_p], dtype=np.float64)
    return x, arms, rewards, props


def _mask_bits_to_int(bits):
    out = 0
    for b in bits:
        out |= 1 << int(b)
    return out


def _build_order2_masks(d):
    masks = [(i,) for i in range(d)]
    for i in range(d):
        for j in range(i + 1, d):
            masks.append((i, j))
    return masks


def _estimate_order2_hist_bytes(d, h, blocks, *, with_counts=False):
    lay = _joint.padded_group_layout(d, h)
    g_cnt = lay["n_groups"]
    n_gp = g_cnt * (g_cnt - 1) // 2
    m_total = d + d * (d - 1) // 2
    table_bytes = 4 * (n_gp * (1 << (2 * h)) + g_cnt * (1 << h))
    if with_counts:
        table_bytes *= 2
    block_bytes = 4 * blocks * m_total
    return table_bytes + block_bytes


def _estimate_order3_hist_bytes(d, h):
    lay = _joint.padded_group_layout(d, h)
    g_cnt = lay["n_groups"]
    n_gp = g_cnt * (g_cnt - 1) // 2
    n_gt = g_cnt * (g_cnt - 1) * (g_cnt - 2) // 6
    return 4 * (n_gt * (1 << (3 * h)) + n_gp * (1 << (2 * h)) + g_cnt * (1 << h))


def _block_bounds(n, blocks):
    if not _positive_int(blocks) or blocks > n:
        raise ContractError(f"blocks must be an integer in [1, {n}], got {blocks!r}")
    base, rem = divmod(n, blocks)
    bounds = []
    start = 0
    for b in range(blocks):
        end = start + base + (1 if b < rem else 0)
        bounds.append((start, end))
        start = end
    return bounds


def _group_codes(x_chunk, n_groups, h, d_padded):
    m = x_chunk.shape[0]
    d = x_chunk.shape[1]
    if d_padded > d:
        padded = np.zeros((m, d_padded), dtype=np.uint8)
        padded[:, :d] = x_chunk
    else:
        padded = x_chunk
    shifts = (1 << np.arange(h, dtype=np.int32))
    return (padded.reshape(m, n_groups, h) @ shifts).astype(np.int32, copy=False)


def group_pair_histogram(
    context_bits,
    weights,
    *,
    h=4,
    blocks=1,
    chunk_size=1024,
    return_counts=False,
    max_ram_bytes=None,
    max_wall_seconds=None,
):
    """Exact streaming order-2 group-pair histogram with ``h | d`` dummy-zero padding.

    Uses ``clipr_net.joint.bits_to_signs`` convention (bit 0 -> -1, bit 1 -> +1).
    Integer sums ``T_b(S)`` equal direct summation bit-for-bit.
    """
    t0 = time.monotonic()
    x = _validate_bit_matrix(context_bits, max_d=int(_joint.RESOURCE_LIMITS["max_d_order2"]))
    n, d = x.shape
    w = _validate_int_weights(weights, n)
    if not _positive_int(chunk_size):
        raise ContractError("chunk_size must be a positive integer")
    if not _positive_int(h) or h > 8:
        raise ContractError("group width h must be an integer in [1, 8]")
    bounds = _block_bounds(n, blocks)
    est_bytes = _estimate_order2_hist_bytes(d, h, blocks, with_counts=return_counts)
    _joint.enforce_streaming_caps(
        d,
        2,
        estimated_bytes=est_bytes,
        elapsed_seconds=time.monotonic() - t0,
        max_ram_bytes=max_ram_bytes,
        max_wall_seconds=max_wall_seconds,
    )
    lay = _joint.padded_group_layout(d, h)
    g_cnt = lay["n_groups"]
    d_pad = lay["d_padded"]
    size_g = 1 << h
    size_gp = 1 << (2 * h)
    n_gp = g_cnt * (g_cnt - 1) // 2
    masks = _build_order2_masks(d)
    m_total = len(masks)
    pair_offset = {}
    cursor = d
    for i in range(d):
        for j in range(i + 1, d):
            pair_offset[(i, j)] = cursor
            cursor += 1

    block_stats = np.zeros((blocks, m_total), dtype=np.int32)
    grp_counts_total = np.zeros((g_cnt, size_g), dtype=np.int32) if return_counts else None
    pair_counts_total = np.zeros((n_gp, size_gp), dtype=np.int32) if return_counts else None
    # Build group-pair index map once.
    gp_pairs = [(a, b) for a in range(g_cnt) for b in range(a + 1, g_cnt)]

    for b_idx, (start, end) in enumerate(bounds):
        grp_sum = np.zeros((g_cnt, size_g), dtype=np.int32)
        pair_sum = np.zeros((n_gp, size_gp), dtype=np.int32)
        for cs in range(start, end, chunk_size):
            ce = min(cs + chunk_size, end)
            _joint.enforce_streaming_caps(
                d,
                2,
                estimated_bytes=est_bytes,
                elapsed_seconds=time.monotonic() - t0,
                max_ram_bytes=max_ram_bytes,
                max_wall_seconds=max_wall_seconds,
            )
            codes = _group_codes(x[cs:ce], g_cnt, h, d_pad)
            wc = w[cs:ce].astype(np.float64)
            for a in range(g_cnt):
                ca = codes[:, a]
                grp_sum[a] += np.bincount(ca, weights=wc, minlength=size_g).astype(np.int32)
                if return_counts:
                    grp_counts_total[a] += np.bincount(ca, minlength=size_g).astype(np.int32)
            for gp_i, (a, b) in enumerate(gp_pairs):
                idx = (codes[:, a] << h) | codes[:, b]
                pair_sum[gp_i] += np.bincount(idx, weights=wc, minlength=size_gp).astype(np.int32)
                if return_counts:
                    pair_counts_total[gp_i] += np.bincount(idx, minlength=size_gp).astype(np.int32)

        # Marginalize groups (unaries + within-group pairs).
        grp_w = _fwht_bits_to_signs(grp_sum)
        for a in range(g_cnt):
            base_bit = a * h
            for la in range(h):
                bit_i = base_bit + la
                if bit_i >= d:
                    continue
                block_stats[b_idx, bit_i] = int(grp_w[a, 1 << la])
                for lb in range(la + 1, h):
                    bit_j = base_bit + lb
                    if bit_j >= d:
                        continue
                    block_stats[b_idx, pair_offset[(bit_i, bit_j)]] = int(
                        grp_w[a, (1 << la) | (1 << lb)]
                    )
        # Marginalize group pairs (cross-group pairs).
        pair_w = _fwht_bits_to_signs(pair_sum)
        for gp_i, (a, b) in enumerate(gp_pairs):
            ba = a * h
            bb = b * h
            for la in range(h):
                bit_i = ba + la
                if bit_i >= d:
                    continue
                hi_bit = 1 << (la + h)
                for lb in range(h):
                    bit_j = bb + lb
                    if bit_j >= d:
                        continue
                    block_stats[b_idx, pair_offset[(bit_i, bit_j)]] = int(
                        pair_w[gp_i, hi_bit | (1 << lb)]
                    )

    arith_hist = n * (d + n_gp + g_cnt) + n_gp * (h * size_gp + h * h * size_g) + g_cnt * h * h * size_g
    out = {
        "masks": masks,
        "block_stats": block_stats,
        "totals": block_stats.sum(axis=0, dtype=np.int64),
        "layout": lay,
        "estimated_bytes": est_bytes,
        "arithmetic_hist": int(arith_hist),
        "arithmetic_direct": int(n * m_total),
        "elapsed_seconds": time.monotonic() - t0,
    }
    if return_counts:
        out["group_counts"] = grp_counts_total
        out["pair_counts"] = pair_counts_total
    return out


def group_triple_histogram(
    context_bits,
    weights,
    *,
    h=2,
    chunk_size=1024,
    max_ram_bytes=None,
    max_wall_seconds=None,
):
    """Exact streaming order-3 group-triple histogram (enforces ``d <= 64`` cap)."""
    t0 = time.monotonic()
    arr = np.asarray(context_bits)
    if arr.ndim != 2 or arr.shape[1] == 0 or arr.shape[0] == 0:
        raise ContractError("context_bits must be a nonempty 2-D (n, d) bit array")
    n, d = arr.shape
    if not _positive_int(h) or h > 4:
        raise ContractError("order-3 group width h must be an integer in [1, 4]")
    if not _positive_int(chunk_size):
        raise ContractError("chunk_size must be a positive integer")
    est_bytes = _estimate_order3_hist_bytes(d, h)
    _joint.enforce_streaming_caps(
        d,
        3,
        estimated_bytes=est_bytes,
        elapsed_seconds=time.monotonic() - t0,
        max_ram_bytes=max_ram_bytes,
        max_wall_seconds=max_wall_seconds,
    )
    x = _validate_bit_matrix(arr, max_d=int(_joint.RESOURCE_LIMITS["max_d_order3"]))
    w = _validate_int_weights(weights, n)
    lay = _joint.padded_group_layout(d, h)
    g_cnt = lay["n_groups"]
    d_pad = lay["d_padded"]
    size_g = 1 << h
    size_gp = 1 << (2 * h)
    size_gt = 1 << (3 * h)
    n_gp = g_cnt * (g_cnt - 1) // 2
    n_gt = g_cnt * (g_cnt - 1) * (g_cnt - 2) // 6

    grp_sum = np.zeros((g_cnt, size_g), dtype=np.int32)
    pair_sum = np.zeros((n_gp, size_gp), dtype=np.int32)
    triple_sum = np.zeros((n_gt, size_gt), dtype=np.int32)
    gp_pairs = [(a, b) for a in range(g_cnt) for b in range(a + 1, g_cnt)]
    gt_triples = [
        (a, b, c)
        for a in range(g_cnt)
        for b in range(a + 1, g_cnt)
        for c in range(b + 1, g_cnt)
    ]

    for cs in range(0, n, chunk_size):
        ce = min(cs + chunk_size, n)
        _joint.enforce_streaming_caps(
            d,
            3,
            estimated_bytes=est_bytes,
            elapsed_seconds=time.monotonic() - t0,
            max_ram_bytes=max_ram_bytes,
            max_wall_seconds=max_wall_seconds,
        )
        codes = _group_codes(x[cs:ce], g_cnt, h, d_pad)
        wc = w[cs:ce].astype(np.float64)
        for a in range(g_cnt):
            grp_sum[a] += np.bincount(codes[:, a], weights=wc, minlength=size_g).astype(np.int32)
        for gp_i, (a, b) in enumerate(gp_pairs):
            idx2 = (codes[:, a] << h) | codes[:, b]
            pair_sum[gp_i] += np.bincount(idx2, weights=wc, minlength=size_gp).astype(np.int32)
        for gt_i, (a, b, c) in enumerate(gt_triples):
            idx3 = (codes[:, a] << (2 * h)) | (codes[:, b] << h) | codes[:, c]
            triple_sum[gt_i] += np.bincount(idx3, weights=wc, minlength=size_gt).astype(np.int32)

    triple_stats = {}
    if h >= 3:
        grp_w = _fwht_bits_to_signs(grp_sum)
        for a in range(g_cnt):
            ba = a * h
            for i in range(h):
                if ba + i >= d:
                    continue
                for j in range(i + 1, h):
                    if ba + j >= d:
                        continue
                    for k in range(j + 1, h):
                        if ba + k >= d:
                            continue
                        m = (1 << i) | (1 << j) | (1 << k)
                        triple_stats[(ba + i, ba + j, ba + k)] = int(grp_w[a, m])

    pair_w = _fwht_bits_to_signs(pair_sum)
    for gp_i, (a, b) in enumerate(gp_pairs):
        ba, bb = a * h, b * h
        # 2 bits in group a, 1 bit in group b
        if h >= 2:
            for i in range(h):
                if ba + i >= d:
                    continue
                for j in range(i + 1, h):
                    if ba + j >= d:
                        continue
                    hi = (1 << (i + h)) | (1 << (j + h))
                    for k in range(h):
                        if bb + k >= d:
                            continue
                        triple_stats[(ba + i, ba + j, bb + k)] = int(pair_w[gp_i, hi | (1 << k)])
            # 1 bit in group a, 2 bits in group b
            for i in range(h):
                if ba + i >= d:
                    continue
                hi = 1 << (i + h)
                for j in range(h):
                    if bb + j >= d:
                        continue
                    for k in range(j + 1, h):
                        if bb + k >= d:
                            continue
                        triple_stats[(ba + i, bb + j, bb + k)] = int(
                            pair_w[gp_i, hi | (1 << j) | (1 << k)]
                        )

    triple_w = _fwht_bits_to_signs(triple_sum)
    for gt_i, (a, b, c) in enumerate(gt_triples):
        ba, bb, bc = a * h, b * h, c * h
        for i in range(h):
            if ba + i >= d:
                continue
            hi = 1 << (i + 2 * h)
            for j in range(h):
                if bb + j >= d:
                    continue
                mid = 1 << (j + h)
                for k in range(h):
                    if bc + k >= d:
                        continue
                    triple_stats[(ba + i, bb + j, bc + k)] = int(
                        triple_w[gt_i, hi | mid | (1 << k)]
                    )

    m_triples = d * (d - 1) * (d - 2) // 6
    return {
        "triple_stats": triple_stats,
        "count_triples": len(triple_stats),
        "expected_triples": m_triples,
        "layout": lay,
        "estimated_bytes": est_bytes,
        "arithmetic_hist_approx": int(n * (d + n_gt + n_gp + g_cnt) + n_gt * size_gt * 3 * h),
        "arithmetic_direct_triples": int(n * m_triples),
        "elapsed_seconds": time.monotonic() - t0,
    }


def _block_aggregate_scores(block_stats, rng):
    """Compute sum_abs, energy, and Borda rank_sum with learner-seeded random ties."""
    bs = np.asarray(block_stats, dtype=np.int64)
    n_blocks, m = bs.shape
    sum_abs = np.abs(bs.sum(axis=0))
    energy = (bs * bs).sum(axis=0)
    rank_sum = np.zeros(m, dtype=np.int64)
    for b in range(n_blocks):
        ab = np.abs(bs[b])
        tie = rng.random(m)
        order = np.lexsort((tie, ab))
        ranks = np.empty(m, dtype=np.int64)
        ranks[order] = np.arange(1, m + 1, dtype=np.int64)
        rank_sum += ranks
    return {"sum_abs": sum_abs, "energy": energy, "rank_sum": rank_sum}


def _topk_random_tie(scores, k, rng):
    sc = np.asarray(scores, dtype=np.float64)
    k_use = min(int(k), sc.size)
    if k_use <= 0:
        return []
    tie = rng.random(sc.size)
    order = np.lexsort((tie, -sc))
    return [int(idx) for idx in order[:k_use]]


def _exact_mask_sums(context_bits, weights, masks):
    x = _validate_bit_matrix(context_bits, max_d=128)
    n, _ = x.shape
    w = _validate_int_weights(weights, n).astype(np.int64)
    out = {}
    for mask in masks:
        chi = np.ones(n, dtype=np.int64)
        for bit in mask:
            chi *= 2 * x[:, bit].astype(np.int64) - 1
        out[tuple(mask)] = int(np.dot(w, chi))
    return out


def random_bundle_propose(
    context_bits,
    weights,
    *,
    g=8,
    m=4,
    order=2,
    alpha=0.05,
    delta_c=0.025,
    delta_miss=0.05,
    c_effect=0.2442,
    model="A",
    seed=0,
    max_ram_bytes=None,
):
    """Propose order-``k`` masks via ``m`` uniform random ``g``-bundles (no unary filter).

    Supports Model A (shared reads across bundles) and Model B (fresh disjoint
    read slice per bundle). Exact ``2^g`` table + FWHT extracts zero-marginal
    XOR pairs directly without thresholding unaries.
    """
    x = _validate_bit_matrix(context_bits, max_d=128)
    n, d = x.shape
    w = _validate_int_weights(weights, n)
    if not _positive_int(g) or g < order or g > d:
        raise ContractError(f"bundle width g must lie in [{order}, {d}], got {g!r}")
    if not _positive_int(m) or order not in (2, 3):
        raise ContractError("require m >= 1 and order in (2, 3)")
    if model not in ("A", "B"):
        raise ContractError("model must be 'A' or 'B'")
    table_bytes = 4 * (1 << g)
    ram_cap = int(_joint.RESOURCE_LIMITS["max_ram_bytes"] if max_ram_bytes is None else max_ram_bytes)
    if table_bytes > ram_cap:
        raise MemoryError(f"bundle table {table_bytes} bytes exceeds RAM cap {ram_cap} bytes")
    if model == "B" and n < m:
        raise ContractError(f"Model B needs n >= m reads, got n={n}, m={m}")

    rng = np.random.default_rng(seed)
    bundles = [tuple(sorted(int(v) for v in rng.choice(d, size=g, replace=False))) for _ in range(m)]
    size_tab = 1 << g
    shifts = 1 << np.arange(g, dtype=np.int32)
    mask_stats = {}
    per_bundle = []
    if model == "A":
        slices = [(0, n)] * m
    else:
        slices = _block_bounds(n, m)

    # Precompute all order-k local bit subsets inside a g-bundle.
    if order == 2:
        local_subsets = [(i, j) for i in range(g) for j in range(i + 1, g)]
    else:
        local_subsets = [
            (i, j, k) for i in range(g) for j in range(i + 1, g) for k in range(j + 1, g)
        ]

    for b_idx, (grp, (s0, s1)) in enumerate(zip(bundles, slices)):
        xb = x[s0:s1, list(grp)]
        codes = (xb @ shifts).astype(np.int32)
        tab = np.bincount(codes, weights=w[s0:s1].astype(np.float64), minlength=size_tab).astype(
            np.int64
        )
        walsh = _fwht_bits_to_signs(tab)
        b_dict = {}
        for loc in local_subsets:
            gm = tuple(grp[idx] for idx in loc)
            val = int(walsh[_mask_bits_to_int(loc)])
            b_dict[gm] = val
            if gm not in mask_stats or abs(val) > abs(mask_stats[gm]):
                mask_stats[gm] = val
        per_bundle.append(b_dict)

    p_gk = math.comb(d - order, g - order) / math.comb(d, g)
    m_full = math.comb(d, order)
    if model == "A":
        t_eff = min(m_full, m * math.comb(g, order))
        u_cut = _joint.exact_binomial_two_sided_threshold(n, t_eff, alpha)
        k_up = (n + u_cut + 1) // 2
        p_miss_test = _joint._binom_cdf(k_up - 1, n, 0.5 * (1.0 + c_effect))
        cover_prob = 1.0 - (1.0 - p_gk) ** m
        miss_bound = 1.0 - cover_prob * (1.0 - p_miss_test)
        fwer_bound = min(1.0, t_eff * _joint.exact_binomial_two_sided_p(u_cut, n))
        arith = m * (n * (g + 1) + g * size_tab)
        total_reads = n
    else:
        n_b = n // m
        t_eff = m * math.comb(g, order)
        u_cut = _joint.exact_binomial_two_sided_threshold(n_b, t_eff, alpha)
        k_up = (n_b + u_cut + 1) // 2
        pi_b = 1.0 - _joint._binom_cdf(k_up - 1, n_b, 0.5 * (1.0 + c_effect))
        cover_prob = 1.0 - (1.0 - p_gk) ** m
        miss_bound = (1.0 - p_gk * pi_b) ** m
        fwer_bound = min(1.0, t_eff * _joint.exact_binomial_two_sided_p(u_cut, n_b))
        arith = m * (n_b * (g + 1) + g * size_tab)
        total_reads = sum(s1 - s0 for s0, s1 in slices)

    return {
        "model": model,
        "bundles": bundles,
        "proposed_masks": sorted(mask_stats.keys()),
        "mask_stats": mask_stats,
        "per_bundle_stats": per_bundle,
        "p_gk": p_gk,
        "coverage_prob": cover_prob,
        "table_bytes": table_bytes,
        "threshold_u": u_cut,
        "t_eff": t_eff,
        "miss_bound": miss_bound,
        "fwer_bound": fwer_bound,
        "arithmetic_ops": int(arith),
        "total_reads": int(total_reads),
    }


def post_stratify_estimate(
    context_bits,
    weights,
    mask_bits,
    strata_bits=None,
    *,
    alpha=0.05,
    m_tests=1,
    chosen_arm=None,
    reward_bit=None,
):
    """I2 post-stratification estimator with mandatory ``all N_h >= 1`` guard."""
    x = _validate_bit_matrix(context_bits, max_d=128)
    n, d = x.shape
    w = _validate_int_weights(weights, n).astype(np.float64)
    target = tuple(sorted(set(int(b) for b in mask_bits)))
    if not target or any(b < 0 or b >= d for b in target):
        raise ContractError(f"invalid mask_bits {mask_bits!r} for d={d}")
    strata = target if strata_bits is None else tuple(sorted(set(int(b) for b in strata_bits)))
    if not strata or any(b < 0 or b >= d for b in strata):
        raise ContractError(f"invalid strata_bits {strata_bits!r} for d={d}")
    if len(strata) > 12:
        raise ContractError("strata width exceeds 12 bits (4096 cells)")
    if not set(target).issubset(strata):
        raise ContractError("strata_bits must contain mask_bits for exact I2 post-stratification")

    k_cells = 1 << len(strata)
    shifts = 1 << np.arange(len(strata), dtype=np.int32)
    codes = (x[:, list(strata)] @ shifts).astype(np.int32)
    counts = np.bincount(codes, minlength=k_cells)
    empty_count = int(np.count_nonzero(counts == 0))

    # Plain Walsh coefficient for comparison.
    chi_all = np.ones(n, dtype=np.float64)
    for b in target:
        chi_all *= 2.0 * x[:, b] - 1.0
    plain = float(np.mean(w * chi_all))

    if empty_count > 0:
        return {
            "defined": False,
            "reason": "empty_stratum",
            "n": n,
            "k_cells": k_cells,
            "empty_strata_count": empty_count,
            "plain": plain,
            "post_stratified": None,
            "difference": None,
            "conditional_hoeffding_radius": None,
            "exact_binomial_valid_for_ps": False,
        }

    sums = np.bincount(codes, weights=w, minlength=k_cells)
    means = sums / counts
    # Evaluate character chi_target(h) on cell indices h in 0..k_cells-1.
    chi_cell = np.ones(k_cells, dtype=np.float64)
    pos_map = {b: idx for idx, b in enumerate(strata)}
    h_idx = np.arange(k_cells, dtype=np.int32)
    for b in target:
        bit_val = (h_idx >> pos_map[b]) & 1
        chi_cell *= 2.0 * bit_val - 1.0
    ps_est = float(np.sum(chi_cell * means) / k_cells)
    # Range R=2 for D3 weights in {-1, +1}; sum_h (R / (k * N_h))^2 * N_h = R^2 / k^2 * sum(1/N_h).
    inv_sum = float(np.sum(1.0 / counts))
    radius = math.sqrt(2.0 * math.log(2.0 * m_tests / alpha) * inv_sum) / k_cells
    out = {
        "defined": True,
        "reason": None,
        "n": n,
        "k_cells": k_cells,
        "empty_strata_count": 0,
        "min_cell_count": int(counts.min()),
        "max_cell_count": int(counts.max()),
        "plain": plain,
        "post_stratified": ps_est,
        "difference": ps_est - plain,
        "conditional_hoeffding_radius": radius,
        "reject_conditional_hoeffding": bool(abs(ps_est) >= radius),
        "exact_binomial_valid_for_ps": False,
    }
    if chosen_arm is not None and reward_bit is not None:
        arms = _joint._strict_bit_array(chosen_arm, "chosen_arm")
        rewards = _joint._strict_bit_array(reward_bit, "reward_bit")
        if arms.shape[0] != n or rewards.shape[0] != n:
            raise ContractError("chosen_arm/reward_bit length mismatch")
        c1 = np.bincount(codes[arms == 1], minlength=k_cells)
        c0 = np.bincount(codes[arms == 0], minlength=k_cells)
        if np.any(c1 == 0) or np.any(c0 == 0):
            out["hajek_ps"] = {"defined": False, "reason": "empty_stratum_arm", "auxiliary_only": True}
        else:
            s1 = np.bincount(codes[arms == 1], weights=rewards[arms == 1].astype(np.float64), minlength=k_cells)
            s0 = np.bincount(codes[arms == 0], weights=rewards[arms == 0].astype(np.float64), minlength=k_cells)
            m_diff = (s1 / c1) - (s0 / c0)
            out["hajek_ps"] = {
                "defined": True,
                "estimate": float(np.sum(chi_cell * m_diff) / k_cells),
                "auxiliary_only": True,
            }
    return out


def signed_flag_and_resolve(
    context_bits,
    weights,
    *,
    g=2,
    r=1,
    flag_threshold=None,
    alpha=0.05,
    delta_flag=0.02,
    seed=0,
):
    """Signed sketch flag-and-resolve with corrected ``(r + 1) * d`` arithmetic schedule.

    Cross buckets ``(a, b)`` store ``D_{ab} = sum_t w_t S_a(X_t) S_b(X_t)`` where
    ``S_a = sum_{i in a} sigma_i X_i`` (``X_i in {-1, +1}``). Flags cross buckets
    where ``|D_{ab}| >= v`` in any row (OR rule) and resolves flagged cross buckets
    plus all within-group pairs using exact pair statistics and Bonferroni cut
    across ``M = d + C(d, 2)``.
    """
    x = _validate_bit_matrix(context_bits, max_d=128)
    n, d = x.shape
    w = _validate_int_weights(weights, n).astype(np.int64)
    if not _positive_int(g) or g < 2 or g > d:
        raise ContractError(f"group size g must lie in [2, {d}], got {g!r}")
    if not _positive_int(r):
        raise ContractError("row count r must be >= 1")
    lay = _joint.padded_group_layout(d, g)
    g_cnt = lay["n_groups"]
    d_pad = lay["d_padded"]
    s_pairs = g * g
    m_full = d + d * (d - 1) // 2
    # Conservative distribution-free Bernstein null flag threshold if not supplied.
    if flag_threshold is None:
        v_cut = math.ceil(
            math.sqrt(2.0 * n * s_pairs * math.log(2.0 / delta_flag))
            + (2.0 / 3.0) * s_pairs * math.log(2.0 / delta_flag)
        )
    else:
        v_cut = float(flag_threshold)

    x_pm = np.zeros((n, d_pad), dtype=np.int8)
    x_pm[:, :d] = (2 * x.astype(np.int8) - 1)
    rng = np.random.default_rng(seed)

    flagged_cross_total = 0
    candidate_pairs = set()
    row_summaries = []
    for row in range(r):
        perm = rng.permutation(d_pad)
        signs = rng.choice(np.array([-1, 1], dtype=np.int8), size=d_pad)
        groups = [perm[a * g : (a + 1) * g] for a in range(g_cnt)]
        grp_sums = np.empty((n, g_cnt), dtype=np.int16)
        for a, idxs in enumerate(groups):
            grp_sums[:, a] = (x_pm[:, idxs] * signs[idxs]).sum(axis=1)
        # Within-group real pairs always resolved.
        for idxs in groups:
            real = sorted(int(i) for i in idxs if i < d)
            for p_i in range(len(real)):
                for p_j in range(p_i + 1, len(real)):
                    candidate_pairs.add((real[p_i], real[p_j]))
        weighted_s = grp_sums.astype(np.float64) * w[:, None]
        # Cross bucket sums D_{ab} = sum_t w_t S_a S_b.
        gram = weighted_s.T @ grp_sums.astype(np.float64)
        row_flagged = 0
        for a in range(g_cnt):
            for b in range(a + 1, g_cnt):
                if abs(gram[a, b]) >= v_cut:
                    row_flagged += 1
                    ra = [int(i) for i in groups[a] if i < d]
                    rb = [int(j) for j in groups[b] if j < d]
                    for i in ra:
                        for j in rb:
                            candidate_pairs.add((min(i, j), max(i, j)))
        flagged_cross_total += row_flagged
        row_summaries.append({"row": row, "flagged_cross_buckets": row_flagged})

    resolved_list = sorted(candidate_pairs)
    resolved_stats = _exact_mask_sums(x, w, resolved_list)
    u_full = _joint.exact_binomial_two_sided_threshold(n, m_full, alpha)
    accepted = [pair for pair, val in resolved_stats.items() if abs(val) >= u_full]
    n_cross = g_cnt * (g_cnt - 1) // 2
    n_within = g_cnt * (g * (g - 1) // 2)
    # Corrected (r + 1) * d schedule from U4-C16.
    arith_ops = n * ((r + 1) * d + r * n_cross + n_within) + n * s_pairs * flagged_cross_total
    return {
        "g": g,
        "r": r,
        "layout": lay,
        "flag_threshold_v": float(v_cut),
        "threshold_full_u": u_full,
        "m_full": m_full,
        "flagged_cross_total": flagged_cross_total,
        "resolved_pairs_count": len(resolved_list),
        "resolved_stats": resolved_stats,
        "accepted_pairs": accepted,
        "rows": row_summaries,
        "arithmetic_schedule": "(r+1)*d",
        "arithmetic_ops": int(arith_ops),
        "arithmetic_direct": int(n * m_full),
        "hoeffding_fwer_bound": alpha,
    }


def signed_count_sketch(
    context_bits,
    weights,
    *,
    g=4,
    r=15,
    mode="independent_batches",
    threshold=0.0,
    seed=0,
):
    """Signed Count-Sketch separating independent batches from shared readout (U4-C19/C20).

    Includes the exact ``r * M`` median readout/comparison cost in ``arithmetic_ops``.
    """
    x = _validate_bit_matrix(context_bits, max_d=128)
    n, d = x.shape
    w = _validate_int_weights(weights, n).astype(np.int64)
    if not _positive_int(g) or g < 2 or g > d:
        raise ContractError(f"group size g must lie in [2, {d}], got {g!r}")
    if not _positive_int(r):
        raise ContractError("row count r must be >= 1")
    if mode not in ("independent_batches", "shared_readout"):
        raise ContractError("mode must be 'independent_batches' or 'shared_readout'")
    if mode == "independent_batches" and n < r:
        raise ContractError(f"independent_batches requires n >= r ({n} < {r})")

    lay = _joint.padded_group_layout(d, g)
    g_cnt = lay["n_groups"]
    d_pad = lay["d_padded"]
    m_pairs = d * (d - 1) // 2
    x_pm = np.zeros((n, d_pad), dtype=np.int8)
    x_pm[:, :d] = 2 * x.astype(np.int8) - 1
    rng = np.random.default_rng(seed)

    slices = _block_bounds(n, r) if mode == "independent_batches" else [(0, n)] * r
    all_pairs = [(i, j) for i in range(d) for j in range(i + 1, d)]
    pair_to_idx = {p: idx for idx, p in enumerate(all_pairs)}
    row_ests = np.empty((r, m_pairs), dtype=np.float64)

    for row, (s0, s1) in enumerate(slices):
        nr = s1 - s0
        perm = rng.permutation(d_pad)
        signs = rng.choice(np.array([-1, 1], dtype=np.int8), size=d_pad)
        group_of = np.empty(d_pad, dtype=np.int32)
        for a in range(g_cnt):
            group_of[perm[a * g : (a + 1) * g]] = a
        grp_sums = np.empty((nr, g_cnt), dtype=np.int16)
        for a in range(g_cnt):
            idxs = perm[a * g : (a + 1) * g]
            grp_sums[:, a] = (x_pm[s0:s1, idxs] * signs[idxs]).sum(axis=1)
        ws = grp_sums.astype(np.float64) * w[s0:s1, None]
        gram = ws.T @ grp_sums.astype(np.float64)
        # Fill cross-bucket unbiased sketches and direct within-group estimates.
        xr = x_pm[s0:s1, :d].astype(np.float64)
        for i in range(d):
            gi = group_of[i]
            si = signs[i]
            for j in range(i + 1, d):
                gj = group_of[j]
                idx = pair_to_idx[(i, j)]
                if gi == gj:
                    row_ests[row, idx] = float(np.dot(w[s0:s1], xr[:, i] * xr[:, j])) / nr
                else:
                    row_ests[row, idx] = float(si * signs[j] * gram[gi, gj]) / nr

    medians = np.median(row_ests, axis=0)
    selected = [all_pairs[i] for i in range(m_pairs) if abs(medians[i]) >= threshold]
    n_buckets = g_cnt * (g_cnt - 1) // 2 + g_cnt
    total_reads_processed = sum(s1 - s0 for s0, s1 in slices)
    median_cost = r * m_pairs
    # Per-row work: (d + n_buckets) per processed read + r*M median readout cost.
    arith_ops = total_reads_processed * (d + n_buckets) + median_cost
    return {
        "mode": mode,
        "g": g,
        "r": r,
        "hoeffding_valid": mode == "independent_batches",
        "warning": (
            None
            if mode == "independent_batches"
            else "shared readout violates row-independence Hoeffding proof"
        ),
        "n_buckets_per_row": n_buckets,
        "median_estimates": medians,
        "pairs": all_pairs,
        "selected_pairs": selected,
        "median_cost_ops": int(median_cost),
        "total_reads": int(n),
        "arithmetic_ops": int(arith_ops),
        "read_ratio_note": "Theta(M/k) vs full screen" if mode == "independent_batches" else "empirical_only",
    }


def hierarchical_dyadic_refine(g, gamma_min, *, m0_plus_f0=0.1, flagged_paths=1):
    """Cost and sample lower bound for dyadic refinement of a ``g x g`` bucket (U4-C21).

    Research-only diagnostic: reports why dyadic refinement is not recommended
    for J02 in this problem family (``g=2`` has only 4 pairs/bucket, while
    ``g>=8`` inflates level-0 read requirements by ``g^2``).
    """
    if not _positive_int(g) or (g & (g - 1)) != 0 or g < 2:
        raise ContractError("g must be a power of 2 >= 2")
    if not (isinstance(gamma_min, (int, float)) and 0.0 < float(gamma_min) < 1.0):
        raise ContractError("gamma_min must lie in (0, 1)")
    if not (isinstance(m0_plus_f0, (int, float)) and 0.0 < float(m0_plus_f0) < 0.5):
        raise ContractError("m0_plus_f0 must lie in (0, 0.5)")
    levels = g.bit_length() - 1
    per_path_cost = 4 * g - 4 + 4 * levels
    direct_cost = g * g
    level_0_read_lb = (g * g / (float(gamma_min) ** 2)) * math.log(1.0 / (2.0 * float(m0_plus_f0)))
    return {
        "g": g,
        "levels": levels,
        "per_path_ops_per_read": int(per_path_cost),
        "direct_resolve_ops_per_read": int(direct_cost),
        "total_refine_ops_per_read": int(flagged_paths * per_path_cost),
        "cheaper_than_direct_ops": per_path_cost < direct_cost,
        "level_0_bucket_pairs": int(g * g),
        "level_0_read_lower_bound": float(level_0_read_lb),
        "recommended_for_j02": False,
        "reason": "g=2 needs no refinement (4 pairs/bucket) and g>=8 inflates n by g^2 (U4-C18/C21)",
    }


class LibraryBonferroniProposer:
    """Research-only learned proposer using strictly self-confirmed prior library entries."""

    def __init__(self, all_masks, *, library_masks=(), omega=0.5, metadata=None):
        if metadata is not None:
            _joint.check_proposer_data_boundary(metadata)
        if not (isinstance(omega, (int, float)) and 0.0 < float(omega) < 1.0):
            raise ContractError("omega must lie strictly in (0, 1)")
        self.all_masks = tuple(sorted(set(tuple(m) for m in all_masks)))
        lib = sorted(set(tuple(m) for m in library_masks) & set(self.all_masks))
        self.library = tuple(lib)
        self.non_library = tuple(m for m in self.all_masks if m not in set(self.library))
        self.omega = float(omega)

    def alpha_allocations(self, alpha):
        out = {}
        if self.library and self.non_library:
            a_l = alpha * self.omega / len(self.library)
            a_n = alpha * (1.0 - self.omega) / len(self.non_library)
        elif self.library:
            a_l = alpha / len(self.library)
            a_n = 0.0
        else:
            a_l = 0.0
            a_n = alpha / len(self.all_masks)
        for m in self.library:
            out[m] = a_l
        for m in self.non_library:
            out[m] = a_n
        return out

    def inference_ops(self):
        return len(self.all_masks)


def compare_proposers_equal_compute(
    context_bits,
    weights,
    *,
    library_masks=(),
    omega=0.5,
    alpha=0.05,
    delta_miss=0.05,
    c_effect=0.2442,
    rho=None,
    criterion="worst_case",
    lambda_p=None,
    arith_train=0,
    arith_hp=0,
    metadata=None,
):
    """Run uniform statistical vs learned library proposer on one shared probe stream."""
    if metadata is not None:
        _joint.check_proposer_data_boundary(metadata)
    x = _validate_bit_matrix(context_bits, max_d=128)
    n, d = x.shape
    w = _validate_int_weights(weights, n)
    hist = group_pair_histogram(x, w, h=min(4, d), blocks=1)
    masks = hist["masks"]
    totals = hist["totals"]
    m_full = len(masks)

    u_unif = _joint.exact_binomial_two_sided_threshold(n, m_full, alpha)
    stat_accepted = [masks[i] for i in range(m_full) if abs(int(totals[i])) >= u_unif]

    proposer = LibraryBonferroniProposer(masks, library_masks=library_masks, omega=omega, metadata=metadata)
    alloc = proposer.alpha_allocations(alpha)
    learned_accepted = []
    for i, mask in enumerate(masks):
        u_m = _joint.exact_binomial_two_sided_threshold(n, 1, alloc[mask])
        if abs(int(totals[i])) >= u_m:
            learned_accepted.append(mask)

    if proposer.library and proposer.non_library:
        wb = _joint.weighted_bonferroni_sample_size(
            c_effect,
            m_full,
            len(proposer.library),
            omega,
            delta_fa=alpha,
            delta_miss=delta_miss,
            rho=rho,
            criterion=criterion,
        )
        reads_stat = wb["uniform_first"]
        reads_learned = wb["learned_first"]
    else:
        alpha_unif = alpha / m_full
        p_alt = 0.5 * (1.0 + c_effect)
        nh = _joint._n_hoeffding(c_effect, m_full, alpha / 2.0, delta_miss)
        n_opt = nh
        for n_cand in range(1, nh + 1):
            u_cand = _joint.exact_binomial_two_sided_threshold(n_cand, 1, alpha_unif)
            if _joint._binom_cdf((n_cand + u_cand + 1) // 2 - 1, n_cand, p_alt) <= delta_miss:
                n_opt = n_cand
                break
        reads_stat = n_opt
        reads_learned = n_opt
        wb = None

    comp = _joint.equal_compute_proposer_comparison(
        reads_stat=reads_stat,
        arith_stat=hist["arithmetic_hist"],
        reads_learned=reads_learned,
        arith_screen_learned=hist["arithmetic_hist"],
        arith_train=arith_train,
        arith_infer=proposer.inference_ops(),
        arith_hp=arith_hp,
        lambda_p=lambda_p,
        criterion=criterion,
        metadata=metadata,
    )
    comp["n_stream_shared"] = n
    comp["m_full"] = m_full
    comp["library_size"] = len(proposer.library)
    comp["stat_accepted"] = stat_accepted
    comp["learned_accepted"] = learned_accepted
    comp["weighted_bonferroni_design"] = wb
    return comp


def screen_two_arm_d3(
    context_bits,
    chosen_arm,
    reward_bit,
    *,
    propensity=None,
    blocks=4,
    top_k=8,
    order=2,
    alpha=0.05,
    delta_miss=0.05,
    mei=0.2442,
    h=4,
    budget=None,
    bundle_m=0,
    bundle_g=8,
    recall_masks=(),
    post_stratify_bits=None,
    seed=0,
    max_ram_bytes=None,
    max_wall_seconds=None,
):
    """Two-stage D3 fixed-width Walsh rank-sum screen with energy contrast and I1/I2 support.

    Discovery freezes ALL ``top_k`` candidates before touching the fresh
    verification split. Reports cumulative-gain prefix length ``k_pred`` solely
    for prediction scoring (never used to prune verification).
    """
    x = _validate_bit_matrix(context_bits, max_d=128)
    n, d = x.shape
    if propensity is not None:
        props = np.asarray(propensity, dtype=np.float64)
        if props.shape != (n,):
            raise ContractError("propensity must match probe count")
        for p_val in props:
            _joint.validate_propensity(float(p_val), require_fixed_pi=True)
    w = _joint.two_arm_integer_weights(chosen_arm, reward_bit)
    arms = _joint._strict_bit_array(chosen_arm, "chosen_arm")
    rewards = _joint._strict_bit_array(reward_bit, "reward_bit")
    if n < 2 * max(1, blocks):
        raise ContractError("need at least 2 * blocks probes for chronological split")
    if order != 2:
        raise ContractError("screen_two_arm_d3 supports order=2 (use group_triple_histogram for order=3)")
    if not _positive_int(top_k):
        raise ContractError("top_k must be >= 1")

    split = n // 2
    x_disc, w_disc = x[:split], w[:split]
    x_ver, w_ver = x[split:], w[split:]
    arms_ver, rewards_ver = arms[split:], rewards[split:]
    rng = np.random.default_rng(seed)

    hist = group_pair_histogram(
        x_disc,
        w_disc,
        h=min(h, d),
        blocks=blocks,
        return_counts=True,
        max_ram_bytes=max_ram_bytes,
        max_wall_seconds=max_wall_seconds,
    )
    masks = hist["masks"]
    m_full = len(masks)
    block_stats = hist["block_stats"]
    scores = _block_aggregate_scores(block_stats, rng)

    # I1 stratified dictionary + RQ-14 minimax width allocation.
    n_unary = d
    n_pairs = m_full - d
    n_recall = len(set(tuple(m) for m in recall_masks))
    if budget is not None and budget < m_full:
        alloc = _joint.allocate_minimax_budget(
            budget, {"unary": n_unary, "pair": n_pairs, "recall": max(0, n_recall)}
        )
        b_u = alloc["budgets"]["unary"]
        b_p = alloc["budgets"]["pair"]
        unary_idx = list(range(n_unary)) if b_u == n_unary else sorted(
            int(v) for v in rng.choice(n_unary, size=b_u, replace=False)
        )
        pair_pool = np.arange(n_unary, m_full)
        pair_idx = pair_pool.tolist() if b_p == n_pairs else sorted(
            int(v) for v in rng.choice(pair_pool, size=b_p, replace=False)
        )
        active_idx = sorted(set(unary_idx + pair_idx))
    else:
        alloc = _joint.allocate_minimax_budget(
            m_full + n_recall, {"unary": n_unary, "pair": n_pairs, "recall": max(0, n_recall)}
        )
        active_idx = list(range(m_full))

    active_arr = np.asarray(active_idx, dtype=np.int32)
    bundle_info = None
    if bundle_m > 0:
        bundle_info = random_bundle_propose(
            x_disc,
            w_disc,
            g=min(bundle_g, d),
            m=bundle_m,
            order=2,
            alpha=alpha,
            delta_miss=delta_miss,
            c_effect=mei,
            model="A",
            seed=int(rng.integers(0, 1 << 31)),
            max_ram_bytes=max_ram_bytes,
        )
        b_set = set(bundle_info["proposed_masks"])
        existing = set(active_idx)
        for idx, mask in enumerate(masks):
            if mask in b_set and idx not in existing:
                active_idx.append(idx)
                existing.add(idx)
        active_idx.sort()
        active_arr = np.asarray(active_idx, dtype=np.int32)

    # Top-K under all three aggregations (rank_sum primary, energy & sum_abs controls).
    top_sets = {}
    for stat_name in ("rank_sum", "energy", "sum_abs"):
        sub_scores = scores[stat_name][active_arr]
        local_top = _topk_random_tie(sub_scores, top_k, rng)
        top_sets[stat_name] = [int(active_arr[i]) for i in local_top]

    frozen_indices = top_sets["rank_sum"]
    frozen_masks = [masks[i] for i in frozen_indices]
    # Prediction-only cumulative-gain prefix length k_pred (never prunes verification!).
    disc_coefs = np.asarray([int(hist["totals"][i]) / split for i in frozen_indices], dtype=np.float64)
    cum_score = np.zeros(split, dtype=np.float64)
    gains = []
    for pos, mask in enumerate(frozen_masks):
        chi = np.ones(split, dtype=np.float64)
        for b in mask:
            chi *= 2.0 * x_disc[:, b].astype(np.float64) - 1.0
        cum_score += disc_coefs[pos] * chi
        gains.append(float(np.sum((cum_score > 0.0) * w_disc.astype(np.float64))))
    k_pred = int(np.argmax(gains)) + 1 if gains else 0

    # Fresh verification across ALL frozen top-K candidates (U4-C8).
    ver_sums = _exact_mask_sums(x_ver, w_ver, frozen_masks)
    m_ver = len(frozen_masks)
    ver_results = {}
    for mask in frozen_masks:
        t_val = ver_sums[mask]
        p_two = _joint.exact_binomial_two_sided_p(abs(t_val), len(w_ver))
        p_bonf = _joint.exact_binomial_bonferroni_p(abs(t_val), len(w_ver), m_ver)
        entry = {
            "T_ver": int(t_val),
            "n_ver": len(w_ver),
            "delta_hat": float(t_val / len(w_ver)),
            "p_two_sided": p_two,
            "p_bonferroni": p_bonf,
            "accept": bool(p_bonf <= alpha),
            "hajek_aux": _joint.hajek_cell_difference(arms_ver, rewards_ver),
        }
        if post_stratify_bits is not None and set(mask).issubset(post_stratify_bits):
            entry["post_stratified"] = post_stratify_estimate(
                x_ver,
                w_ver,
                mask,
                strata_bits=post_stratify_bits,
                alpha=alpha,
                m_tests=m_ver,
                chosen_arm=arms_ver,
                reward_bit=rewards_ver,
            )
        ver_results[mask] = entry

    energy_ver_sums = _exact_mask_sums(x_ver, w_ver, [masks[i] for i in top_sets["energy"]])
    energy_accepted = [
        mask
        for mask, t_val in energy_ver_sums.items()
        if _joint.exact_binomial_bonferroni_p(abs(t_val), len(w_ver), len(energy_ver_sums)) <= alpha
    ]

    return {
        "n_disc": split,
        "n_ver": len(w_ver),
        "m_full": m_full,
        "active_dict_size": len(active_idx),
        "allocation": alloc,
        "bundle_info": bundle_info,
        "frozen_rank_sum_masks": frozen_masks,
        "energy_top_masks": [masks[i] for i in top_sets["energy"]],
        "sum_abs_top_masks": [masks[i] for i in top_sets["sum_abs"]],
        "k_pred_only": k_pred,
        "verification": ver_results,
        "accepted_rank_sum": [m for m, r in ver_results.items() if r["accept"]],
        "accepted_energy_control": energy_accepted,
        "hajek_overall_aux": _joint.hajek_cell_difference(arms_ver, rewards_ver),
        "histogram_meta": {
            "layout": hist["layout"],
            "estimated_bytes": hist["estimated_bytes"],
            "arithmetic_hist": hist["arithmetic_hist"],
            "arithmetic_direct": hist["arithmetic_direct"],
            "elapsed_seconds": hist["elapsed_seconds"],
        },
        "rank_sum_superiority_claimed": False,
    }


def _make_j02_seed_entry(eid, split, idx, consumer_sha):
    return {
        "id": eid,
        "split": split,
        "entropy": [J02_SEED_ROOTS[split], _J02_SCOPE_TAG, idx, _SPLIT_CODES[split], 1],
        "spawn_key": [],
        "consumer": "studies/joint/screen.py",
        "consumer_sha256": consumer_sha,
    }


def build_j02_seed_registry(j01_protocol_path=None):
    """Build explicit 5-word J02 seed registry verified disjoint from v1.0.0 and J01."""
    consumer_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    specs = [
        ("J02-dev-support_enum", "dev", 1),
        ("J02-dev-xor_bundle", "dev", 2),
        ("J02-dev-nuisance_strat", "dev", 3),
        ("J02-dev-sketch_compare", "dev", 4),
        ("J02-dev-scaling", "dev", 5),
        ("J02-confirm-support_enum", "confirm", 1),
        ("J02-confirm-xor_bundle", "confirm", 2),
        ("J02-confirm-nuisance_strat", "confirm", 3),
        ("J02-confirm-sketch_compare", "confirm", 4),
        ("J02-confirm-scaling", "confirm", 5),
        ("J02-theory-bundle_bounds", "theory", 1),
        ("J02-theory-sketch_parity", "theory", 2),
    ]
    entries = [_make_j02_seed_entry(eid, sp, idx, consumer_sha) for eid, sp, idx in specs]
    reg = {
        "format": _gen.SEED_REG_FORMAT,
        "numpy_version": np.__version__,
        "bit_generator": _gen.EXPECTED_BIT_GENERATOR,
        "root_seeds": dict(J02_SEED_ROOTS),
        "derivation_rule": "explicit_5word_entropy_[root,1102,idx,split_code,1]",
        "entries": entries,
    }
    excluded_roots = set()
    excluded_pools = set()
    if j01_protocol_path is not None:
        j01 = json.loads(Path(j01_protocol_path).read_text())
        sr = j01["seed_registry"]
        for r in sr.get("excluded_ranges", []):
            if "values" in r:
                excluded_roots.update(int(v) for v in r["values"])
            else:
                excluded_roots.update(range(int(r["start"]), int(r["end"]) + 1))
        for e in sr.get("entries", []):
            excluded_roots.add(int(e["entropy"][0]))
            excluded_pools.add(_gen._pool_key(e["entropy"], e.get("spawn_key", [])))
    repo_root = Path(__file__).resolve().parents[2]
    check = _gen.verify_seed_registration(
        reg,
        excluded_roots=excluded_roots,
        excluded_pools=excluded_pools,
        repo_root=repo_root,
    )
    if not check["ok"]:
        raise ContractError(f"J02 seed registry failed C0-C6: {check['failures']}")
    return reg, check


def _sample_two_arm_family(rng, family, n, d=6):
    x = rng.integers(0, 2, size=(n, d), dtype=np.uint8)
    s = 2 * x.astype(np.float64) - 1.0
    a = rng.integers(0, 2, size=n, dtype=np.int8)
    # Family-specific two-arm advantage Delta(x) in [-1, 1].
    if family == "xor_pair":
        delta = 0.35 * (s[:, 1] * s[:, 2])
    elif family == "shared_nuisance_mux":
        # Shared nuisance: +0.30*a + 0.35*mux(a, u, v) in bits (0, 1, 2).
        mux = np.where(s[:, 0] > 0, s[:, 1], s[:, 2])
        delta = 0.30 * s[:, 0] + 0.35 * mux
    elif family == "mux_clean":
        delta = 0.35 * np.where(s[:, 0] > 0, s[:, 1], s[:, 2])
    elif family == "null":
        delta = np.zeros(n, dtype=np.float64)
    else:
        raise ContractError(f"unknown family {family!r}")
    p0 = 0.5
    p1 = np.clip(p0 + delta, 0.01, 0.99)
    prob = np.where(a == 1, p1, p0)
    y = (rng.random(n) < prob).astype(np.int8)
    return x, a, y


def build_j02_evidence(out_dir, *, j01_protocol_path=None):
    """Generate compact deterministic ``support.csv`` and ``scaling.json`` under ``out_dir``."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    seed_reg, seed_check = build_j02_seed_registry(j01_protocol_path=j01_protocol_path)

    # 1. Deterministic support.csv
    rows = []
    # (a) Exact 6-bit enumeration sign & gain agreement (64 cells * 10 balanced reps).
    x_enum = np.array([[(c >> b) & 1 for b in range(6)] for c in range(64)], dtype=np.uint8)
    x_bal = np.tile(x_enum, (20, 1))
    s_bal = 2 * x_bal.astype(np.int8) - 1
    # Exact balanced D3 weights for mux(0, 1, 2): delta = 0.35 * mux => 13.5 vs 6.5 per 20.
    mux_sign = np.where(s_bal[:, 0] > 0, s_bal[:, 1], s_bal[:, 2])
    rep_idx = np.repeat(np.arange(20), 64)
    w_bal = np.where(rep_idx < np.where(mux_sign > 0, 17, 3), 1, -1).astype(np.int8)
    hist_enum = group_pair_histogram(x_bal, w_bal, h=2, blocks=1)
    direct_enum = _exact_mask_sums(x_bal, w_bal, hist_enum["masks"])
    for idx, mask in enumerate(hist_enum["masks"]):
        h_val = int(hist_enum["totals"][idx])
        d_val = int(direct_enum[mask])
        if h_val != 0 or mask in ((0,), (1,), (2,), (0, 1), (0, 2), (1, 2)):
            rows.append(
                {
                    "section": "exact_enum_sign_gain",
                    "scenario": "mux_6bit_balanced",
                    "d": 6,
                    "mask": "|".join(map(str, mask)),
                    "stat_hist": h_val,
                    "stat_direct": d_val,
                    "sign_match": int(np.sign(h_val) == np.sign(d_val)),
                    "exact_match": int(h_val == d_val),
                    "note": "delta_hat=" + f"{h_val / len(w_bal):.6f}",
                }
            )

    # Exact balanced gain check on the 4-term mux support {(1,), (2,), (0,1), (0,2)}.
    # With delta(x) = 0.35 * mux(x_0, x_1, x_2), exact balanced gain sum_t sign(sum_4) * w_t = 448.
    sum4 = np.zeros(len(w_bal), dtype=np.float64)
    for mask in ((1,), (2,), (0, 1), (0, 2)):
        chi = np.ones(len(w_bal), dtype=np.float64)
        for b in mask:
            chi *= 2.0 * x_bal[:, b].astype(np.float64) - 1.0
        idx_m = hist_enum["masks"].index(mask)
        sum4 += (int(hist_enum["totals"][idx_m]) / len(w_bal)) * chi
    gain_hist = int(np.sum((sum4 > 0.0) * w_bal.astype(np.int64)))
    gain_exact = int(np.sum((mux_sign > 0) * w_bal.astype(np.int64)))
    rows.append(
        {
            "section": "exact_enum_sign_gain",
            "scenario": "mux_6bit_balanced_gain",
            "d": 6,
            "mask": "1|2|0_1|0_2",
            "stat_hist": gain_hist,
            "stat_direct": gain_exact,
            "sign_match": int(np.sign(gain_hist) == np.sign(gain_exact)),
            "exact_match": int(gain_hist == gain_exact),
            "note": f"gain_per_probe={gain_hist / len(w_bal):.6f}",
        }
    )

    # (b) Zero-marginal XOR random-bundle recovery (confirm seed entry).
    rng_xor = np.random.default_rng(
        np.random.SeedSequence(seed_reg["entries"][6]["entropy"])
    )
    x_xor, a_xor, y_xor = _sample_two_arm_family(rng_xor, "xor_pair", 1600, d=12)
    w_xor = _joint.two_arm_integer_weights(a_xor, y_xor)
    # Build bundles ensuring exact stats; run m=12, g=6 (p_{6,2} = 15/66 = 0.227).
    xor_hits_bundle = 0
    xor_hits_unary_gate = 0
    n_trials = 32
    for _ in range(n_trials):
        xt, at, yt = _sample_two_arm_family(rng_xor, "xor_pair", 1024, d=12)
        wt = _joint.two_arm_integer_weights(at, yt)
        ht = group_pair_histogram(xt, wt, h=4, blocks=1)
        u_cut = _joint.exact_binomial_two_sided_threshold(1024, len(ht["masks"]), 0.05)
        u1_ok = abs(int(ht["totals"][1])) >= u_cut
        u2_ok = abs(int(ht["totals"][2])) >= u_cut
        if u1_ok and u2_ok:
            xor_hits_unary_gate += 1
        bp = random_bundle_propose(
            xt,
            wt,
            g=6,
            m=12,
            order=2,
            alpha=0.05,
            c_effect=0.2442,
            model="A",
            seed=int(rng_xor.integers(0, 1 << 31)),
        )
        if (1, 2) in bp["mask_stats"] and abs(bp["mask_stats"][(1, 2)]) >= bp["threshold_u"]:
            xor_hits_bundle += 1
    rows.append(
        {
            "section": "xor_random_bundle",
            "scenario": "d12_g6_m12_n1024_32trials",
            "d": 12,
            "mask": "1|2",
            "stat_hist": xor_hits_bundle,
            "stat_direct": xor_hits_unary_gate,
            "sign_match": 1,
            "exact_match": int(xor_hits_bundle > xor_hits_unary_gate),
            "note": f"bundle_rate={xor_hits_bundle/n_trials:.4f};unary_gate_rate={xor_hits_unary_gate/n_trials:.4f}",
        }
    )

    # (c) Shared-nuisance overlap + I2 post-stratification + rank-sum vs energy contrast.
    rng_nui = np.random.default_rng(
        np.random.SeedSequence(seed_reg["entries"][7]["entropy"])
    )
    xn, an, yn = _sample_two_arm_family(rng_nui, "shared_nuisance_mux", 2400, d=6)
    res_nui = screen_two_arm_d3(
        xn,
        an,
        yn,
        blocks=4,
        top_k=6,
        alpha=0.05,
        mei=0.2442,
        post_stratify_bits=(0, 1, 2),
        seed=int(rng_nui.integers(0, 1 << 31)),
    )
    for mask in ((0,), (1,), (2,), (0, 1), (0, 2), (1, 2)):
        ps = post_stratify_estimate(
            xn,
            _joint.two_arm_integer_weights(an, yn),
            mask,
            strata_bits=(0, 1, 2),
            alpha=0.05,
            m_tests=21,
            chosen_arm=an,
            reward_bit=yn,
        )
        rows.append(
            {
                "section": "nuisance_i2_ps",
                "scenario": "shared_nuisance_mux_n2400",
                "d": 6,
                "mask": "|".join(map(str, mask)),
                "stat_hist": int(mask in res_nui["accepted_rank_sum"]),
                "stat_direct": int(mask in res_nui["accepted_energy_control"]),
                "sign_match": int(ps["defined"]),
                "exact_match": int(ps["empty_strata_count"] == 0),
                "note": (
                    f"plain={ps['plain']:.5f};ps={ps['post_stratified']:.5f};"
                    f"diff={ps['difference']:.5f}"
                    if ps["defined"]
                    else "empty_stratum"
                ),
            }
        )

    # (d) Rank-sum vs energy recall comparison (confirm seed entry).
    rng_cmp = np.random.default_rng(
        np.random.SeedSequence(seed_reg["entries"][8]["entropy"])
    )
    rank_rec, energy_rec, sum_rec = 0, 0, 0
    target_set = {(1,), (2,), (0, 1), (0, 2)}
    n_rep_cmp = 40
    for _ in range(n_rep_cmp):
        xc, ac, yc = _sample_two_arm_family(rng_cmp, "mux_clean", 1024, d=6)
        rc = screen_two_arm_d3(
            xc, ac, yc, blocks=4, top_k=4, alpha=0.05, seed=int(rng_cmp.integers(0, 1 << 31))
        )
        rank_rec += len(set(rc["frozen_rank_sum_masks"]) & target_set)
        energy_rec += len(set(rc["energy_top_masks"]) & target_set)
        sum_rec += len(set(rc["sum_abs_top_masks"]) & target_set)
    rows.append(
        {
            "section": "rank_sum_vs_energy",
            "scenario": "mux_6bit_n1024_blocks4_top4_40rep",
            "d": 6,
            "mask": "1|2|0_1|0_2",
            "stat_hist": rank_rec,
            "stat_direct": energy_rec,
            "sign_match": 1,
            "exact_match": int(energy_rec >= rank_rec),
            "note": f"rank_recall={rank_rec/(4*n_rep_cmp):.4f};energy_recall={energy_rec/(4*n_rep_cmp):.4f};sum_recall={sum_rec/(4*n_rep_cmp):.4f}",
        }
    )

    # (e) Signed flag-and-resolve + Count-Sketch + Dyadic diagnostic.
    sfr = signed_flag_and_resolve(x_xor, w_xor, g=2, r=1, seed=7)
    scs_ind = signed_count_sketch(x_xor, w_xor, g=4, r=4, mode="independent_batches", threshold=0.2, seed=7)
    scs_sh = signed_count_sketch(x_xor, w_xor, g=4, r=4, mode="shared_readout", threshold=0.2, seed=7)
    dya = hierarchical_dyadic_refine(8, 0.2442)
    rows.append(
        {
            "section": "signed_sketch_g19",
            "scenario": "d12_g2_r1_flag_resolve",
            "d": 12,
            "mask": "1|2",
            "stat_hist": int((1, 2) in sfr["accepted_pairs"]),
            "stat_direct": int(sfr["arithmetic_ops"]),
            "sign_match": 1,
            "exact_match": int(sfr["arithmetic_schedule"] == "(r+1)*d"),
            "note": f"direct_ops={sfr['arithmetic_direct']};flagged={sfr['flagged_cross_total']}",
        }
    )
    rows.append(
        {
            "section": "count_sketch_g19",
            "scenario": "d12_g4_r4_ind_vs_shared",
            "d": 12,
            "mask": "1|2",
            "stat_hist": int(scs_ind["hoeffding_valid"]),
            "stat_direct": int(scs_sh["hoeffding_valid"]),
            "sign_match": 1,
            "exact_match": int(scs_ind["median_cost_ops"] == 4 * 66),
            "note": f"median_ops={scs_ind['median_cost_ops']};dyadic_j02_rec={dya['recommended_for_j02']}",
        }
    )

    csv_path = out_path / "support.csv"
    fieldnames = [
        "section",
        "scenario",
        "d",
        "mask",
        "stat_hist",
        "stat_direct",
        "sign_match",
        "exact_match",
        "note",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    # 2. scaling.json across d in {6, 16, 32, 64, 128}
    # Use a balanced exact_n reference note for d=128 (n=1236 -> 24*n*M < 256 MiB).
    rng_sc = np.random.default_rng(
        np.random.SeedSequence(seed_reg["entries"][9]["entropy"])
    )
    ram_cap = int(_joint.RESOURCE_LIMITS["max_ram_bytes"])
    order2_rows = []
    for d_val in (6, 16, 32, 64, 128):
        n_val = 512
        h_val = 2 if d_val == 6 else 4
        x_s = rng_sc.integers(0, 2, size=(n_val, d_val), dtype=np.uint8)
        w_s = rng_sc.choice(np.array([-1, 1], dtype=np.int8), size=n_val)
        tracemalloc.start()
        t0 = time.monotonic()
        res_s = group_pair_histogram(x_s, w_s, h=h_val, blocks=2, return_counts=True)
        elapsed = time.monotonic() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        m_full = d_val + d_val * (d_val - 1) // 2
        order2_rows.append(
            {
                "d": d_val,
                "order": 2,
                "h": h_val,
                "n": n_val,
                "M_full": m_full,
                "layout": res_s["layout"],
                "estimated_hist_bytes": res_s["estimated_bytes"],
                "prototype_24nM_bytes": 24 * n_val * m_full,
                "tracemalloc_peak_bytes": int(peak_bytes),
                "within_256_mib_cap": bool(peak_bytes < ram_cap),
                "wall_seconds": round(elapsed, 6),
                "arithmetic_hist": res_s["arithmetic_hist"],
                "arithmetic_direct": res_s["arithmetic_direct"],
                "sparse_prior_miss_disclosed": 0.0,
                "dictionary_complete": True,
            }
        )

    # Order-3 check: d=64 succeeds (1.302 MB histogram), d=65 and d=128 fail closed!
    x_64 = rng_sc.integers(0, 2, size=(256, 64), dtype=np.uint8)
    w_64 = rng_sc.choice(np.array([-1, 1], dtype=np.int8), size=256)
    tracemalloc.start()
    t0 = time.monotonic()
    res_o3_64 = group_triple_histogram(x_64, w_64, h=2)
    elapsed_o3 = time.monotonic() - t0
    _, peak_o3 = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    refusals = {}
    for bad_d in (65, 128):
        try:
            _joint.enforce_streaming_caps(bad_d, 3, estimated_bytes=_estimate_order3_hist_bytes(bad_d, 2))
            refusals[f"d{bad_d}_order3"] = {"refused": False}
        except (ValueError, MemoryError) as exc:
            refusals[f"d{bad_d}_order3"] = {
                "refused": True,
                "error_type": type(exc).__name__,
                "message": str(exc),
                "sparse_prior_miss_disclosed": 1.0,
            }
    try:
        _joint.enforce_streaming_caps(128, 2, estimated_bytes=ram_cap + 1)
        refusals["ram_over_256mib"] = {"refused": False}
    except MemoryError as exc:
        refusals["ram_over_256mib"] = {
            "refused": True,
            "error_type": type(exc).__name__,
            "message": str(exc),
        }

    # Partial-dictionary sparse-prior miss disclosure example (d=128, order=2, budget=1000).
    m128 = 128 + 128 * 127 // 2
    mm_alloc = _joint.allocate_minimax_budget(1000, {"unary": 128, "pair": 128 * 127 // 2})
    scaling_payload = {
        "schema": "clipr-j02-scaling/1",
        "node": "J02",
        "research_only": True,
        "default_policy": "direct/mlp",
        "resource_limits": dict(_joint.RESOURCE_LIMITS),
        "ram_cap_mib": 256,
        "order2_grid": order2_rows,
        "reference_d128_n1236_prototype_bytes": 24 * 1236 * m128,
        "reference_d128_n1236_prototype_within_256mib": (24 * 1236 * m128) < ram_cap,
        "order3_d64": {
            "d": 64,
            "order": 3,
            "h": 2,
            "n": 256,
            "layout": res_o3_64["layout"],
            "estimated_hist_bytes": res_o3_64["estimated_bytes"],
            "tracemalloc_peak_bytes": int(peak_o3),
            "within_256_mib_cap": bool(peak_o3 < ram_cap),
            "wall_seconds": round(elapsed_o3, 6),
            "count_triples": res_o3_64["count_triples"],
            "expected_triples": res_o3_64["expected_triples"],
        },
        "fail_closed_refusals": refusals,
        "partial_dict_disclosure_example": {
            "d": 128,
            "order": 2,
            "full_M": m128,
            "budget": 1000,
            "allocation": mm_alloc,
            "sparse_prior_miss_if_pair_outside_dict": round(1.0 - mm_alloc["coverage"]["pair"], 6),
        },
        "dyadic_refinement_note": dya,
        "seed_registry": seed_reg,
        "seed_registry_check": seed_check,
        "timing_note": "wall_seconds and tracemalloc_peak_bytes are host-specific measurements; support.csv is deterministic.",
    }
    scaling_path = out_path / "scaling.json"
    scaling_path.write_text(
        json.dumps(scaling_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {"support_csv": str(csv_path), "scaling_json": str(scaling_path)}


def _cli():
    parser = argparse.ArgumentParser(description="J02 exploratory two-arm screening utilities.")
    parser.add_argument("--build-evidence", type=Path, help="Output directory for support.csv and scaling.json")
    parser.add_argument("--j01-protocol", type=Path, default=None, help="Path to J01 protocol.json for seed exclusion")
    args = parser.parse_args()
    if args.build_evidence is not None:
        result = build_j02_evidence(args.build_evidence, j01_protocol_path=args.j01_protocol)
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(json.dumps(demo(), indent=2, sort_keys=True))


if __name__ == "__main__":
    _cli()
