"""Research-only J03 delayed-feedback identification and null-coverage evidence builder.

Generates compact, byte-deterministic evidence artifacts:
- ``action_log.json``: pre-readout frozen score commitments, probe propensity
  commitments, all 8 ledger rejection states, expiry censoring, prefix-only
  prequential cross-prediction, partial-confounding MDE>MEI checks, paired
  no-feedback twin comparison, and outcome-dependent completion-order audit.
- ``null_coverage.json``: synthetic null FWER/Type-I error (``R=40,000``) across
  fair noise, unary-only, nuisance overlap, non-uniform support, delayed
  censoring (``avail`` vs ``complete`` vs ``worst``), power sanity checks, and
  exact U1-C22 R1 vs R2 strict lower-bound verification on same-sign
  heterogeneous nulls.

Nothing in the default ``direct``/``mlp`` path imports or enables this module.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import beta as beta_dist

from clipr_net import joint, policies
from clipr_net.contract import ContractError
from studies.joint import generators as _gen

J03_SEED_ROOTS: dict[str, int] = {
    "dev": 117430417,
    "confirm": 117430421,
    "theory": 117430429,
}
_J03_SCOPE_TAG = 1103
_SPLIT_CODES = {"dev": 1, "confirm": 2, "theory": 3}

D_BITS = 6
NCELL = 1 << D_BITS
ALPHA = 0.05
LN_INV_ALPHA = math.log(1.0 / ALPHA)


def _exact_walsh_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(H, HI, CH, XT, ZC)`` using bit 1 -> +1 sign convention."""
    cells = np.arange(NCELL, dtype=np.int64)
    bits = ((cells[:, None] >> np.arange(D_BITS)[None, :]) & 1).astype(np.float64)
    xt = bits * 2.0 - 1.0
    zc = np.concatenate([np.ones((NCELL, 1), dtype=np.float64), xt], axis=1)
    h_all = np.empty((NCELL, NCELL), dtype=np.float64)
    for mask in range(NCELL):
        col = np.ones(NCELL, dtype=np.float64)
        for bit in range(D_BITS):
            if (mask >> bit) & 1:
                col *= xt[:, bit]
        h_all[:, mask] = col
    hi = np.asarray([m for m in range(NCELL) if m.bit_count() >= 2], dtype=np.int64)
    return h_all, hi, h_all[:, hi], xt, zc


def _world_tables(gen_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w = _gen.build_sixbit_world(gen_id)
    pc = np.asarray([float(v) for v in w.p1], dtype=np.float64)
    pd = np.asarray([float(v) for v in w.p0], dtype=np.float64)
    law = np.asarray([float(v) for v in w.context_law], dtype=np.float64)
    law = law / np.sum(law)
    return pc, pd, law


def _clopper_pearson(k: int, n: int) -> tuple[list[float], float]:
    lo = 0.0 if k == 0 else float(beta_dist.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(0.975, k + 1, n - k))
    up1 = 1.0 if k == n else float(beta_dist.ppf(0.95, k + 1, n - k))
    return [round(lo, 6), round(hi, 6)], round(up1, 6)


def _exact_jstar_one_sided(n_max: int, alpha: float = ALPHA) -> np.ndarray:
    """Exact one-sided sign-test threshold ``j*(m)``: smallest ``k`` with ``P(Bin(m,0.5)>=k)<=alpha``."""
    out = np.zeros(n_max + 1, dtype=np.int64)
    for m in range(1, n_max + 1):
        lo, hi = 0, m + 1
        while lo < hi:
            mid = (lo + hi) // 2
            if mid > m or joint._binom_sf(mid - 1, m, 0.5) <= alpha:
                hi = mid
            else:
                lo = mid + 1
        out[m] = lo
    out[0] = 1
    return out


def _random_relabel_indices(rng: np.random.Generator, r: int) -> np.ndarray:
    """Uniform random bit permutation + bit-flip relabeling indices of shape ``(r, 64)``."""
    # Precompute all 64*720? Fast vectorized per-replicate flip + permutation.
    flips = rng.integers(0, NCELL, size=r, dtype=np.int64)
    perms = np.argsort(rng.random((r, D_BITS)), axis=1)
    cells = np.arange(NCELL, dtype=np.int64)[None, :]
    out = np.zeros((r, NCELL), dtype=np.int64)
    for out_bit in range(D_BITS):
        src_bit = perms[:, out_bit][:, None]
        bit_val = (cells >> src_bit) & 1
        out |= bit_val << out_bit
    return out ^ flips[:, None]


def _make_j03_seed_entry(eid: str, split: str, idx: int, consumer_sha: str) -> dict[str, Any]:
    return {
        "id": eid,
        "split": split,
        "entropy": [J03_SEED_ROOTS[split], _J03_SCOPE_TAG, idx, _SPLIT_CODES[split], 1],
        "spawn_key": [],
        "consumer": "studies/joint/identifiability.py",
        "consumer_sha256": consumer_sha,
    }


def _rng_from_entry(entry: dict[str, Any]) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(list(entry["entropy"])))


def build_j03_seed_registry(
    j01_protocol_path: Path | str | None = None,
    j02_scaling_path: Path | str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build explicit 5-word J03 seed registry disjoint from v1.0.0, J01, and J02."""
    consumer_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    specs = [
        ("J03-dev-action_log", "dev", 1),
        ("J03-dev-prequential", "dev", 2),
        ("J03-dev-completion_audit", "dev", 3),
        ("J03-dev-null_coverage", "dev", 4),
        ("J03-dev-delay_audit", "dev", 5),
        ("J03-dev-power_check", "dev", 6),
        ("J03-confirm-action_log", "confirm", 1),
        ("J03-confirm-prequential", "confirm", 2),
        ("J03-confirm-completion_audit", "confirm", 3),
        ("J03-confirm-null_coverage", "confirm", 4),
        ("J03-confirm-delay_audit", "confirm", 5),
        ("J03-confirm-power_check", "confirm", 6),
        ("J03-theory-r1_r2_exact", "theory", 1),
        ("J03-theory-delay_bounds", "theory", 2),
    ]
    entries = [_make_j03_seed_entry(eid, sp, idx, consumer_sha) for eid, sp, idx in specs]
    reg = {
        "format": _gen.SEED_REG_FORMAT,
        "numpy_version": np.__version__,
        "bit_generator": _gen.EXPECTED_BIT_GENERATOR,
        "root_seeds": dict(J03_SEED_ROOTS),
        "derivation_rule": "explicit_5word_entropy_[root,1103,idx,split_code,1]",
        "entries": entries,
    }
    excluded_roots: set[int] = set()
    excluded_pools: set[str] = set()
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
    if j02_scaling_path is not None:
        j02 = json.loads(Path(j02_scaling_path).read_text())
        sr2 = j02["seed_registry"]
        for e in sr2.get("entries", []):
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
        raise ContractError(f"J03 seed registry failed C0-C6: {check['failures']}")
    return reg, check


def _policy_hash_for_prefix(scope: str, gen: int, tick: int, sum_gamma: int, count: int) -> str:
    payload = json.dumps(
        {"scope": scope, "gen": gen, "tick": tick, "sum_gamma": sum_gamma, "count": count},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _build_action_log(
    reg: dict[str, Any],
    seed_check: dict[str, Any],
) -> dict[str, Any]:
    by_id = {e["id"]: e for e in reg["entries"]}
    rng = _rng_from_entry(by_id["J03-confirm-action_log"])
    scope = "j03-g05-fixed-pi"
    generation = 1
    n = 256
    h_delay = 16
    min_pi = joint.DEFAULT_MIN_PROPENSITY
    pc_tab, pd_tab, _ = _world_tables("G05")

    ledger = joint.DelayedFeedbackLedger(
        scope=scope,
        generation=generation,
        min_propensity=min_pi,
        require_fixed_pi=True,
    )
    events: list[joint.DelayedProbeEvent] = []
    rng_ids: list[str] = []
    feedbacks_for_twin: list[tuple[joint.FeedbackEvent, int]] = []
    sample_rows: list[dict[str, Any]] = []

    raw_x = rng.integers(0, NCELL, size=n, dtype=np.int64)
    raw_a = rng.integers(0, 2, size=n, dtype=np.int64)
    raw_p = np.where(raw_a == 1, pc_tab[raw_x], pd_tab[raw_x])
    raw_y = (rng.random(n) < raw_p).astype(np.int64)
    raw_lag = rng.integers(0, h_delay + 5, size=n, dtype=np.int64)

    prefix_sum = 0
    prefix_cnt = 0
    cancelled_tick = 5
    for t in range(n):
        x = int(raw_x[t])
        a_bit = int(raw_a[t])
        y_bit = int(raw_y[t])
        action = "c" if a_bit == 1 else "d"
        due = t + 1
        expiry = due + h_delay
        # Pre-readout scores depend ONLY on previously resolved prefix statistics.
        score_vec = [float(prefix_sum) / max(1, prefix_cnt), 0.0]
        score_comm = joint.commit_frozen_scores(
            scope,
            generation,
            t,
            score_vec,
            model_tag="d3_prefix_score",
            tie_break_seed_id=by_id["J03-confirm-action_log"]["id"],
        )
        joint.verify_frozen_scores(
            score_comm,
            scope,
            generation,
            t,
            score_vec,
            model_tag="d3_prefix_score",
            tie_break_seed_id=by_id["J03-confirm-action_log"]["id"],
        )
        policy_hash = _policy_hash_for_prefix(scope, generation, t, prefix_sum, prefix_cnt)
        rng_state_id = f"pcg64:{by_id['J03-confirm-action_log']['id']}:t={t}"
        prop_map = {"c": 0.5, "d": 0.5}
        p_commit = joint.compute_probe_event_commit(
            scope,
            generation,
            t,
            x,
            prop_map,
            policy_hash,
            rng_state_id,
            min_propensity=min_pi,
            require_fixed_pi=True,
        )
        ev = joint.DelayedProbeEvent(
            scope=scope,
            generation=generation,
            t=t,
            context=x,
            action=action,
            propensity=prop_map,
            propensity_commit=p_commit,
            policy_hash=policy_hash,
            proposal_id="u_v_a_mux",
            due=due,
            expiry=expiry,
        )
        ledger.issue(ev, rng_state_id)
        events.append(ev)
        rng_ids.append(rng_state_id)

        if t == cancelled_tick:
            ledger.cancel(t)
        arr = due + int(raw_lag[t])
        fb = joint.FeedbackEvent(scope=scope, generation=generation, t=t, bit=y_bit)
        status = ledger.receive(fb, arrival_tick=arr)
        feedbacks_for_twin.append((fb, arr))
        if status == "applied":
            prefix_sum += (2 * y_bit - 1) * (2 * a_bit - 1)
            prefix_cnt += 1
        if t < 24:
            sample_rows.append(
                {
                    "t": t,
                    "context": x,
                    "action": action,
                    "propensity": prop_map,
                    "score_commit": score_comm.digest,
                    "propensity_commit": p_commit,
                    "policy_hash": policy_hash,
                    "due": due,
                    "expiry": expiry,
                    "arrival_tick": arr,
                    "status": status,
                }
            )

    # Exercise remaining rejection states explicitly (no mutation of prefix).
    ledger.receive(
        joint.FeedbackEvent(scope="other-scope", generation=generation, t=0, bit=1),
        arrival_tick=10,
    )
    ledger.receive(
        joint.FeedbackEvent(scope=scope, generation=generation - 1, t=0, bit=1),
        arrival_tick=10,
    )
    ledger.receive(
        joint.FeedbackEvent(scope=scope, generation=generation, t=9999, bit=1),
        arrival_tick=10,
    )
    # Force one duplicate on first resolved event, one early on an open probe (if any).
    resolved_first = ledger.issue_order_resolved()
    if resolved_first:
        ev0, fb0 = resolved_first[0]
        ledger.receive(fb0, arrival_tick=ev0.due)
    sweep_tick = n + h_delay + 10
    early_ev = joint.DelayedProbeEvent(
        scope=scope,
        generation=generation,
        t=n,
        context=0,
        action="c",
        propensity={"c": 0.5, "d": 0.5},
        propensity_commit=joint.compute_probe_event_commit(
            scope,
            generation,
            n,
            0,
            {"c": 0.5, "d": 0.5},
            _policy_hash_for_prefix(scope, generation, n, prefix_sum, prefix_cnt),
            "early-probe",
            require_fixed_pi=True,
        ),
        policy_hash=_policy_hash_for_prefix(scope, generation, n, prefix_sum, prefix_cnt),
        proposal_id=None,
        due=n + 100,
        expiry=n + 100 + h_delay,
    )
    ledger.issue(early_ev, "early-probe")
    ledger.receive(
        joint.FeedbackEvent(scope=scope, generation=generation, t=n, bit=0),
        arrival_tick=n + 50,
    )
    censor_events = ledger.sweep(sweep_tick)
    if censor_events:
        ce0 = censor_events[0]
        ledger.receive(
            joint.FeedbackEvent(scope=scope, generation=generation, t=ce0.t, bit=1),
            arrival_tick=sweep_tick,
        )

    c_stats = ledger.censoring_stats()
    worst_stats = ledger.interim_worst_case_stats(mode="worst", delta_fa=ALPHA)
    resolved_pairs = ledger.issue_order_resolved()
    r_arms = np.asarray([1 if ev.action == "c" else 0 for ev, _ in resolved_pairs], dtype=np.int8)
    r_y = np.asarray([fb.bit for _, fb in resolved_pairs], dtype=np.int8)
    r_pi = np.full(r_arms.size, 0.5, dtype=np.float64)
    ipw_res = joint.estimate_ipw_d3(r_arms, r_y, r_pi, require_fixed_pi=True)
    snipw_res = joint.estimate_snipw_d3(r_arms, r_y, r_pi, require_fixed_pi=True)
    supp_res = joint.support_lower_tail_check(r_arms, min_propensity=0.5, alpha=ALPHA)
    v_lo = float(np.sum(r_y) / max(1, n))
    v_hi = float((np.sum(r_y) + (n - r_y.size)) / max(1, n))
    ope_iv = joint.ope_censoring_interval(v_lo, v_hi, n, min_propensity=0.5, delta=ALPHA)

    # Prequential chronological cross-prediction + planted future flip invariance.
    rng_pq = _rng_from_entry(by_id["J03-confirm-prequential"])
    n_pq = 256
    pq_x = rng_pq.integers(0, NCELL, size=n_pq, dtype=np.int64)
    pq_bits = ((pq_x[:, None] >> np.arange(D_BITS)[None, :]) & 1).astype(np.float64) * 2.0 - 1.0
    pq_a = rng_pq.integers(0, 2, size=n_pq, dtype=np.int64)
    pq_p = np.where(pq_a == 1, pc_tab[pq_x], pd_tab[pq_x])
    pq_y = (rng_pq.random(n_pq) < pq_p).astype(np.int8)
    pq_pi = np.full(n_pq, 0.5, dtype=np.float64)
    pq_ticks = np.arange(n_pq, dtype=np.int64)

    def _fit_lin(xf: np.ndarray, af: np.ndarray, yf: np.ndarray, pf: np.ndarray) -> np.ndarray:
        gam = ((2.0 * yf - 1.0) * (2.0 * af - 1.0)) / (2.0 * pf)
        return (xf.T @ gam) / max(1, xf.shape[0])

    def _score_lin(model: np.ndarray, xe: np.ndarray) -> np.ndarray:
        return xe @ model

    pq_base = joint.prequential_cross_predict(
        "j03-preq",
        1,
        pq_ticks,
        pq_bits,
        pq_a,
        pq_y,
        pq_pi,
        block_size=32,
        fit_fn=_fit_lin,
        score_fn=_score_lin,
        require_fixed_pi=True,
    )
    pq_y_flip = pq_y.copy()
    cutoff = 160
    pq_y_flip[cutoff:] ^= 1
    pq_flip = joint.prequential_cross_predict(
        "j03-preq",
        1,
        pq_ticks,
        pq_bits,
        pq_a,
        pq_y_flip,
        pq_pi,
        block_size=32,
        fit_fn=_fit_lin,
        score_fn=_score_lin,
        require_fixed_pi=True,
    )
    pre_cutoff_same = [
        b["commitment_digest"] for b in pq_base["blocks"] if b["train_end_exclusive"] <= cutoff
    ] == [
        b["commitment_digest"] for b in pq_flip["blocks"] if b["train_end_exclusive"] <= cutoff
    ]

    # Paired R1+R2 cross-fitted Bayes value on G05 (a=coarse, (a,u,v)=fine).
    mid = n_pq // 2
    r12_g05 = joint.cross_fitted_bayes_value_r1_r2(
        pq_x[:mid].tolist(),
        pq_a[:mid],
        pq_y[:mid],
        pq_pi[:mid],
        pq_x[mid:].tolist(),
        pq_a[mid:],
        pq_y[mid:],
        pq_pi[mid:],
        coarse_key_fn=lambda x: (x >> _gen.A_) & 1,
        fine_key_fn=lambda x: (((x >> _gen.A_) & 1), ((x >> _gen.U_) & 1), ((x >> _gen.V_) & 1)),
        fold_a_ticks=pq_ticks[:mid].tolist(),
        fold_b_ticks=pq_ticks[mid:].tolist(),
    )

    # Partial confounding MDE > MEI across both RQ-03 horizons.
    mei_4096 = joint.compute_mei(
        {"d": 6, "M": 57, "delta_fa": 0.05, "delta_miss": 0.05, "H": 4096, "r_bar": 0.5, "lam_tau": 0.0, "C0": 0.0}
    )["c_exact"]
    mei_65536 = joint.compute_mei(
        {"d": 6, "M": 57, "delta_fa": 0.05, "delta_miss": 0.05, "H": 65536, "r_bar": 0.5, "lam_tau": 0.0, "C0": 0.0}
    )["c_exact"]
    mde_checks = {
        "G05_v1.0_H4096": joint.check_partial_confounding_mde(1.0, mei_4096, H=4096),
        "G11a_v0.36_H4096": joint.check_partial_confounding_mde(0.36, mei_4096, H=4096),
        "G11a_v0.36_H65536_vs_MEI4096": joint.check_partial_confounding_mde(0.36, mei_4096, H=65536),
        "G11a_v0.36_H65536_vs_MEI65536": joint.check_partial_confounding_mde(0.36, mei_65536, H=65536),
        "G11b_v0.0_H4096": joint.check_partial_confounding_mde(0.0, mei_4096, H=4096),
        "G11b_v0.0_H65536": joint.check_partial_confounding_mde(0.0, mei_65536, H=65536),
    }

    # No-feedback twin comparison on the 256 issued G05 probes.
    twin_cmp = joint.compare_with_no_feedback_twin(
        events,
        rng_ids,
        feedbacks_for_twin,
        sweep_tick=sweep_tick,
        min_propensity=min_pi,
        require_fixed_pi=True,
        alpha=ALPHA,
    )

    # Outcome-dependent completion-order counterexample audit.
    rng_co = _rng_from_entry(by_id["J03-confirm-completion_audit"])
    n_co = 512
    co_a = rng_co.integers(0, 2, size=n_co, dtype=np.int64)
    co_y = (rng_co.random(n_co) < 0.5).astype(np.int64)
    co_issue = np.arange(n_co, dtype=np.int64)
    co_lag = np.where(co_y == 1, 1, rng_co.geometric(1.0 / 32.0, size=n_co))
    co_comp = co_issue + co_lag
    co_flag_biased = joint.flag_completion_order_dependence(co_issue, co_comp, co_y, chosen_arm=co_a)
    co_lag_ind = rng_co.geometric(1.0 / 8.0, size=n_co)
    co_flag_ind = joint.flag_completion_order_dependence(
        co_issue, co_issue + co_lag_ind, co_y, chosen_arm=co_a
    )

    return {
        "schema": "clipr-j03-action-log/1",
        "node": "J03",
        "version": "1.1.0.dev0",
        "research_only": True,
        "default_policy": f"{policies.DEFAULT}/{policies.DEFAULT_STYLE}",
        "conservative_defaults": {
            "fixed_pi": joint.FIXED_PI,
            "estimator": "D3_centered_ht_exact_binomial",
            "auxiliary_estimator": "hajek_snipw",
            "r_bar": 0.5,
            "mei_H4096": mei_4096,
            "mei_H65536": mei_65536,
            "value_rule": "R1_primary_R2_strict_lower_bound",
            "partial_confounding_rule": "mde_gt_mei_unidentified",
            "interim_mode": "worst_only",
        },
        "sample_events_head": sample_rows,
        "sample_events_head_count": len(sample_rows),
        "censoring_stats": c_stats,
        "worst_case_interim": worst_stats,
        "ipw_d3_resolved": ipw_res,
        "snipw_d3_resolved": snipw_res,
        "support_lower_tail_check": supp_res,
        "ope_censoring_interval": ope_iv,
        "prequential_cross_predict": {
            **{k: v for k, v in pq_base.items() if k != "blocks"},
            "blocks_count": len(pq_base["blocks"]),
            "blocks_head": pq_base["blocks"][:4],
            "planted_future_flip_cutoff": cutoff,
            "pre_cutoff_commitments_identical": pre_cutoff_same,
        },
        "cross_fitted_bayes_value_g05": r12_g05,
        "partial_confounding_mde_checks": mde_checks,
        "no_feedback_twin_comparison": twin_cmp,
        "completion_order_audit": {
            "outcome_dependent_biased": co_flag_biased,
            "independent_delay_control": co_flag_ind,
        },
        "seed_registry": reg,
        "seed_registry_check": seed_check,
    }


def _s1_null_mc_row(
    rng: np.random.Generator,
    gen_id: str,
    n: int,
    reps: int,
    *,
    is_null: bool,
    chunk: int = 10000,
) -> dict[str, Any]:
    _, hi, ch, xt, zc = _exact_walsh_tables()
    pc, pd, p_law = _world_tables(gen_id)
    d_vec = pc - pd
    n_f = n // 2
    n_h = n - n_f
    j_h = int(_exact_jstar_one_sided(n_h, ALPHA)[n_h])
    eps = 1e-9
    keys = [
        "S1two_exact",
        "S1two_hoeff",
        "S1res",
        "S1phi",
        "S1one",
        "S1res_untestable_sel",
        "S1phi_unident",
    ]
    cnt = dict.fromkeys(keys, 0)
    done = 0
    while done < reps:
        r = min(chunk, reps - done)
        idx = _random_relabel_indices(rng, r)
        p_row = p_law[idx]
        p_row = p_row / p_row.sum(axis=1, keepdims=True)
        r_two = (1.0 + d_vec[idx]) / 2.0
        n_f_tab = rng.multinomial(n_f, p_row)
        s_f_tab = rng.binomial(n_f_tab, r_two)
        n_h_tab = rng.multinomial(n_h, p_row)
        s_h_tab = rng.binomial(n_h_tab, r_two)
        g_f = (2 * s_f_tab - n_f_tab).astype(np.float64)
        g_h = (2 * s_h_tab - n_h_tab).astype(np.float64)
        rows = np.arange(r)

        # S1two (uncorrected characters)
        bh = g_f @ ch
        sel = np.argmax(np.abs(bh), axis=1)
        sgn = np.where(bh[rows, sel] >= 0.0, 1.0, -1.0)
        w2 = sgn * np.einsum("rx,rx->r", ch.T[sel], g_h)
        cnt["S1two_exact"] += int((np.rint((n_h + w2) / 2.0) >= j_h).sum())
        cnt["S1two_hoeff"] += int(((w2 > 0.0) & (w2 * w2 >= 2.0 * n_h * LN_INV_ALPHA)).sum())

        # S1res (conditional additive residualization, U1-C25)
        nf_fl = n_f_tab.astype(np.float64)
        nh_fl = n_h_tab.astype(np.float64)
        gram_f = np.einsum("rx,xi,xj->rij", nf_fl, zc, zc)
        bm_f = np.einsum("rx,xi,xs->ris", nf_fl, zc, ch)
        th_f = np.linalg.pinv(gram_f) @ bm_f
        num_f = (g_f @ ch) - np.einsum("ri,ris->rs", g_f @ zc, th_f)
        den_f = n_f - np.einsum("ris,ris->rs", th_f, bm_f)
        zf = np.where(den_f > eps, np.abs(num_f) / np.sqrt(np.clip(den_f, eps, None)), -1.0)
        sel_r = np.argmax(zf, axis=1)
        sr = np.where(num_f[rows, sel_r] >= 0.0, 1.0, -1.0)

        gram_h = np.einsum("rx,xi,xj->rij", nh_fl, zc, zc)
        bm_h = np.einsum("rx,xi,xs->ris", nh_fl, zc, ch)
        th_h = np.linalg.pinv(gram_h) @ bm_h
        num_h = (g_h @ ch) - np.einsum("ri,ris->rs", g_h @ zc, th_h)
        den_h = n_h - np.einsum("ris,ris->rs", th_h, bm_h)
        wr = sr * num_h[rows, sel_r]
        vr = den_h[rows, sel_r]
        cnt["S1res"] += int(((vr > eps) & (wr > 0.0) & (wr * wr >= 2.0 * vr * LN_INV_ALPHA)).sum())
        cnt["S1res_untestable_sel"] += int((vr <= eps).sum())

        # S1phi (discovery-standardized characters)
        mu = (nf_fl @ xt) / float(n_f)
        okb = np.abs(mu) < 1.0 - 1e-12
        sd = np.sqrt(np.clip(1.0 - mu * mu, 1e-300, None))
        zs = np.where(okb[:, None, :], (xt[None] - mu[:, None, :]) / sd[:, None, :], 0.0)
        best = np.full(r, -1.0)
        bs = np.ones(r)
        phi_sel = np.zeros((r, NCELL), dtype=np.float64)
        unid = np.zeros(r, dtype=bool)
        for mask in hi.tolist():
            bits = [i for i in range(D_BITS) if (mask >> i) & 1]
            valid = np.all(okb[:, bits], axis=1)
            unid |= ~valid
            phi = np.prod(zs[:, :, bits], axis=2)
            est = np.einsum("rx,rx->r", phi, g_f)
            val = np.where(valid, np.abs(est), -1.0)
            upd = val > best
            best = np.where(upd, val, best)
            bs = np.where(upd, np.where(est >= 0.0, 1.0, -1.0), bs)
            phi_sel = np.where(upd[:, None], phi, phi_sel)
        rng_w = 2.0 * np.abs(phi_sel).max(axis=1)
        wp = bs * np.einsum("rx,rx->r", phi_sel, g_h)
        cnt["S1phi"] += int(
            ((best >= 0.0) & (wp > 0.0) & (wp * wp >= rng_w * rng_w * n_h * LN_INV_ALPHA / 2.0)).sum()
        )
        cnt["S1phi_unident"] += int(unid.sum())

        # S1one negative control (single-arm readout)
        nf1 = rng.multinomial(n_f, p_row)
        sf1 = rng.binomial(nf1, pc[idx])
        nh1 = rng.multinomial(n_h, p_row)
        sh1 = rng.binomial(nh1, pc[idx])
        b1 = (2 * sf1 - nf1).astype(np.float64) @ ch
        s1 = np.argmax(np.abs(b1), axis=1)
        g1 = np.where(b1[rows, s1] >= 0.0, 1.0, -1.0)
        w1 = g1 * np.einsum("rx,rx->r", ch.T[s1], (2 * sh1 - nh1).astype(np.float64)) / 2.0
        cnt["S1one"] += int(((w1 > 0.0) & (2.0 * w1 * w1 / n_h >= LN_INV_ALPHA)).sum())
        done += r

    out: dict[str, Any] = {
        "gen": gen_id,
        "uniform_context": gen_id not in ("N4a", "G11b", "G11a"),
        "is_null": is_null,
        "n": n,
        "R": reps,
        "nH": n_h,
        "jstar_one_sided": j_h,
    }
    for k, v in cnt.items():
        cp95, cp95u = _clopper_pearson(v, reps)
        out[k] = {
            "count": v,
            "rate": round(v / reps, 6),
            "cp95": cp95,
            "cp95u": cp95u,
        }
    return out


def _delay_frozen_mc_row(
    rng: np.random.Generator,
    gen_id: str,
    n: int,
    reps: int,
    kind: str,
    mean0: float,
    sign: int,
    *,
    chunk: int = 1000,
) -> dict[str, Any]:
    """Compare ``avail``, ``complete``, and ``worst`` under outcome-dependent delay (U1-C29)."""
    pc, pd, _ = _world_tables(gen_id)
    u_bit, v_bit = _gen.U_, _gen.V_
    chi = np.asarray(
        [(1 if ((x >> u_bit) & 1) else -1) * (1 if ((x >> v_bit) & 1) else -1) for x in range(NCELL)],
        dtype=np.int64,
    )
    js = _exact_jstar_one_sided(n, ALPHA)
    rej = {"avail": 0, "complete": 0, "worst": 0}
    avail_frac_sum = 0.0
    done = 0
    while done < reps:
        r = min(chunk, reps - done)
        x = rng.integers(0, NCELL, size=(r, n), dtype=np.int64)
        a = rng.integers(0, 2, size=(r, n), dtype=np.int64)
        p = np.where(a == 1, pc[x], pd[x])
        y = (rng.random((r, n)) < p).astype(np.int64)
        term = sign * chi[x] * (2 * y - 1) * (2 * a - 1)
        d0 = rng.geometric(1.0 / mean0, size=(r, n))
        if kind == "y":
            slow = np.ones((r, n), dtype=bool)
        elif kind == "arm":
            slow = a == 1
        elif kind == "ctx":
            slow = ((x >> v_bit) & 1) == 0
        else:
            raise ContractError(f"unknown delay kind {kind!r}")
        avail = np.where((y == 1) | ~slow, True, (np.arange(1, n + 1)[None, :] + d0) <= n)
        avail_frac_sum += float(avail.mean()) * r
        na = avail.sum(axis=1)
        ka = ((term == 1) & avail).sum(axis=1)
        kc = (term == 1).sum(axis=1)
        rej["avail"] += int(((na > 0) & (ka >= js[na])).sum())
        rej["complete"] += int((kc >= js[n]).sum())
        rej["worst"] += int((ka >= js[n]).sum())
        done += r
    out: dict[str, Any] = {
        "gen": gen_id,
        "kind": kind,
        "n": n,
        "R": reps,
        "mean_delay_Y0_slow": mean0,
        "sign": sign,
        "mean_available_fraction": round(avail_frac_sum / reps, 6),
    }
    for k, v in rej.items():
        cp95, cp95u = _clopper_pearson(v, reps)
        out[k] = {"count": v, "rate": round(v / reps, 6), "cp95": cp95, "cp95u": cp95u}
    return out


def _pmf_plus(rs: list[float], k: int) -> np.ndarray:
    out = np.asarray([1.0], dtype=np.float64)
    for r in rs:
        b = np.asarray(
            [math.comb(k, i) * (r**i) * ((1.0 - r) ** (k - i)) for i in range(k + 1)],
            dtype=np.float64,
        )
        out = np.convolve(out, b)
    return out


def exact_r1_r2_same_sign_null(d_pair: tuple[float, float], k_a: int) -> dict[str, Any]:
    """Exact analytical R1 (``tau=0.5``), ``tau=0``, and R2 strict LB for 2-cell null (U1-C22)."""
    d1, d2 = float(d_pair[0]), float(d_pair[1])
    if not (d1 > 0.0 and d2 > 0.0):
        raise ContractError("same-sign null requires strictly positive D values")
    q_z = 1.0
    n_z_a = 2 * k_a
    # Two fine cells of equal weight 0.5 inside one coarse cell z.
    r1 = (1.0 + d1) / 2.0
    r2 = (1.0 + d2) / 2.0
    p1 = _pmf_plus([r1], k_a)
    p2 = _pmf_plus([r2], k_a)
    pz = np.convolve(p1, p2)
    j1 = np.arange(k_a + 1)
    s1 = 2 * j1 - k_a
    jz = np.arange(n_z_a + 1)
    sz = 2 * jz - n_z_a
    res: dict[str, Any] = {"d_pair": [d1, d2], "k_a": k_a, "n_z_a": n_z_a}
    r2_penalty = q_z / math.sqrt(math.e * n_z_a)
    res["r2_penalty"] = round(r2_penalty, 6)
    for label, tau in (("r1_tau_half", 0.5), ("tau_zero", 0.0)):
        h1 = np.where(s1 > 0, 1.0, np.where(s1 == 0, tau, 0.0))
        hz = np.where(sz > 0, 1.0, np.where(sz == 0, tau, 0.0))
        eg1 = float(np.sum(p1 * h1))
        eg2 = float(np.sum(p2 * h1))
        egz = float(np.sum(pz * hz))
        ev_cf = 0.5 * d1 * (eg1 - egz) + 0.5 * d2 * (eg2 - egz)
        res[label] = round(ev_cf, 6)
        if label == "r1_tau_half":
            res["r2_strict_lb"] = round(ev_cf - r2_penalty, 6)
            res["r1_positive_bias"] = bool(ev_cf > 0.0)
            res["r2_conservative"] = bool((ev_cf - r2_penalty) <= 0.0)
    return res


def _build_null_coverage(reg: dict[str, Any], seed_check: dict[str, Any]) -> dict[str, Any]:
    by_id = {e["id"]: e for e in reg["entries"]}
    rng_null = _rng_from_entry(by_id["J03-confirm-null_coverage"])
    rng_delay = _rng_from_entry(by_id["J03-confirm-delay_audit"])
    rng_pow = _rng_from_entry(by_id["J03-confirm-power_check"])

    null_specs = [
        ("G02a", 512, 40000),
        ("G02b", 512, 40000),
        ("G01", 512, 40000),
        ("G10a", 512, 40000),
        ("N2d", 512, 40000),
        ("N3", 512, 40000),
        ("N3c", 512, 40000),
        ("N4a", 512, 40000),
        ("G11b", 512, 40000),
    ]
    null_rows = [
        _s1_null_mc_row(rng_null, gid, n, reps, is_null=True)
        for gid, n, reps in null_specs
    ]
    delay_specs = [
        ("G01", 2048, 4000, "y", 64.0, 1),
        ("G01", 2048, 4000, "arm", 64.0, 1),
        ("G01", 2048, 4000, "ctx", 64.0, 1),
        ("N2d", 2048, 4000, "y", 64.0, 1),
        ("N2d", 2048, 4000, "arm", 64.0, 1),
        ("N2d", 2048, 4000, "ctx", 64.0, 1),
    ]
    delay_rows = [
        _delay_frozen_mc_row(rng_delay, gid, n, reps, kind, m0, sgn)
        for gid, n, reps, kind, m0, sgn in delay_specs
    ]
    power_rows = [
        _s1_null_mc_row(rng_pow, "G05", 512, 2000, is_null=False),
        _s1_null_mc_row(rng_pow, "G11a", 2560, 2000, is_null=False),
        _s1_null_mc_row(rng_pow, "G11a", 4096, 2000, is_null=False),
    ]

    # Exact U1-C22 checks on same-sign heterogeneous nulls (D=(2/5, 1/50) and N2d slice D=(1/4, 1/20)).
    u1c22_primary = [exact_r1_r2_same_sign_null((0.4, 0.02), k) for k in range(1, 7)]
    u1c22_n2d = [exact_r1_r2_same_sign_null((0.25, 0.05), k) for k in range(1, 7)]
    u1c22_large_k = exact_r1_r2_same_sign_null((0.4, 0.02), 512)

    uniform_nulls = [row for row in null_rows if row["uniform_context"]]
    max_s1two_exact_unif = max(row["S1two_exact"]["cp95u"] for row in uniform_nulls)
    max_s1two_hoeff_unif = max(row["S1two_hoeff"]["cp95u"] for row in uniform_nulls)
    max_s1res_all = max(row["S1res"]["cp95u"] for row in null_rows)
    max_s1phi_all = max(row["S1phi"]["cp95u"] for row in null_rows)
    max_delay_worst = max(row["worst"]["cp95u"] for row in delay_rows)
    max_delay_complete = max(row["complete"]["cp95u"] for row in delay_rows)
    all_r2_conservative = all(
        r["r2_conservative"] for r in (u1c22_primary + u1c22_n2d + [u1c22_large_k])
    )
    all_r1_positive_primary = all(r["r1_positive_bias"] for r in u1c22_primary)

    doq32 = {
        "S1two_exact_uniform_max_cp95u": max_s1two_exact_unif,
        "S1two_exact_uniform_pass": bool(max_s1two_exact_unif <= 0.055),
        "S1two_hoeff_uniform_max_cp95u": max_s1two_hoeff_unif,
        "S1two_hoeff_uniform_pass": bool(max_s1two_hoeff_unif <= 0.050),
        "S1res_all_max_cp95u": max_s1res_all,
        "S1res_all_pass": bool(max_s1res_all <= 0.050),
        "S1phi_all_max_cp95u": max_s1phi_all,
        "S1phi_all_pass": bool(max_s1phi_all <= 0.050),
        "delay_worst_max_cp95u": max_delay_worst,
        "delay_worst_pass": bool(max_delay_worst <= 0.050),
        "delay_complete_max_cp95u": max_delay_complete,
        "r1_primary_all_positive_bias_u1c22": all_r1_positive_primary,
        "r2_strict_lb_all_nonpositive": all_r2_conservative,
    }
    return {
        "schema": "clipr-j03-null-coverage/1",
        "node": "J03",
        "version": "1.1.0.dev0",
        "research_only": True,
        "alpha": ALPHA,
        "null_rows": null_rows,
        "delay_censoring_rows": delay_rows,
        "power_sanity_rows": power_rows,
        "u1_c22_r1_r2_exact": {
            "primary_D_0.4_0.02_k1_to_6": u1c22_primary,
            "n2d_slice_D_0.25_0.05_k1_to_6": u1c22_n2d,
            "primary_D_0.4_0.02_k512": u1c22_large_k,
        },
        "pre_registered_checks": doq32,
        "seed_registry": reg,
        "seed_registry_check": seed_check,
    }


def _dump_json(path: Path, obj: dict[str, Any]) -> None:
    text = json.dumps(obj, indent=2, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def build_j03_evidence(
    out_dir: Path | str,
    *,
    j01_protocol_path: Path | str | None = None,
    j02_scaling_path: Path | str | None = None,
) -> dict[str, Any]:
    """Generate ``action_log.json`` and ``null_coverage.json`` deterministically."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    reg, seed_check = build_j03_seed_registry(
        j01_protocol_path=j01_protocol_path,
        j02_scaling_path=j02_scaling_path,
    )
    action_log = _build_action_log(reg, seed_check)
    null_cov = _build_null_coverage(reg, seed_check)
    al_path = dest / "action_log.json"
    nc_path = dest / "null_coverage.json"
    _dump_json(al_path, action_log)
    _dump_json(nc_path, null_cov)
    return {
        "action_log_path": str(al_path),
        "action_log_bytes": al_path.stat().st_size,
        "action_log_sha256": hashlib.sha256(al_path.read_bytes()).hexdigest(),
        "null_coverage_path": str(nc_path),
        "null_coverage_bytes": nc_path.stat().st_size,
        "null_coverage_sha256": hashlib.sha256(nc_path.read_bytes()).hexdigest(),
        "pre_registered_checks": null_cov["pre_registered_checks"],
    }


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Build J03 delayed-feedback evidence.")
    parser.add_argument("--build-evidence", required=True, help="Output directory")
    parser.add_argument("--j01-protocol", default=None, help="Path to J01 protocol.json")
    parser.add_argument("--j02-scaling", default=None, help="Path to J02 scaling.json")
    args = parser.parse_args()
    summary = build_j03_evidence(
        args.build_evidence,
        j01_protocol_path=args.j01_protocol,
        j02_scaling_path=args.j02_scaling,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    _cli()
