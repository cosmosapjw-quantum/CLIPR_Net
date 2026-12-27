"""Tests for RC2 J2 prospective weak-degree-of-freedom confirmation suite."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from clipr_net import policies
from clipr_net.decision import ARMS, BASE, CHARACTERS, CUBE, N
from clipr_net.world import D, T, X
from studies.rc2.budget_meter import REPO_ROOT, SECTION5_PHASES
from studies.rc2.joint_confirm import (
    ARMS_J2,
    BLOCKS,
    CUT,
    DEFAULT_JSONL_PATH,
    DEFAULT_SUMMARY_PATH,
    NODE_ID,
    PAIR_MASKS,
    PAIR_TRIPLE_MASKS,
    SCHEMA_VERSION,
    UNARY_MASKS,
    UNESTIMATED_ZERO_EXPOSURE,
    WORLDS,
    _derive_uint31,
    _freeze_exact_enum_small,
    _freeze_no_proposal,
    _freeze_random_bundle,
    _freeze_unary,
    _reconstruct_with_mode,
    clopper_pearson_95,
    holm_bonferroni,
    load_j2_lock,
    make_j2_world,
    run_one,
)

_FORBIDDEN_PARTS = (
    "/" + "home",
    "cosmo" + "sapjw",
    "cosmo" + "_debian",
    "stats" + "claw",
    r"\." + "saves",
    "gho" + "_",
    r"\b" + "tok" + "en" + r"\b",
    "DA" + "G-",
    "w" + "f_",
    r"\b" + "age" + "nt" + r"\b",
    r"\b" + "work" + "flow" + r"\b",
)
HYGIENE_RE = re.compile("(" + "|".join(_FORBIDDEN_PARTS) + ")")


def _hygiene_hits(text: str) -> list[str]:
    cleaned = text.replace("cosmosapjw-quantum/CLIPR_Net", "REPO_PUBLIC_REF")
    return HYGIENE_RE.findall(cleaned)


def test_j2_lock_disjointness_and_derived_seeds():
    info = load_j2_lock()
    lo, hi = info["reserved_range"]
    all_seeds = []
    for w in WORLDS:
        seeds = info["pools"][w]
        assert len(seeds) == 32
        assert all(lo <= s <= hi for s in seeds)
        all_seeds.extend(seeds)
    assert len(all_seeds) == 128
    assert len(set(all_seeds)) == 128
    assert info["bootstrap_resamples"] == 4000
    assert info["delta_min_acc"] == 0.01

    for w in WORLDS:
        s = info["pools"][w][0]
        for b in range(BLOCKS):
            d_mlp = _derive_uint31("mlp", w, s, b)
            d_bun = _derive_uint31("bundle", w, s, b)
            assert not (44_000_000 <= d_mlp <= 44_999_999)
            assert not (44_000_000 <= d_bun <= 44_999_999)
            assert d_mlp != d_bun


def test_world_structures_and_zero_unary_marginals():
    p_null, c_null = make_j2_world(44041001, "null", blocks=9)
    assert p_null.shape == (1, ARMS + 1, N) and c_null == []
    assert np.all(p_null[0, 0] == BASE)
    assert np.all(p_null[0, 1:] == 0.50)

    p_xor, c_xor = make_j2_world(44042001, "complementary_xor", blocks=9)
    assert p_xor.shape == (1, ARMS + 1, N) and c_xor == []
    for a in range(1, ARMS + 1):
        assert abs(float(p_xor[0, a].mean()) - 0.50) < 1e-7
        # Zero order-1 marginal for every single bit (float32 X rounding tol).
        for bit in range(6):
            pos = ((CUBE >> bit) & 1) == 1
            assert abs(float(p_xor[0, a, pos].mean()) - 0.50) < 1e-7
    # Complementary pair guarantees max non-default arm beats BASE on every context.
    assert np.all(p_xor[0, 1:].max(axis=0) > BASE)

    p_rev, c_rev = make_j2_world(44043001, "sign_reversal", blocks=9)
    assert p_rev.shape == (2, ARMS + 1, N) and c_rev == [3 * T]
    assert np.allclose(p_rev[1, 1:], 1.0 - p_rev[0, 1:])

    p_rec, c_rec = make_j2_world(44044001, "disappear_reenter", blocks=9)
    assert p_rec.shape == (3, ARMS + 1, N) and c_rec == [3 * T, 6 * T]
    assert np.all(p_rec[1, 1:] == 0.50)
    assert np.allclose(p_rec[2], p_rec[0])


def test_mask_enumeration_counts_and_ablation_isolation():
    assert len(UNARY_MASKS) == 6
    assert len(PAIR_MASKS) == 15
    assert len(PAIR_TRIPLE_MASKS) == 35

    rng = np.random.default_rng(7)
    x = rng.integers(N, size=(ARMS, 128))
    slots = np.sort(rng.permutation(T - D)[: ARMS * 128].reshape(ARMS, 128), axis=1)
    # Construct pure 3-way parity signal on arm 0 (mask = 0b000111 = 7).
    y = np.zeros((ARMS, 128), dtype=np.int64)
    y[0] = (CHARACTERS[7 - 1, x[0]] > 0).astype(np.int64)
    y[1:] = (rng.random((ARMS - 1, 128)) < 0.5).astype(np.int64)

    fam_u, chk_u = _freeze_unary(x, y, slots, ())
    fam_b, chk_b = _freeze_random_bundle(x, y, slots, 123, ())
    fam_e, chk_e = _freeze_exact_enum_small(x, y, slots, ())
    fam_np, chk_np = _freeze_no_proposal(x, y, slots, 123, ())

    assert chk_u == ARMS * 6
    assert chk_b == ARMS * 6
    assert chk_e == ARMS * 35
    assert chk_np == 0
    assert all(p.mask.bit_count() == 1 for p in fam_u)
    assert all(p.mask.bit_count() == 2 for p in fam_b)
    assert all(p.mask.bit_count() == 2 for p in fam_np)
    # Exact full pair+triple enum should recover the exact triple mask on arm 0.
    arm0 = [p for p in fam_e if p.arm == 0]
    assert len(arm0) == 1 and arm0[0].mask == 7 and arm0[0].sign == 1

    # Confirm attention vs unweighted mean differ numerically on within-group varying scores.
    scores = np.full((ARMS, N), 0.4, dtype=np.float64)
    scores[0, CUBE] = 0.5 + 0.3 * (X[:, 5] > 0)
    passed = arm0
    ch_att, pr_att, paid_att, attn_calls = _reconstruct_with_mode(scores, tuple(passed), use_attention=True)
    ch_no, pr_no, paid_no, attn_calls_no = _reconstruct_with_mode(scores, tuple(passed), use_attention=False)
    assert paid_att == paid_no > 0
    assert attn_calls > 0 and attn_calls_no == 0
    assert not np.allclose(pr_att, pr_no)


def test_prefix_suffix_independence_and_zero_exposure_contract():
    # Flipping y on suffix slots >= CUT must NOT alter prefix proposal family.
    rng = np.random.default_rng(19)
    x = rng.integers(N, size=(ARMS, 128))
    slots = np.sort(rng.permutation(T - D)[: ARMS * 128].reshape(ARMS, 128), axis=1)
    y1 = rng.integers(2, size=(ARMS, 128))
    y2 = y1.copy()
    y2[slots >= CUT] = 1 - y2[slots >= CUT]
    assert _freeze_random_bundle(x, y1, slots, 99, ()) == _freeze_random_bundle(x, y2, slots, 99, ())
    assert _freeze_exact_enum_small(x, y1, slots, ()) == _freeze_exact_enum_small(x, y2, slots, ())
    assert _freeze_unary(x, y1, slots, ()) == _freeze_unary(x, y2, slots, ())

    # Direct reinvest has paid == 0 -> strictly unestimated_zero_exposure.
    rb = run_one("null", 44041001, "random_bundle_joint", blocks=3, steps=2)
    target_ns = rb.pop("_block_work_ns")
    dr = run_one("null", 44041001, "direct_reinvest", blocks=3, steps=2, target_block_work_ns=target_ns)
    assert rb["prefix_digest_sha256"] == dr["prefix_digest_sha256"]
    assert dr["paid"] == 0
    assert dr["activated_reconstruction_effect"] == UNESTIMATED_ZERO_EXPOSURE
    assert dr["meter"]["status"] == "valid"
    assert rb["meter"]["status"] == "valid"
    assert dr["meter"]["missing_phases"] == []
    assert rb["meter"]["missing_phases"] == []


def test_holm_and_clopper_pearson_identities():
    adj = holm_bonferroni([0.04, 0.01, 0.03])
    assert adj == [0.06, 0.03, 0.06]
    lo0, hi0 = clopper_pearson_95(0, 32)
    assert lo0 == 0.0 and 0.09 < hi0 < 0.12
    assert math.isfinite(lo0) and math.isfinite(hi0)


def test_runtime_defaults_unchanged():
    assert policies.DEFAULT == "direct"


def test_evidence_artifacts_schema_and_hygiene():
    assert DEFAULT_JSONL_PATH.is_file(), "run python -B -m studies.rc2.joint_confirm first"
    assert DEFAULT_SUMMARY_PATH.is_file()
    raw_jsonl = DEFAULT_JSONL_PATH.read_bytes()
    assert 0 < len(raw_jsonl) < 5 * 1024 * 1024
    text_jsonl = raw_jsonl.decode("utf-8")
    text_summary = DEFAULT_SUMMARY_PATH.read_text(encoding="utf-8")
    assert _hygiene_hits(text_jsonl) == []
    assert _hygiene_hits(text_summary) == []

    lines = [json.loads(ln) for ln in text_jsonl.splitlines() if ln.strip()]
    assert lines[0]["record_type"] == "metadata"
    assert lines[-1]["record_type"] == "summary_pointer"
    runs = [r for r in lines if r["record_type"] == "run"]
    assert len(runs) == 4 * 32 * 7

    summary = json.loads(text_summary)
    assert summary["schema"] == SCHEMA_VERSION
    assert summary["node"] == NODE_ID
    assert summary["default_promotion_allowed"] is False
    assert summary["prefix_match_verified"] is True
    assert summary["total_runs"] == 4 * 32 * 7
    assert summary["all_meters_valid"] is True
    assert summary["environment"]["cuda_available"] is False or summary["gpu_idle_gate"]["cuda_visible_devices"] == ""
    assert summary["environment"]["runtime_defaults"] == {
        "policies_default": "direct",
        "default_style": "mlp",
        "quartz_cpu_mode": "observe_only",
        "quartz_active": False,
        "quartz_cpu_plus_gpu": False,
    }
    assert set(summary["per_world_arm"].keys()) == set(WORLDS)
    for w in WORLDS:
        assert set(summary["per_world_arm"][w].keys()) == set(ARMS_J2)
        for arm in ARMS_J2:
            cell = summary["per_world_arm"][w][arm]
            assert cell["n_seeds"] == 32
            assert cell["meter_all_valid"] is True
            if cell["total_paid"] == 0:
                assert cell["activated_reconstruction_effect"] == UNESTIMATED_ZERO_EXPOSURE

    # Verify per-run zero-exposure contract and exact prefix match across all 7 arms.
    by_ws: dict[tuple[str, int], set[str]] = {}
    for r in runs:
        assert r["meter"]["phase_count_seen"] == len(SECTION5_PHASES)
        assert r["meter"]["missing_phases"] == []
        assert r["meter"]["detection_flags"]["fake_wait"] is False
        assert r["meter"]["detection_flags"]["missing_phase"] is False
        if r["paid"] == 0:
            assert r["activated_reconstruction_effect"] == UNESTIMATED_ZERO_EXPOSURE
        by_ws.setdefault((r["world"], r["seed"]), set()).add(r["prefix_digest_sha256"])
    assert len(by_ws) == 4 * 32
    assert all(len(d) == 1 for d in by_ws.values())

    # Check source files themselves are clean of forbidden strings.
    for rel in ("studies/rc2/joint_confirm.py", "studies/rc2/tests/test_j2_confirm.py"):
        assert _hygiene_hits((REPO_ROOT / rel).read_text(encoding="utf-8")) == []
