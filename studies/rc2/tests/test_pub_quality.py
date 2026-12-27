"""Verification tests for RC2 publication-quality supplemental study (E1-E4)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from studies.rc2 import pub_quality as pq

REPO = Path(__file__).resolve().parents[3]
OUT_PATH = REPO / "production/rc2/validation/D1/pub_quality.json"
LOCK_PATH = REPO / "production/rc2/validation/L1/lock.json"


def _load() -> dict:
    if not OUT_PATH.is_file():
        pytest.skip("pub_quality.json not yet generated")
    return json.loads(OUT_PATH.read_text(encoding="utf-8"))


def test_seed_disjointness_unit() -> None:
    info = pq.verify_seed_disjointness(LOCK_PATH)
    assert info["disjoint_verified"] is True
    assert info["out_of_block_count"] == 0
    assert info["l1_collision_count"] == 0
    assert info["prior_44m_collision_count"] == 0


def test_e3_monomial_counts_and_shapes() -> None:
    for d, expected in ((2, 5), (6, 126), (10, 715), (14, 2380)):
        idx4 = pq._degree4_indices(d)
        assert idx4.shape == (expected, 4)
        assert math.comb(d + 3, 4) == expected


def test_artifacts_core_invariants() -> None:
    data = _load()
    assert data["schema"] == "clipr-rc2-pub-quality/1"
    assert data["publication"] == "held_before_tag"
    assert data["default_promotion_allowed"] is False
    assert data["locked_defaults"] == {
        "policies_default": "direct",
        "default_style": "mlp",
        "quartz_cpu": "observe_only",
        "active_controller": False,
        "cpu_plus_gpu": False,
    }
    assert data["seed_disjointness"]["disjoint_verified"] is True
    assert OUT_PATH.stat().st_size < 1024 * 1024

    ex = data["experiments"]
    # E1
    e1 = ex["E1"]
    assert e1["n_seeds"] == 72
    assert len(e1["per_seed"]) == 72
    assert sum(1 for r in e1["per_seed"] if r["joint_false_identification"]) == e1["joint_false_id_count"]
    if e1["joint_false_id_count"] == 0:
        assert e1["joint_false_id_cp95"][1] < 0.05
        assert e1["joint_upper_bound_lt_005"] is True

    # E2
    e2 = ex["E2"]
    assert e2["n_seeds"] == 64
    assert e2["total_runs"] == 384
    assert e2["valid_meters"] == e2["total_runs"]
    assert len(e2["contrasts"]) == 10
    for c in e2["contrasts"]:
        assert math.isfinite(c["diff_mean"])
        lo, hi = c["ci95_sim_global"]
        assert lo <= c["diff_mean"] <= hi
    tost = e2["tost_equivalence"]
    assert tost["margin"] == 0.01
    assert tost["ci90_t"][0] <= tost["mean_diff"] <= tost["ci90_t"][1]

    # E3
    e3 = ex["E3"]
    assert e3["dims"] == [2, 6, 10, 14]
    for d in (2, 6, 10, 14):
        blk = e3["by_dim"][str(d)]
        assert blk["n_monomials_degree4"] == math.comb(d + 3, 4)
        assert blk["timing_gate"]["total_runs"] == 96
        for a in pq.E3_ARMS:
            vals = blk["per_seed_acc"][a]
            assert len(vals) == 24
            assert math.isclose(float(np.mean(vals)), blk["per_arm"][a]["acc_mean"], abs_tol=1e-5)

    # E4
    e4 = ex["E4"]
    assert e4["total_cells"] == 68
    assert e4["counts"] == {
        "desired_zero_null": 7,
        "structural_non_reconstructing": 31,
        "active_exposure": 30,
        "j2_cells": 28,
        "r5_cells": 40,
    }


def test_input_sha256_matches_disk() -> None:
    data = _load()
    for rel, expected_sha in data["input_sha256"].items():
        actual = hashlib.sha256((REPO / rel).read_bytes()).hexdigest()
        assert actual == expected_sha, rel


def test_public_safe_hygiene() -> None:
    bad = ("/ho" + "me/", "cosmo" + "_debian", "stats" + "claw", ".sa" + "ves", "gho" + "_", "cog" + "weave", "ct" + "xc", "phys" + "math", "sub" + "agent")
    user_tok = "cosmo" + "sapjw"
    for path in (Path(__file__).resolve(), REPO / "studies/rc2/pub_quality.py", OUT_PATH):
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        low = text.lower()
        for frag in bad:
            assert frag not in low, f"{frag!r} in {path.name}"
        cleaned = text.replace(user_tok + "-quantum/CLIPR_Net", "")
        assert user_tok not in cleaned.lower(), f"user token in {path.name}"
