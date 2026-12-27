"""Tests for RC2 L1 pre-evaluation lock protocol and artifact."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from studies.rc2 import LOCK_RELPATH
from studies.rc2.lock_protocol import (
    HISTORICAL_QUARTZ_SHA256,
    MAIN_BLOCK_RANGE,
    Q1_BOOTSTRAP_SEED,
    REPO_ROOT,
    V1_CONFIRM_RANGE,
    audit_seed_disjointness,
    build_lock,
    build_seed_pools,
    canonical_json_bytes,
    extract_prior_seeds,
    verify_lock,
)

LOCK_FILE = REPO_ROOT / LOCK_RELPATH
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


def test_lock_artifact_exists_compact_and_byte_deterministic():
    assert LOCK_FILE.is_file()
    raw = LOCK_FILE.read_bytes()
    assert 0 < len(raw) < 5 * 1024 * 1024
    regen_a = canonical_json_bytes(build_lock(REPO_ROOT))
    regen_b = canonical_json_bytes(build_lock(REPO_ROOT))
    assert regen_a == regen_b
    assert raw == regen_a
    lock = json.loads(raw.decode("utf-8"))
    assert verify_lock(lock, REPO_ROOT)["ok"] is True


def test_seed_pools_disjoint_from_all_prior_and_v1_confirm():
    prior_seeds, summary = extract_prior_seeds(REPO_ROOT)
    assert summary["total_unique_prior_seeds"] >= 500
    assert summary["prior_seeds_in_main_block_44010000_44089999"] == []
    assert summary["prior_seed_equals_q1_bootstrap_44009999"] is False
    for s in range(V1_CONFIRM_RANGE[0], V1_CONFIRM_RANGE[1] + 1):
        assert s not in range(MAIN_BLOCK_RANGE[0], MAIN_BLOCK_RANGE[1] + 1)
    pools = build_seed_pools()
    assert pools["Q1"]["bootstrap_seed"] == Q1_BOOTSTRAP_SEED
    audit = audit_seed_disjointness(pools, prior_seeds)
    assert audit["prior_collision_count"] == 0
    assert audit["offset_collision_count"] == 0
    assert audit["v1_collision_count"] == 0
    assert audit["main_block_prior_collision_count"] == 0


def test_seed_collision_rejected():
    prior_seeds, _ = extract_prior_seeds(REPO_ROOT)
    pools = build_seed_pools()
    pools["R3"]["train_seeds"][0] = 9001
    with pytest.raises(ValueError):
        audit_seed_disjointness(pools, prior_seeds)

    pools2 = build_seed_pools()
    pools2["R5"]["cluster_seeds"][0] = pools2["R3"]["train_seeds"][0]
    with pytest.raises(ValueError):
        audit_seed_disjointness(pools2, prior_seeds)


def test_pilot_sd_and_power_independent_recount():
    lock = json.loads(LOCK_FILE.read_text(encoding="utf-8"))
    budget = json.loads((REPO_ROOT / "production/rc2/pilots/budget.json").read_text(encoding="utf-8"))
    groups = defaultdict(dict)
    for row in budget["rows"]:
        groups[(float(row["overlap"]), bool(row["null"]), int(row["seed"]))][row["model"]] = row

    focus = lock["pilot_variance_and_power"]["primary_focus_roles_contrasts"]
    for overlap in (0.0, 0.7):
        seeds = sorted(k[2] for k in groups if k[:2] == (overlap, False))
        for other in ("direct", "quadratic"):
            diffs = np.array(
                [groups[(overlap, False, s)]["roles"]["accuracy"] - groups[(overlap, False, s)][other]["accuracy"] for s in seeds],
                dtype=np.float64,
            )
            entry = focus[f"overlap_{overlap}_roles_minus_{other}"]
            assert math.isclose(entry["paired_mean"], float(diffs.mean()), abs_tol=1e-7)
            assert math.isclose(entry["paired_sd"], float(diffs.std(ddof=1)), abs_tol=1e-7)
            z_a = float(stats.norm.ppf(0.975))
            z_b = float(stats.norm.ppf(0.90))
            expected_nz = math.ceil(((z_a + z_b) * float(diffs.std(ddof=1)) / 0.01) ** 2)
            assert entry["n_req_z_alpha005_pow090"] == expected_nz
            assert entry["n_req_t_alpha005_pow090"] >= expected_nz


def test_quartz_hash_disclosure_honest():
    lock = json.loads(LOCK_FILE.read_text(encoding="utf-8"))
    qbin = lock["environment"]["quartz_bin"]
    assert qbin["historical_pilot_sha256"] == HISTORICAL_QUARTZ_SHA256
    assert qbin["matches_historical_pilot"] == (qbin["sha256"] == HISTORICAL_QUARTZ_SHA256)
    assert qbin["drift_detected"] == (not qbin["matches_historical_pilot"])


@pytest.mark.parametrize(
    "tamper",
    ["budget", "phase_missing", "early_stop", "r4_tol", "default_policy", "input_hash", "q1_boot"],
)
def test_verify_lock_rejects_tampering(tamper):
    lock = copy.deepcopy(json.loads(LOCK_FILE.read_text(encoding="utf-8")))
    if tamper == "budget":
        lock["protocol"]["budgets_ms"]["short_budget_ms"] = 300.0
    elif tamper == "phase_missing":
        lock["protocol"]["section5_cost_phases_14"].pop()
    elif tamper == "early_stop":
        lock["protocol"]["multiplicity"]["optional_early_stopping"] = True
    elif tamper == "r4_tol":
        lock["protocol"]["r4_identifiability_thresholds"]["quad_equiv_tol_max"] = 1e-6
    elif tamper == "default_policy":
        lock["environment"]["runtime_defaults"]["policies_default"] = "roles"
    elif tamper == "input_hash":
        lock["input_sha256"]["production/rc2/plan.json"] = "0" * 64
    else:
        lock["seed_pools"]["Q1"]["bootstrap_seed"] = 44009998
    with pytest.raises(ValueError):
        verify_lock(lock, REPO_ROOT)


def test_public_hygiene_and_outside_release_sources():
    new_paths = [
        "studies/rc2/__init__.py",
        "studies/rc2/lock_protocol.py",
        "studies/rc2/tests/test_l1_lock.py",
        LOCK_RELPATH,
    ]
    spec = importlib.util.spec_from_file_location("build_release", REPO_ROOT / "tools/build_release.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    assert tool.sources(new_paths) == set()

    for rel in new_paths:
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        cleaned = text.replace("cosmo" + "sapjw-quantum/CLIPR_Net", "")
        hits = HYGIENE_RE.findall(cleaned)
        assert hits == [], f"hygiene hit in {rel}: {hits}"
