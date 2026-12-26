"""G05 tests: matched 2x2 QUARTZ device factorial, counters, fail rule, and hygiene."""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from clipr_net import policies

ROOT = Path(__file__).resolve().parents[1]
STUDY_PATH = ROOT / "studies" / "games" / "quartz_2x2.py"
EVIDENCE_DIR = ROOT / "production" / "evidence" / "G05"
CSV_PATH = EVIDENCE_DIR / "four_way.csv"
PARITY_PATH = EVIDENCE_DIR / "parity.json"
MAX_EVIDENCE_BYTES = 500 * 1024

REQUIRED_ARMS = {
    "direct",
    "cpu_only",
    "gpu_only",
    "cpu_plus_gpu",
    "cpu_only_diag_active",
    "cpu_plus_gpu_diag_active",
}


def _load_study_module():
    spec = importlib.util.spec_from_file_location("clipr_study_quartz_2x2", STUDY_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bare_import_torch_free_and_defaults_unchanged():
    out = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import sys, clipr_net; import clipr_net.quartz_gpu, clipr_net.quartz_cpu; print('torch' in sys.modules)",
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        check=True,
    )
    assert out.stdout.strip() == "False", out.stderr
    assert policies.DEFAULT == "direct"
    assert policies.DEFAULT_STYLE == "mlp"


def test_helpers_deterministic_and_path_safe():
    mod = _load_study_module()
    ci = mod._paired_ci([0.5, -0.5, 0.5, 0.0, 1.0, -0.5], seed=26050901, n_boot=500)
    ci2 = mod._paired_ci([0.5, -0.5, 0.5, 0.0, 1.0, -0.5], seed=26050901, n_boot=500)
    assert ci == ci2
    assert ci["n"] == 6 and ci["boot_low"] <= ci["mean"] <= ci["boot_high"]
    assert mod._deterministic_seed_tag("gpu_only", "all_matched") == mod._deterministic_seed_tag(
        "gpu_only", "all_matched"
    )
    a = {"slot_records": [{"opponent": "x", "opening_idx": 0, "arm_color": 1, "score": 1.0}]}
    b = {"slot_records": [{"opponent": "x", "opening_idx": 0, "arm_color": 1, "score": 0.5}]}
    assert mod._slot_deltas(a, b, "all_matched") == [0.5]
    ta = {"move_trace": {"k1": {"move": 4, "rv": 0.1, "way": "gpu", "iters": 64}}}
    tb = {"move_trace": {"k1": {"move": 4, "rv": 0.25, "way": "gpu", "iters": 64}}}
    ag = mod._trace_agreement(ta, tb)
    assert ag["move_match_rate"] == 1.0 and ag["move_diffs"] == 0
    assert abs(ag["max_rv_diff"] - 0.15) < 1e-6


def test_no_pt_binaries_under_g05_evidence():
    assert not list(EVIDENCE_DIR.glob("*.pt"))
    assert not list((ROOT / "studies" / "games").glob("*.pt"))


@pytest.mark.skipif(not (CSV_PATH.is_file() and PARITY_PATH.is_file()), reason="G05 evidence not generated yet")
def test_evidence_schema_compactness_and_external_label():
    assert CSV_PATH.stat().st_size < MAX_EVIDENCE_BYTES
    assert PARITY_PATH.stat().st_size < MAX_EVIDENCE_BYTES
    parity = json.loads(PARITY_PATH.read_text(encoding="utf-8"))
    assert parity["schema"] == "clipr-g05-parity/1"
    assert parity["node"] == "G05"
    assert parity["defaults"] == {"policy": "direct", "style": "mlp"}
    assert parity["identity"]["binary_sha256"].startswith("09b2386a")
    assert parity["identity"]["native_plastic_ctm_used"] is False
    assert parity["identity"]["d8b_06_compliant"] is True
    assert parity["identity"]["deterministic_algorithms"] is True
    assert parity["identity"]["allow_tf32"] is False

    with CSV_PATH.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert rows
    arms_in_csv = {r["arm"] for r in rows}
    assert REQUIRED_ARMS <= arms_in_csv
    for r in rows:
        assert "plastic_ctm" not in r["observer_kind"]
        if r["arm"] == "quartz_gen2_ref":
            assert r["is_clipr_model"] == "false"
            assert r["role"] == "external_reference_baseline"
        else:
            assert r["is_clipr_model"] == "true"


@pytest.mark.skipif(not PARITY_PATH.is_file(), reason="G05 evidence not generated yet")
def test_live_counters_parity_and_g05_fail_rule():
    parity = json.loads(PARITY_PATH.read_text(encoding="utf-8"))
    arms = parity["arms"]
    assert REQUIRED_ARMS <= set(arms)

    # All arms satisfy matched protocol, legality, and non-plastic observer isolation.
    for name, a in arms.items():
        assert a["legal_move_rate"] == 1.0, name
        assert a["by_opponent"]["all_matched"]["games"] == parity["protocol"]["games_per_arm"], name
        assert a["by_opponent"]["seeded_uniform_legal"]["games"] == 32, name
        assert a["by_opponent"]["quartz_direct_opp"]["games"] == 32, name
        assert a["budget_us"] == 8000, name
        assert a["eval_sha_mismatches"] == 0, name
        assert "plastic_ctm" not in a["observer_kind"], name

    # Verify live execution counters distinguish real calls from zero/bypass paths.
    assert arms["direct"]["live_gpu_forwards"] == 0
    assert arms["direct"]["cpu_controller_calls"] == 0
    assert arms["direct"]["cpu_interventions"] == 0

    assert arms["cpu_only"]["live_gpu_forwards"] == 0
    assert arms["cpu_only"]["cpu_controller_calls"] > 0
    assert arms["cpu_only"]["cpu_interventions"] == 0

    assert arms["gpu_only"]["live_gpu_forwards"] > 0
    assert arms["gpu_only"]["live_forward_hook_calls"] == arms["gpu_only"]["live_gpu_forwards"]
    assert arms["gpu_only"]["live_gpu_forwards"] == (
        arms["gpu_only"]["arena_live_gpu_forwards"] + arms["gpu_only"]["tp_wall_live_gpu_forwards"]
    )
    assert arms["gpu_only"]["cpu_controller_calls"] == 0

    assert arms["cpu_plus_gpu"]["live_gpu_forwards"] > 0
    assert arms["cpu_plus_gpu"]["live_forward_hook_calls"] == arms["cpu_plus_gpu"]["live_gpu_forwards"]
    assert arms["cpu_plus_gpu"]["live_gpu_forwards"] == (
        arms["cpu_plus_gpu"]["arena_live_gpu_forwards"] + arms["cpu_plus_gpu"]["tp_wall_live_gpu_forwards"]
    )
    assert arms["cpu_plus_gpu"]["cpu_controller_calls"] > 0
    assert arms["cpu_plus_gpu"]["cpu_interventions"] == 0

    assert arms["cpu_plus_gpu_diag_active"]["live_gpu_forwards"] > 0
    assert arms["cpu_plus_gpu_diag_active"]["live_forward_hook_calls"] == (
        arms["cpu_plus_gpu_diag_active"]["live_gpu_forwards"]
    )
    assert arms["cpu_plus_gpu_diag_active"]["live_gpu_forwards"] == (
        arms["cpu_plus_gpu_diag_active"]["arena_live_gpu_forwards"]
        + arms["cpu_plus_gpu_diag_active"]["tp_wall_live_gpu_forwards"]
    )
    assert arms["cpu_plus_gpu_diag_active"]["cpu_controller_calls"] > 0

    # External reference baseline is never counted as a CLIPR model.
    ext_meta = parity["model_versions"]["external_quartz_gen2_ref"]
    assert ext_meta["is_clipr_model"] is False
    assert ext_meta["role"] == "external_reference_baseline"
    if "quartz_gen2_ref" in arms:
        assert arms["quartz_gen2_ref"]["is_clipr_model"] is False
        assert arms["quartz_gen2_ref"]["role"] == "external_reference_baseline"
        assert arms["quartz_gen2_ref"]["live_gpu_forwards"] is None

    # Cross-node model versions and cleanup invariants.
    assert parity["model_versions"]["clipr_g03_gpu"]["matches_g03_sha256"] is True
    assert parity["model_versions"]["clipr_g04_cpu"]["matches_g04_sha256"] is True
    assert parity["g05_fail_rule"]["active_controller_default_allowed"] is False
    assert parity["g05_fail_rule"]["keep_unverified_paths_off"] is True
    assert parity["cleanup_check"]["passed"] is True
    assert parity["cleanup_check"]["sock_path_under_108"] is True
    assert parity["cleanup_check"]["leaked_sockets"] == 0


def test_g05_public_safe_hygiene():
    banned_sub = (
        "/ho" + "me",
        "cosmos" + "apjw",
        "cosmo_" + "debian",
        "stats" + "claw",
        ".sa" + "ves",
        "gh" + "o_",
        "DA" + "G-",
        "w" + "f_",
    )
    banned_words = (
        "sub" + "agent",
        "ag" + "ent",
        "work" + "flow",
        "sw" + "arm",
        "bui" + "lder",
        "scri" + "ber",
        "to" + "ken",
    )
    targets = [STUDY_PATH]
    if CSV_PATH.is_file():
        targets.append(CSV_PATH)
    if PARITY_PATH.is_file():
        targets.append(PARITY_PATH)
    for path in targets:
        text = path.read_text(encoding="utf-8")
        for s in banned_sub:
            assert s not in text, (path.name, s)
        for w in banned_words:
            assert re.search(rf"\b{re.escape(w)}\b", text, flags=re.IGNORECASE) is None, (path.name, w)
