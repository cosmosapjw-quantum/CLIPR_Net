"""Unit and evidence verification tests for J05 equal-compute and equal-wall-time benchmarks."""

from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path

import pytest
import torch

from clipr_net import policies
from studies.joint import bench as j05

REPO_ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_DIR = REPO_ROOT / "production" / "evidence" / "J05"

EXPECTED_15_ARMS = {
    "direct_mlp",
    "direct_reinvest_steps",
    "direct_reinvest_earlystop",
    "cheap_proxy",
    "best_unary",
    "fixed_threshold",
    "random_same_contexts",
    "random_same_unique_keys",
    "always_reconstruct",
    "fresh",
    "reuse",
    "cross_fitted_predictor",
    "guard",
    "joint_discovery",
    "joint_discovery_reentry",
}

EXPECTED_19_PHASES = (
    "encoding",
    "candidate_construction",
    "relation_screening",
    "graph_construction",
    "routing",
    "attention",
    "interaction",
    "reconstruction",
    "cross_fitting",
    "training_backward",
    "memory_maintenance",
    "revalidation",
    "switching",
    "controller",
    "cpu_gpu_transfer",
    "kernel_launch",
    "synchronization",
    "deadline_overrun",
    "fallback",
)


def test_default_policy_untouched():
    assert policies.DEFAULT == "direct"
    assert policies.DEFAULT_STYLE == "mlp"


def test_all_15_arms_and_19_phases_registered():
    assert len(j05.ARM_NAMES) == 15
    assert set(j05.ARM_NAMES) == EXPECTED_15_ARMS
    assert len(j05.PHASE_NAMES) == 19
    assert tuple(j05.PHASE_NAMES) == EXPECTED_19_PHASES
    assert len({p["phase"] for p in j05.PHASE_META}) == 19


def test_phase_ledger_nested_exclusive_no_double_count():
    ledger = j05.PhaseLedger(device="cpu")
    w0 = time.perf_counter_ns()
    c0 = time.thread_time_ns()
    with ledger.phase("controller"):
        acc = 0
        for i in range(5000):
            acc += i
        with ledger.phase("routing"):
            for i in range(8000):
                acc += i * 2
            with ledger.phase("interaction"):
                for i in range(8000):
                    acc += i * 3
    outer_w = time.perf_counter_ns() - w0
    outer_c = time.thread_time_ns() - c0
    assert acc > 0
    res = ledger.finalize(outer_w, outer_c)
    assert set(res["phases"].keys()) == set(EXPECTED_19_PHASES)
    assert all(
        v["wall_ms"] >= 0.0 and v["cpu_ms"] >= 0.0 and v["gpu_event_ms"] == 0.0
        for v in res["phases"].values()
    )
    assert res["sum_excl_wall_ms"] <= res["outer_wall_ms"] + 1e-6
    assert res["sum_excl_cpu_ms"] <= res["outer_cpu_ms"] + 1e-6
    assert sum(v["wall_ms"] for v in res["phases"].values()) <= res["outer_wall_ms"] + 1e-6
    assert sum(v["cpu_ms"] for v in res["phases"].values()) <= res["outer_cpu_ms"] + 1e-6
    assert res["phases"]["controller"]["calls"] == 1
    assert res["phases"]["routing"]["calls"] == 1
    assert res["phases"]["interaction"]["calls"] == 1


def test_j05_seed_registry_disjoint_from_prior_nodes():
    reg = j05.build_j05_seed_registry()
    priors = tuple(
        REPO_ROOT / "production" / "evidence" / p
        for p in (
            "J01/protocol.json",
            "J02/scaling.json",
            "J03/null_coverage.json",
            "J04/transitions.json",
        )
    )
    audit = j05.verify_j05_seeds_disjoint(reg, prior_json_paths=priors)
    assert audit["ok"] is True
    assert audit["root_overlap"] == 0
    assert audit["entropy_overlap"] == 0
    assert audit["excluded_seed_collision"] == 0
    assert audit["n_entries"] == audit["n_distinct_pools"]


def test_single_cpu_runs_for_all_arms_and_a6_a7_distinct():
    # Compact CPU smoke across all 15 arms on a fixed J05 theory seed.
    results = {}
    for arm in j05.ARM_NAMES:
        res = j05.run_arm_stream(
            arm, 11053001, "mixed", knob=6, blocks=6, device="cpu", instrumented=True
        )
        tm = res["timing"]
        assert set(tm["phases"].keys()) == set(EXPECTED_19_PHASES)
        assert all(
            v["wall_ms"] >= 0.0 and v["cpu_ms"] >= 0.0 and v["gpu_event_ms"] >= 0.0
            for v in tm["phases"].values()
        )
        assert tm["sum_excl_wall_ms"] <= tm["outer_wall_ms"] + 1e-6
        assert tm["sum_excl_cpu_ms"] <= tm["outer_cpu_ms"] + 1e-6
        assert res["ordinary_paid_while_withdrawn"] == 0
        assert res["fallbacks"] == 0
        results[arm] = res

    a6 = results["random_same_contexts"]
    a7 = results["random_same_unique_keys"]
    assert a6["gate_requested_contexts"] == a7["gate_requested_contexts"]
    assert a6["gate_unique_keys"] == a7["gate_unique_keys"]
    # Both paid_calls and exposed_contexts are explicitly tracked and distinct in design.
    assert "paid_calls" in a6 and "exposed_contexts" in a6
    assert "paid_calls" in a7 and "exposed_contexts" in a7
    assert a6["paid_calls"] != a7["paid_calls"] or a6["exposed_contexts"] != a7["exposed_contexts"]


def test_evidence_artifacts_schema_invariants_and_size():
    budget_csv = EVIDENCE_DIR / "budget.csv"
    trace_json = EVIDENCE_DIR / "trace.json"
    cal_json = EVIDENCE_DIR / "calibration.json"
    assert budget_csv.is_file() and trace_json.is_file() and cal_json.is_file()

    total_bytes = budget_csv.stat().st_size + trace_json.stat().st_size + cal_json.stat().st_size
    assert total_bytes < 3 * 1024 * 1024

    with budget_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert rows
    fieldnames = set(rows[0].keys())
    for prefix in ("wall", "cpu", "gpu"):
        for phase in EXPECTED_19_PHASES:
            assert f"{prefix}_{phase}_ms" in fieldnames

    experiments = {r["experiment"] for r in rows}
    assert {"cpu_equal_compute", "cpu_equal_wall_time"} <= experiments
    for exp in experiments:
        arms_in_exp = {r["arm"] for r in rows if r["experiment"] == exp}
        assert arms_in_exp == EXPECTED_15_ARMS

    for r in rows:
        ow = float(r["outer_wall_ms"])
        oc = float(r["outer_cpu_ms"])
        og = float(r["outer_gpu_event_ms"])
        sw = float(r["sum_excl_wall_ms"])
        sc = float(r["sum_excl_cpu_ms"])
        sg = float(r["sum_excl_gpu_event_ms"])
        assert ow >= 0.0 and oc >= 0.0 and og >= 0.0
        assert sw <= ow + 1e-3
        assert sc <= oc + 1e-3
        assert sg <= og + 1e-3
        assert int(r["ordinary_paid_while_withdrawn"]) == 0
        assert int(r["fallbacks"]) == 0
        wall_sum = sum(float(r[f"wall_{p}_ms"]) for p in EXPECTED_19_PHASES)
        cpu_sum = sum(float(r[f"cpu_{p}_ms"]) for p in EXPECTED_19_PHASES)
        gpu_sum = sum(float(r[f"gpu_{p}_ms"]) for p in EXPECTED_19_PHASES)
        assert all(float(r[f"{pref}_{p}_ms"]) >= 0.0 for pref in ("wall", "cpu", "gpu") for p in EXPECTED_19_PHASES)
        assert wall_sum <= ow + 1e-3
        assert cpu_sum <= oc + 1e-3
        assert gpu_sum <= og + 1e-3

    trace = json.loads(trace_json.read_text(encoding="utf-8"))
    assert trace["node"] == "J05"
    assert trace["default_policy"] == "direct/mlp"
    assert trace["ledgers"] == ["cpu_ms", "gpu_event_ms", "wall_ms"]
    assert trace["ledgers_never_summed"] is True
    assert len(trace["arms"]) == 15
    assert [p["phase"] for p in trace["phases"]] == list(EXPECTED_19_PHASES)
    audit = trace["accounting_audit"]
    assert audit["all_19_phases_present"] is True
    assert audit["all_nonnegative"] is True
    assert audit["zero_double_counting_wall"] is True
    assert audit["zero_double_counting_cpu"] is True
    assert audit["zero_double_counting_gpu"] is True
    assert audit["ordinary_paid_while_withdrawn_total"] == 0

    a67 = trace["a6_vs_a7"]["cpu_equal_compute"]
    assert a67["n_seeds"] >= 1
    assert a67["paid_calls_diverge"] is True
    assert a67["exposed_contexts_diverge"] is True
    assert a67["total_a6_paid_calls"] != a67["total_a7_paid_calls"]

    cal = json.loads(cal_json.read_text(encoding="utf-8"))
    assert cal["node"] == "J05"
    eq = cal["equal_compute_calibration"]
    unmatched = eq["unmatched_arms_cost_curve_only"]
    assert eq["efficiency_verdict_allowed"] == (len(unmatched) == 0)
    for arm, info in eq["confirm_vector_match"].items():
        if not info["matched_cpu"]:
            assert info["reporting_mode"] == "cost_curve_only"
            assert arm in unmatched
        else:
            assert info["reporting_mode"] == "matched"
            assert info["within_5pct_med"] is True
            assert info["within_10pct_q90"] is True
    assert cal["equal_wall_time"]["shared_deadline_ms"] > 0.0
    assert set(cal["equal_wall_time"]["summary"].keys()) == EXPECTED_15_ARMS
    assert cal["disjoint_seed_audit"]["ok"] is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_event_meter_calibration_and_no_double_count():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    res = j05.run_arm_stream(
        "joint_discovery_reentry",
        11053001,
        "mixed",
        knob=6,
        blocks=3,
        device="cuda:0",
        instrumented=True,
    )
    tm = res["timing"]
    assert set(tm["phases"].keys()) == set(EXPECTED_19_PHASES)
    assert tm["outer_gpu_event_ms"] > 0.0
    assert tm["sum_excl_gpu_event_ms"] <= tm["outer_gpu_event_ms"] + 1e-6
    assert tm["sum_excl_wall_ms"] <= tm["outer_wall_ms"] + 1e-3
    assert tm["sum_excl_cpu_ms"] <= tm["outer_cpu_ms"] + 1e-3
    assert all(
        v["wall_ms"] >= 0.0 and v["cpu_ms"] >= 0.0 and v["gpu_event_ms"] >= 0.0
        for v in tm["phases"].values()
    )
    bd = tm["cuda_breakdown"]
    assert bd["compute_gpu_ms"] >= 0.0
    assert bd["transfer_h2d_gpu_ms"] >= 0.0
    assert bd["transfer_d2h_gpu_ms"] >= 0.0
    assert bd["cpu_submit_ms"] >= 0.0
    assert bd["cpu_sync_spin_ms"] >= 0.0
    assert res["ordinary_paid_while_withdrawn"] == 0
    assert res["fallbacks"] == 0
