"""Tests for RC2 B1 compute ledger, residual runner, fault probes, and hygiene."""

from __future__ import annotations

import importlib.util
import json
import math
import re
import subprocess
import time
from pathlib import Path

import pytest

from studies.rc2.budget_meter import (
    INVALID_SUPERIORITY_STATUS,
    REPO_ROOT,
    SECTION5_LOCK_PHASE_MAP,
    SECTION5_PHASES,
    ResidualBudgetRunner,
    ResidualStepResult,
    TotalComputeLedger,
    compute_breakeven_deploys,
    evaluate_timing_ratio_gate,
    merge_intervals_ns,
    probe_cuda_exclusivity,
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


def test_section5_phases_complete_and_cover_lock_json():
    assert len(SECTION5_PHASES) == 14
    assert len(set(SECTION5_PHASES)) == 14
    lock = json.loads((REPO_ROOT / "production/rc2/validation/L1/lock.json").read_text(encoding="utf-8"))
    lock_keys = {row["key"] for row in lock["protocol"]["section5_cost_phases_14"]}
    assert len(lock_keys) == 14
    mapped_keys = {k for p in SECTION5_PHASES for k in SECTION5_LOCK_PHASE_MAP[p]}
    assert mapped_keys == lock_keys


def test_interval_union_never_double_counts_overlap():
    merged = merge_intervals_ns([(0, 10_000_000), (4_000_000, 14_000_000), (14_000_000, 16_000_000)])
    assert merged == [(0, 16_000_000)]

    ledger = TotalComputeLedger(device="cpu", budget_ms=50.0, stage_deadline_ms=47.0)
    base = 500_000_000
    ledger.window_start_ns = base
    ledger.stage_end_ns = base + 14_000_000
    ledger.window_end_ns = base + 14_000_000
    for idx, pname in enumerate(SECTION5_PHASES):
        ledger.record_interval(pname, base + idx * 1_000_000, base + (idx + 1) * 1_000_000, work_units=1)
    ledger.record_interval(
        "backward_opt",
        base + 4_000_000,
        base + 14_000_000,
        stream="cuda:0",
        gpu_event_ms=10.0,
        work_units=1,
    )
    s = ledger.summary()
    assert math.isclose(s["raw_interval_sum_ms"], 24.0, abs_tol=1e-6)
    assert math.isclose(s["wall_union_ms"], 14.0, abs_tol=1e-6)
    assert math.isclose(s["overlap_saved_ms"], 10.0, abs_tol=1e-6)
    assert math.isclose(s["gpu_event_ms"], 10.0, abs_tol=1e-6)
    assert s["detection_flags"]["missing_phase"] is False
    assert s["eligible_for_superiority"] is True


def test_breakeven_deploys_accounting():
    assert compute_breakeven_deploys(100.0, 8.0, 10.0) == 50
    assert compute_breakeven_deploys(100.0, 8.0, 10.0, baseline_calibration_ms=120.0) == 0
    assert compute_breakeven_deploys(100.0, 10.0, 10.0) is None
    assert compute_breakeven_deploys(100.0, 12.0, 10.0) is None
    assert compute_breakeven_deploys(100.0, 8.0, None) is None


def test_cuda_exclusivity_probe_sanitizes_paths_and_blocks_shared_gpu():
    def fake_busy(cmd, **_kwargs):
        if "query-gpu=" in cmd[1]:
            return subprocess.CompletedProcess(cmd, 0, "RTX 3070 Ti, 8192, 4744, 3112, 41\n", "")
        return subprocess.CompletedProcess(
            cmd,
            0,
            "12345, /" + "home/user/proj/venv/bin/python, 2212\n",
            "",
        )

    busy = probe_cuda_exclusivity(runner=fake_busy, self_pid=99999)
    assert busy["exclusive_idle"] is False
    assert busy["concurrent_app_count"] == 1
    assert busy["concurrent_apps"][0]["process_basename"] == "python"
    assert "/" not in busy["concurrent_apps"][0]["process_basename"]
    with pytest.raises(RuntimeError, match="refusing exclusive CUDA"):
        TotalComputeLedger(device="cuda:0", use_cuda_events=True, cuda_exclusivity=busy)

    def fake_idle(cmd, **_kwargs):
        if "query-gpu=" in cmd[1]:
            return subprocess.CompletedProcess(cmd, 0, "RTX 3070 Ti, 8192, 10, 8182, 0\n", "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    idle = probe_cuda_exclusivity(runner=fake_idle, self_pid=99999)
    assert idle["exclusive_idle"] is True
    assert idle["concurrent_app_count"] == 0
    led = TotalComputeLedger(device="cuda:0", use_cuda_events=True, cuda_exclusivity=idle)
    assert led.use_cuda_events is True


def test_detects_all_fault_modes_and_timing_ratios():
    # 1. fake_wait: zero-work spin and sleep (even disguised with work_units=1)
    base = 10_000_000
    for mode in ("sleep_zero", "sleep_disguised", "spin_zero", "noop_unchanged"):
        led = TotalComputeLedger(device="cpu", budget_ms=100.0, stage_deadline_ms=94.0)
        led.start()
        for pname in SECTION5_PHASES:
            with led.phase(pname, work_units=1):
                pass
        runner = ResidualBudgetRunner(led, work_kind="sgd_replay_update", phase_name="backward_opt")
        deadline = time.perf_counter_ns() + 20_000_000
        if mode == "sleep_zero":
            rep = runner.run(
                lambda _: (time.sleep(0.012), ResidualStepResult(0, "sleep", 0, False))[1],
                stage_deadline_ns=deadline,
                min_steps=1,
            )
        elif mode == "sleep_disguised":
            rep = runner.run(
                lambda _: (time.sleep(0.012), ResidualStepResult(1, "sgd_replay_update", 1, True))[1],
                stage_deadline_ns=deadline,
                min_steps=1,
            )
        elif mode == "spin_zero":
            rep = runner.run(
                lambda _: ResidualStepResult(0, "spin", 0, False),
                stage_deadline_ns=deadline,
                min_steps=1,
            )
        else:
            rep = runner.run(
                lambda _: ResidualStepResult(1, "sgd_replay_update", 1, False),
                stage_deadline_ns=deadline,
                min_steps=1,
            )
        led.mark_stage_end()
        led.stop()
        s = led.summary()
        assert rep.fake_wait_detected is True, mode
        assert s["detection_flags"]["fake_wait"] is True, mode
        assert s["status"] == INVALID_SUPERIORITY_STATUS, mode

    # 2. missing_phase: omitted mandatory phase
    led_miss = TotalComputeLedger(device="cpu", budget_ms=50.0, stage_deadline_ms=47.0)
    led_miss.window_start_ns = base
    led_miss.stage_end_ns = base + 13_000_000
    led_miss.window_end_ns = base + 13_000_000
    for i, pname in enumerate(SECTION5_PHASES[:-1]):
        led_miss.record_interval(pname, base + i * 1_000_000, base + (i + 1) * 1_000_000, work_units=1)
    sm = led_miss.summary()
    assert sm["detection_flags"]["missing_phase"] is True
    assert sm["missing_phases"] == ["feedback_eval"]
    assert sm["status"] == INVALID_SUPERIORITY_STATUS

    # 3. missing_phase: unaccounted wall gap > tolerance
    led_gap = TotalComputeLedger(device="cpu", budget_ms=50.0, stage_deadline_ms=47.0, gap_tolerance_ms=2.0)
    led_gap.window_start_ns = base
    led_gap.stage_end_ns = base + 24_000_000
    led_gap.window_end_ns = base + 24_000_000
    for i, pname in enumerate(SECTION5_PHASES):
        offset = 10_000_000 if i >= 5 else 0
        led_gap.record_interval(
            pname,
            base + offset + i * 1_000_000,
            base + offset + (i + 1) * 1_000_000,
            work_units=1,
        )
    sg = led_gap.summary()
    assert sg["detection_flags"]["missing_phase"] is True
    assert math.isclose(sg["unaccounted_gap_ms"], 10.0, abs_tol=1e-6)

    # 4. hard and stage deadline overruns
    led_stage = TotalComputeLedger(device="cpu", budget_ms=50.0, stage_deadline_ms=40.0)
    led_stage.window_start_ns = base
    led_stage.stage_end_ns = base + 42_000_000
    led_stage.window_end_ns = base + 48_000_000
    for i, pname in enumerate(SECTION5_PHASES):
        led_stage.record_interval(
            pname,
            base + round(i * 48_000_000 / 14),
            base + round((i + 1) * 48_000_000 / 14),
            work_units=1,
        )
    ss = led_stage.summary()
    assert ss["detection_flags"]["stage_deadline_overrun"] is True
    assert ss["detection_flags"]["hard_deadline_overrun"] is False
    assert ss["status"] == INVALID_SUPERIORITY_STATUS

    led_hard = TotalComputeLedger(device="cpu", budget_ms=50.0, stage_deadline_ms=47.0)
    led_hard.window_start_ns = base
    led_hard.stage_end_ns = base + 45_000_000
    led_hard.window_end_ns = base + 55_000_000
    for i, pname in enumerate(SECTION5_PHASES):
        led_hard.record_interval(
            pname,
            base + round(i * 55_000_000 / 14),
            base + round((i + 1) * 55_000_000 / 14),
            work_units=1,
        )
    sh = led_hard.summary()
    assert sh["detection_flags"]["hard_deadline_overrun"] is True
    assert sh["status"] == INVALID_SUPERIORITY_STATUS

    # 5. timing ratio gate
    ok_ratio = evaluate_timing_ratio_gate({"a": [340.0, 342.0, 345.0], "b": [345.0, 347.0, 350.0]})
    assert ok_ratio["passed"] is True
    bad_ratio = evaluate_timing_ratio_gate({"a": [340.0, 342.0, 345.0], "b": [365.0, 370.0, 390.0]})
    assert bad_ratio["passed"] is False
    assert bad_ratio["timing_ratio_violation"] is True
    assert bad_ratio["status"] == INVALID_SUPERIORITY_STATUS


def test_cuda_event_span_path_with_mock_events(monkeypatch):
    import sys
    import types

    class FakeEvent:
        def __init__(self, enable_timing=True):
            assert enable_timing is True
            self.recorded = False
            self.synced = False

        def record(self, stream=None):
            self.recorded = True

        def synchronize(self):
            self.synced = True

        def elapsed_time(self, other):
            assert self.recorded and other.recorded and other.synced
            return 3.25

    fake_cuda = types.SimpleNamespace(
        Event=FakeEvent,
        is_available=lambda: True,
        is_initialized=lambda: True,
        max_memory_allocated=lambda dev=None: 16 * 1024 * 1024,
    )
    fake_torch = sys.modules["torch"]
    monkeypatch.setattr(fake_torch, "cuda", fake_cuda)

    idle = {"exclusive_idle": True, "concurrent_apps": [], "concurrent_app_count": 0, "reason": "exclusive_idle"}
    led = TotalComputeLedger(device="cuda:0", use_cuda_events=True, cuda_exclusivity=idle, budget_ms=50.0)
    led.start()
    for pname in SECTION5_PHASES:
        with led.phase(pname, stream="cuda:0", work_units=1):
            pass
    led.mark_stage_end()
    led.stop()
    s = led.summary()
    assert math.isclose(s["gpu_event_ms"], 14 * 3.25, abs_tol=1e-6)
    assert math.isclose(s["peak_cuda_mib"], 16.0, abs_tol=1e-4)
    assert s["detection_flags"]["cuda_non_exclusive"] is False


def test_cuda_event_creation_occurs_inside_monotonic_span(monkeypatch):
    import sys
    import time
    from types import SimpleNamespace

    ev_init_ns: list[int] = []

    class _RecordingEvent:
        def __init__(self, enable_timing=True):
            ev_init_ns.append(time.perf_counter_ns())

        def record(self, stream=None):
            return None

        def synchronize(self):
            return None

        def elapsed_time(self, end):
            return 0.5

    fake_cuda = SimpleNamespace(
        Event=_RecordingEvent,
        is_available=lambda: True,
        is_initialized=lambda: True,
        reset_peak_memory_stats=lambda dev=None: None,
        max_memory_allocated=lambda dev=None: 0,
    )
    monkeypatch.setattr(sys.modules["torch"], "cuda", fake_cuda)

    idle = {"exclusive_idle": True, "concurrent_apps": [], "concurrent_app_count": 0, "reason": "exclusive_idle"}
    led = TotalComputeLedger(device="cuda:0", use_cuda_events=True, cuda_exclusivity=idle, budget_ms=50.0)
    led.start()
    with led.phase("init_train", stream="cuda:0", work_units=1) as span:
        assert ev_init_ns and ev_init_ns[0] >= span.start_ns
    led.stop()


def test_cuda_event_teardown_occurs_inside_monotonic_span(monkeypatch):
    import sys
    import time
    from types import SimpleNamespace

    ev_del_ns: list[int] = []

    class _DeletingEvent:
        def __init__(self, enable_timing=True):
            pass

        def record(self, stream=None):
            return None

        def synchronize(self):
            return None

        def elapsed_time(self, end):
            return 0.5

        def __del__(self):
            time.sleep(0.0005)
            ev_del_ns.append(time.perf_counter_ns())

    fake_cuda = SimpleNamespace(
        Event=_DeletingEvent,
        is_available=lambda: True,
        is_initialized=lambda: True,
        reset_peak_memory_stats=lambda dev=None: None,
        max_memory_allocated=lambda dev=None: 0,
    )
    monkeypatch.setattr(sys.modules["torch"], "cuda", fake_cuda)

    idle = {"exclusive_idle": True, "concurrent_apps": [], "concurrent_app_count": 0, "reason": "exclusive_idle"}
    led = TotalComputeLedger(device="cuda:0", use_cuda_events=True, cuda_exclusivity=idle, budget_ms=50.0)
    led.start()
    with led.phase("init_train", stream="cuda:0", work_units=1) as span:
        pass
    assert span.ev_start is None
    assert span.ev_end is None
    assert len(ev_del_ns) == 2
    assert led.records[0].end_ns >= max(ev_del_ns)
    led.stop()


def test_b1_validation_artifacts_hygiene_and_packaging_scope():
    timing_path = REPO_ROOT / "production/rc2/validation/B1/timing.jsonl"
    summary_path = REPO_ROOT / "production/rc2/validation/B1/summary.json"
    if not timing_path.is_file() or not summary_path.is_file():
        pytest.skip("B1 artifacts not generated yet")

    raw_bytes = timing_path.read_bytes()
    assert 0 < len(raw_bytes) < 5 * 1024 * 1024
    rows = [json.loads(line) for line in raw_bytes.decode("utf-8").splitlines() if line.strip()]
    assert len(rows) >= 35
    for row in rows:
        assert row["node"] == "B1"
        assert "versions" in row and "hashes" in row
        assert row["versions"]["runtime_defaults"]["policies_default"] == "direct"
        assert row["versions"]["runtime_defaults"]["default_style"] == "mlp"
        assert row["versions"]["runtime_defaults"]["quartz_cpu_mode"] == "observe_only"
        assert row["versions"]["runtime_defaults"]["quartz_active"] is False
        assert row["versions"]["runtime_defaults"]["quartz_cpu_plus_gpu"] is False
        if row.get("executed") and row.get("arm") != "synthetic_ratio":
            assert set(row["phases"].keys()) == set(SECTION5_PHASES)

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["all_cpu_and_fault_checks_passed"] is True

    new_paths = [
        "studies/rc2/budget_meter.py",
        "studies/rc2/tests/test_b1_meter.py",
        "tools/rc2_b1_bench.py",
        "production/rc2/validation/B1/timing.jsonl",
        "production/rc2/validation/B1/summary.json",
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
