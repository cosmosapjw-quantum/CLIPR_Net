"""Regression and unit tests for R03-cost (D5-01..08, D8a-01/02/06, D8b-04, D8c-01..09)."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import signal
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from clipr_net import cost, locked, reuse
from clipr_net.board import BoardConfig, RelationalBoard
from clipr_net.cost import NULL, Meter, peak_memory, percentile
from clipr_net.games import MNK
from clipr_net.search import NetEvaluator

REPO = Path(__file__).resolve().parents[1]
STUDY = REPO / "studies" / "production"


def _load_study(name: str):
    if not STUDY.is_dir():
        pytest.skip("needs the source checkout")
    path = STUDY / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_r03_study_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class _BadItem:
    shape = ()

    def item(self):
        raise TypeError("cannot convert")


class _BadShape:
    @property
    def shape(self):
        return 42  # non-iterable -> TypeError


# ---- C1: Meter.phase rows validation ----

@pytest.mark.parametrize("bad_rows", [
    -1,
    2.5,
    3.0,
    True,
    False,
    "3",
    None,
    float("nan"),
    float("inf"),
    np.bool_(True),
    np.bool_(False),
    np.array(True),
    np.array([2]),
    np.array([[2]]),
    np.float64(3.0),
    np.array(3.0),
    np.array([2], dtype=np.int64),
    torch.tensor(True),
    torch.tensor(False),
    torch.tensor([2]),
    torch.tensor([[2]]),
    torch.tensor(2.0),
    _BadItem(),
    _BadShape(),
])
def test_c1_meter_phase_rejects_invalid_rows(bad_rows):
    meter = Meter()
    with pytest.raises(ValueError):
        meter.phase("work", rows=bad_rows)


@pytest.mark.parametrize("good_rows, expected", [
    (0, 0),
    (5, 5),
    (np.int64(4), 4),
    (np.int32(7), 7),
    (np.array(6, dtype=np.int64), 6),
    (torch.tensor(2, dtype=torch.int64), 2),
    (torch.tensor(3, dtype=torch.int32), 3),
])
def test_c1_meter_phase_accepts_integral_counts_as_python_int(good_rows, expected):
    meter = Meter()
    with meter.phase("work", rows=good_rows) as span:
        assert type(span.rows) is int and span.rows == expected
    assert type(meter.rows["work"]) is int and meter.rows["work"] == expected


def test_c1_meter_sync_name_rejected_before_rows_and_null_unvalidated():
    meter = Meter()
    with pytest.raises(ValueError, match="sync"):
        meter.phase("sync", rows="bad")
    with NULL.phase("anything", rows=-5):
        pass
    with NULL.phase("sync", rows=True):
        pass


# ---- C2: deadline validation ----

@pytest.mark.parametrize("bad_deadline", [
    True,
    False,
    "1",
    np.bool_(True),
    torch.tensor(1.0),
    float("nan"),
    float("inf"),
    float("-inf"),
    -1,
    -0.001,
    [],
])
def test_c2_deadline_rejects_invalid_values(bad_deadline):
    with pytest.raises(ValueError):
        Meter(deadline_ms=bad_deadline)
    meter = Meter()
    with pytest.raises(ValueError):
        meter.summary(deadline_ms=bad_deadline)


@pytest.mark.parametrize("good_deadline", [None, 0, 0.0, 2, 2.5, np.float64(1.5)])
def test_c2_deadline_accepts_valid_values(good_deadline):
    meter = Meter(deadline_ms=good_deadline)
    with meter.phase("work"):
        pass
    rec = meter.summary()["work"]
    if good_deadline is None:
        assert "deadline_ms" not in rec
    else:
        assert rec["deadline_ms"] == good_deadline


def test_c2_summary_none_keeps_constructor_deadline():
    meter = Meter(deadline_ms=5.0)
    with meter.phase("work"):
        pass
    assert meter.summary(deadline_ms=None)["work"]["deadline_ms"] == 5.0


# ---- C3: percentile q validation ----

@pytest.mark.parametrize("bad_q", [
    0,
    -5,
    100.0001,
    150,
    float("nan"),
    float("inf"),
    float("-inf"),
    True,
    False,
    np.bool_(True),
    "50",
    None,
    torch.tensor(50.0),
])
def test_c3_percentile_rejects_out_of_domain_q(bad_q):
    with pytest.raises(ValueError):
        percentile([1, 2, 3], bad_q)
    with pytest.raises(ValueError):
        percentile([], bad_q)


def test_c3_percentile_preserves_valid_values():
    vals = list(range(1, 101))
    assert [percentile(vals, q) for q in (50, 95, 99, 100, 100.0)] == [50, 95, 99, 100, 100]
    assert percentile(vals, np.float64(50.0)) == 50
    assert math.isnan(percentile([], 50))


# ---- C4: docstrings ----

def test_c4_cost_docstrings_document_lifo_single_use_and_cuda_sync():
    mdoc = " ".join((Meter.__doc__ or "").lower().split())
    assert "last-in, first-out" in mdoc or "lifo" in mdoc
    assert "entered once" in mdoc or "used once" in mdoc
    assert "one thread" in mdoc
    assert "yield" in mdoc and "await" in mdoc
    assert "unsupported" in mdoc and "not detected" in mdoc
    assert "nonnegative integer" in mdoc

    mod_doc = " ".join((cost.__doc__ or "").lower().split())
    assert "cuda" in mod_doc
    assert "overrun" in mod_doc
    assert "synchronization that closes it" in mod_doc or "closing sync" in mod_doc


# ---- C5: audit.validate_streams ----

def _valid_meta_and_rows():
    meta = dict(
        seeds=[1, 2],
        kinds=["mixed"],
        styles=["mlp"],
        policies=["direct"],
        streams="all",
    )
    rows = [
        dict(seed=1, kind="mixed", style="mlp", policy="direct", extra=123),
        dict(seed=2, kind="mixed", style="mlp", policy="direct"),
    ]
    return meta, rows


@pytest.mark.parametrize("meta", [None, [], "bad", 123])
def test_c5_validate_streams_rejects_non_dict_meta(meta):
    audit = _load_study("audit")
    with pytest.raises(ValueError, match="malformed stream metadata"):
        audit.validate_streams(meta, [])


@pytest.mark.parametrize("field, bad_value", [
    ("kinds", None),
    ("kinds", "mixed"),
    ("kinds", {"mixed": 1}),
    ("kinds", ("mixed",)),
    ("kinds", [1]),
    ("kinds", [["mixed"]]),
    ("policies", None),
    ("policies", [["direct"]]),
    ("styles", None),
    ("styles", {"mlp": True}),
    ("styles", [None]),
])
def test_c5_validate_streams_rejects_malformed_meta_lists(field, bad_value):
    audit = _load_study("audit")
    meta, rows = _valid_meta_and_rows()
    meta[field] = bad_value
    with pytest.raises(ValueError, match="malformed stream metadata"):
        audit.validate_streams(meta, rows)


@pytest.mark.parametrize("missing", ["kinds", "policies", "styles"])
def test_c5_validate_streams_rejects_missing_meta_lists(missing):
    audit = _load_study("audit")
    meta, rows = _valid_meta_and_rows()
    del meta[missing]
    with pytest.raises(ValueError, match="malformed stream metadata"):
        audit.validate_streams(meta, rows)


@pytest.mark.parametrize("raw", [None, {}, "rows", 5])
def test_c5_validate_streams_rejects_non_sequence_raw(raw):
    audit = _load_study("audit")
    meta, _ = _valid_meta_and_rows()
    with pytest.raises(ValueError, match="malformed stream records"):
        audit.validate_streams(meta, raw)


@pytest.mark.parametrize("bad_rec", [
    None,
    [],
    "bad",
    dict(seed=1, style="mlp", policy="direct"),
    dict(seed=1, kind="mixed", policy="direct"),
    dict(seed=1, kind="mixed", style="mlp"),
    dict(kind="mixed", style="mlp", policy="direct"),
    dict(seed=1, kind=["mixed"], style="mlp", policy="direct"),
    dict(seed=1, kind="mixed", style=1, policy="direct"),
    dict(seed=1, kind="mixed", style="mlp", policy=None),
])
def test_c5_validate_streams_rejects_malformed_records(bad_rec):
    audit = _load_study("audit")
    meta, rows = _valid_meta_and_rows()
    rows[0] = bad_rec
    with pytest.raises(ValueError, match="malformed stream record"):
        audit.validate_streams(meta, rows)


def test_c5_validate_streams_accepts_tuple_raw_and_extra_keys():
    audit = _load_study("audit")
    meta, rows = _valid_meta_and_rows()
    assert audit.validate_streams(meta, tuple(rows)) is False


# ---- C6: locked.run_trial & reuse.trial ----

@pytest.mark.parametrize("kwargs", [
    dict(seed=True),
    dict(seed=False),
    dict(seed=np.int64(5)),
    dict(seed=9001.0),
    dict(seed=-1),
    dict(seed=None),
    dict(seed="1"),
    dict(steps=True),
    dict(steps=False),
    dict(steps=-1),
    dict(steps=1.0),
    dict(steps=np.int64(1)),
    dict(budget=True),
    dict(budget=False),
    dict(budget="1"),
    dict(budget=None),
    dict(budget=0),
    dict(budget=-5.0),
    dict(budget=-5.0, steps=1),
    dict(budget=float("nan")),
    dict(budget=float("inf")),
    dict(budget=float("-inf")),
])
def test_c6_locked_run_trial_rejects_before_clock_or_world(monkeypatch, kwargs):
    def fail(*_a, **_kw):
        raise AssertionError("side effect ran before validation")

    monkeypatch.setattr(locked, "clock", fail)
    monkeypatch.setattr(locked, "world", fail)
    params = dict(seed=1, kind="mixed", style="mlp", mode="direct", budget=1.0, steps=1)
    params.update(kwargs)
    with pytest.raises(ValueError, match="unsupported trial design"):
        locked.run_trial(**params)


@pytest.mark.parametrize("kwargs", [
    dict(seed=True),
    dict(seed=False),
    dict(seed=np.int64(5)),
    dict(seed=8311.0),
    dict(seed=-1),
    dict(seed=None),
    dict(steps=True),
    dict(steps=False),
    dict(steps=-1),
    dict(steps=1.0),
    dict(steps=np.int64(1)),
    dict(budget=True),
    dict(budget=False),
    dict(budget="1"),
    dict(budget=None),
    dict(budget=0),
    dict(budget=-1.0),
    dict(budget=3600.1),
    dict(budget=float("nan")),
    dict(budget=float("inf")),
])
def test_c6_reuse_trial_rejects_invalid_args(kwargs):
    params = dict(seed=1, kind="mixed", style="mlp", mode="direct", budget=1.0, steps=1)
    params.update(kwargs)
    with pytest.raises(ValueError, match="invalid trial"):
        reuse.trial(**params)


def test_c6_valid_minimal_trials_succeed():
    r1 = locked.run_trial(1, "mixed", "mlp", "direct", budget=1.0, steps=1)
    assert type(r1["seed"]) is int and r1["seed"] == 1 and r1["budget"] is None
    r2 = reuse.trial(1, "mixed", "mlp", "direct", budget=1.0, steps=1)
    assert type(r2["seed"]) is int and r2["seed"] == 1


# ---- C7: studies/production/run.py CLI validation ----

@pytest.mark.parametrize("cli_args", [
    ["fixed", "--seeds", "5", "4"],
    ["fixed", "--seeds", "-1", "0"],
    ["capped", "--seeds", "5", "4"],
    ["capped", "--seeds", "-1", "0"],
    ["fixed", "--seeds", "1", "1", "--steps", "0"],
    ["fixed", "--seeds", "1", "1", "--steps", "-2"],
])
def test_c7_run_py_rejects_invalid_cli_args_without_output(tmp_path, cli_args):
    if not STUDY.is_dir():
        pytest.skip("needs the source checkout")
    out = tmp_path / "out.xz"
    cmd = [sys.executable, str(STUDY / "run.py"), cli_args[0], str(out), *cli_args[1:]]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO / "src")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            env=env, start_new_session=True)
    try:
        proc.communicate(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        pytest.fail(f"run.py did not exit promptly for args {cli_args}")
    assert proc.returncode == 2
    assert not out.exists()
    assert not out.with_name(out.name + ".part").exists()


# ---- C8: strict eager device validation ----

@pytest.mark.parametrize("bad_device", [
    0,
    1,
    True,
    False,
    "CUDA:0",
    " cuda:0",
    "cuda:0 ",
    "cuda:0\n",
    "cpu\n",
    "mps",
    "bogus",
    "cuda_bogus",
    "cuda:bad",
    "cuda:-1",
    "cuda:",
    "cpu:0",
    "cuda:00",
    "cuda:99",
    torch.device("mps"),
    torch.device("cpu", 0),
])
def test_c8_strict_device_validation_rejects_invalid(bad_device):
    with pytest.raises(ValueError):
        Meter(bad_device)
    with pytest.raises(ValueError):
        peak_memory(bad_device)
    event_meter = getattr(cost, "EventMeter", None)
    calibrate = getattr(cost, "calibrate_overhead", None)
    assert event_meter is not None and calibrate is not None, "EventMeter / calibrate_overhead missing"
    with pytest.raises(ValueError):
        event_meter(bad_device)
    with pytest.raises(ValueError):
        calibrate(bad_device)


def test_c8_unavailable_bare_cuda_behavior(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    assert Meter("cuda").device == "cuda"
    with pytest.raises(RuntimeError):
        peak_memory("cuda")
    event_meter = getattr(cost, "EventMeter", None)
    calibrate = getattr(cost, "calibrate_overhead", None)
    assert event_meter is not None and calibrate is not None
    with pytest.raises(RuntimeError):
        event_meter("cuda")
    with pytest.raises(RuntimeError):
        calibrate("cuda")


def test_c8_cpu_device_warns_only_when_cuda_initialized(monkeypatch):
    event_meter = getattr(cost, "EventMeter", None)
    assert event_meter is not None
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    with pytest.warns(RuntimeWarning):
        Meter("cpu")
    with pytest.warns(RuntimeWarning):
        Meter(torch.device("cpu"))
    with pytest.warns(RuntimeWarning):
        event_meter("cpu")
    with pytest.warns(RuntimeWarning):
        event_meter(torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        Meter("cpu")
        event_meter("cpu")
    assert not any(issubclass(w.category, RuntimeWarning) for w in caught)


def test_c8_cost_module_does_not_import_torch_or_numpy():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO / "src")
    cost_path = str(REPO / "src" / "clipr_net" / "cost.py")
    code = (
        "import importlib.util, sys; "
        f"spec = importlib.util.spec_from_file_location('clipr_cost_only', {cost_path!r}); "
        "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); "
        "mod.Meter('cpu'); mod.EventMeter('cpu'); "
        "assert 'torch' not in sys.modules and 'numpy' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=15)
    assert proc.returncode == 0, proc.stderr


# ---- C9: EventMeter and calibrate_overhead ----

def test_c9_event_meter_cpu_contracts_and_validation():
    event_meter = getattr(cost, "EventMeter", None)
    calibrate = getattr(cost, "calibrate_overhead", None)
    assert event_meter is not None and calibrate is not None
    assert "EventMeter" in cost.__all__ and "calibrate_overhead" in cost.__all__

    with pytest.raises(ValueError):
        event_meter("cpu", keep=0)
    with pytest.raises(ValueError):
        event_meter("cpu", sync_top_level_entry=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        event_meter("cpu", deadline_ms=True)

    m = event_meter("cpu", keep=2, deadline_ms=0.0)
    with pytest.raises(ValueError):
        m.phase("sync")
    with pytest.raises(ValueError):
        m.phase("entry_sync")
    with pytest.raises(ValueError):
        m.phase("a", rows=True)
    with pytest.raises(ValueError):
        m.phase("a", kind="invalid")
    with pytest.raises(ValueError):
        m.phase("a", reset_peak=1)  # type: ignore[arg-type]

    # Single-use and LIFO checks
    sp = m.phase("outer")
    with sp:
        with pytest.raises(RuntimeError):
            m.reset()
        inner = m.phase("inner")
        inner.__enter__()
        with pytest.raises(RuntimeError):
            sp.__exit__(None, None, None)
        inner.__exit__(None, None, None)
    with pytest.raises(RuntimeError):
        with sp:
            pass

    # Bounded storage and post-hoc deadline
    for _ in range(5):
        with m.phase("work", rows=2, kind="compute"):
            with m.phase("sub", rows=1, kind="cpu"):
                pass
    s = m.summary()
    w = s["work"]
    assert w["calls"] == 5 and w["retained"] == 2 and w["truncated"] is True and w["rows"] == 10
    assert w["wall_over"] == w["over"] == 5 and w["gpu_over"] == 0
    assert s["work"]["excl_wall_ms"] == s["work"]["exclusive_wall_ms"]
    assert s["work"]["cpu_ms"] == pytest.approx(s["work"]["cpu_submit_ms"] + s["work"]["cpu_sync_ms"])
    assert s["work"]["exclusive_cpu_ms"] == pytest.approx(s["work"]["excl_cpu_submit_ms"] + s["work"]["cpu_sync_ms"])
    post = m.summary(deadline_ms=1.0)["work"]
    assert post["over"] is None and post["wall_over"] is None and post["gpu_over"] is None

    totals = m.equal_compute_totals()
    for key in ("compute_gpu_ms", "transfer_h2d_gpu_ms", "transfer_d2h_gpu_ms",
                "cpu_submit_ms", "cpu_sync_spin_ms", "sync_entry_ms", "sync_exit_ms",
                "total_excl_wall_ms"):
        assert key in totals
    assert totals["compute_gpu_ms"] == 0.0 and totals["cpu_sync_spin_ms"] == 0.0

    # Drop-in meter= for RelationalBoard
    net = RelationalBoard(BoardConfig(1, 2, 3, 4, hidden=8))
    x = torch.randn(4, 1, 2, 3)
    bm = event_meter("cpu")
    net(x, meter=bm)
    assert "trunk" in bm.summary()

    cal = calibrate("cpu", reps=3, warm=1)
    assert cal == dict(sync_empty_ms=0.0, event_pair_record_ms=0.0, event_pair_sync_ms=0.0, tiny_launch_ms=0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_c9_event_meter_cuda_streams_events_and_peak():
    event_meter = getattr(cost, "EventMeter", None)
    calibrate = getattr(cost, "calibrate_overhead", None)
    assert event_meter is not None and calibrate is not None

    dev = torch.device("cuda", torch.cuda.current_device())
    s0 = torch.cuda.Stream(device=dev)
    s1 = torch.cuda.Stream(device=dev)
    other_idx = 0 if dev.index != 0 else 1

    m = event_meter(dev, keep=50, sync_top_level_entry=True)
    if torch.cuda.device_count() == 1:
        with pytest.raises(ValueError):
            m.phase("bad", stream=SimpleNamespace(device=torch.device("cuda", other_idx)))

    with m.phase("outer", rows=4, kind="compute", stream=s0, reset_peak=True):
        with m.phase("cpu_work", rows=2, kind="cpu", stream=s0):
            _ = sum(range(1000))
        with m.phase("side", rows=4, kind="compute", stream=s1):
            a = torch.randn(512, 512, device=dev)
            b = torch.randn(512, 512, device=dev)
            _ = a @ b
        c = torch.randn(256, 256, device=dev)
        _ = c @ c

    s = m.summary()
    assert "entry_sync" in s and s["entry_sync"]["kind"] == "overhead"
    assert s["cpu_work"]["gpu_event_ms"] == 0.0 and s["cpu_work"]["excl_gpu_event_ms"] == 0.0
    assert s["outer"]["gpu_event_ms"] > 0.0
    assert s["side"]["gpu_event_ms"] > 0.0
    assert s["outer"]["max_peak_delta_bytes"] > 0
    assert s["outer"]["sync_exit_ms"] >= 0.0 and s["outer"]["cpu_sync_ms"] >= 0.0
    assert s["side"]["overlap_ms"] == 0.0

    totals = m.equal_compute_totals()
    assert totals["sync_entry_ms"] == pytest.approx(s["entry_sync"]["wall_ms"])
    assert totals["cpu_sync_spin_ms"] >= s["entry_sync"]["cpu_sync_ms"]

    cal = calibrate(dev, reps=10, warm=2)
    assert all(k in cal and cal[k] >= 0.0 for k in (
        "sync_empty_ms", "event_pair_record_ms", "event_pair_sync_ms", "tiny_launch_ms"
    ))


def test_c9_equal_compute_totals_excludes_entry_sync_cpu():
    m = cost.EventMeter("cpu", keep=50)
    # Simulate prior unmetered entry drain recorded before outer.t_wall0.
    m._add_entry_sync(2_500_000, 1_000_000)
    with m.phase("outer", rows=3, kind="compute"):
        with m.phase("inner_a", rows=1, kind="cpu"):
            _ = sum(range(100))
        with m.phase("inner_b", rows=2, kind="compute"):
            _ = sum(range(200))
    s = m.summary()
    totals = m.equal_compute_totals()
    assert s["entry_sync"]["wall_ms"] == pytest.approx(2.5)
    assert totals["sync_entry_ms"] == pytest.approx(2.5)
    assert totals["cpu_sync_spin_ms"] == pytest.approx(1.0)
    assert totals["total_excl_wall_ms"] <= s["outer"]["wall_ms"]
    assert totals["total_excl_wall_ms"] == s["outer"]["wall_ms"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_c9_equal_compute_totals_excl_entry_sync_cuda():
    dev = torch.device("cuda", torch.cuda.current_device())
    s0 = torch.cuda.Stream(device=dev)
    a = torch.randn(512, 512, device=dev)
    b = torch.randn(512, 512, device=dev)

    # Queue prior unmetered work on s0 before top-level entry with sync enabled.
    with torch.cuda.stream(s0):
        for _ in range(4):
            _ = a @ b
    m_on = cost.EventMeter(dev, keep=50, sync_top_level_entry=True)
    with m_on.phase("outer", rows=2, kind="compute", stream=s0):
        with m_on.phase("inner_cpu", rows=1, kind="cpu", stream=s0):
            _ = sum(range(200))
        with m_on.phase("inner_gpu", rows=1, kind="compute", stream=s0):
            _ = a @ b
    s_on = m_on.summary()
    t_on = m_on.equal_compute_totals()
    assert s_on["entry_sync"]["wall_ms"] > 0.0
    assert t_on["sync_entry_ms"] == pytest.approx(s_on["entry_sync"]["wall_ms"])
    assert t_on["cpu_sync_spin_ms"] >= s_on["entry_sync"]["cpu_sync_ms"]
    assert t_on["total_excl_wall_ms"] <= s_on["outer"]["wall_ms"]
    assert t_on["total_excl_wall_ms"] == s_on["outer"]["wall_ms"]

    # With sync_top_level_entry=False, no entry_sync row is emitted.
    m_off = cost.EventMeter(dev, keep=50, sync_top_level_entry=False)
    with m_off.phase("outer", rows=2, kind="compute", stream=s0):
        with m_off.phase("inner_gpu", rows=1, kind="compute", stream=s0):
            _ = a @ b
    s_off = m_off.summary()
    t_off = m_off.equal_compute_totals()
    assert "entry_sync" not in s_off
    assert t_off["sync_entry_ms"] == 0.0
    assert t_off["total_excl_wall_ms"] <= s_off["outer"]["wall_ms"]
    assert t_off["total_excl_wall_ms"] == s_off["outer"]["wall_ms"]


# ---- C10: studies/production/cost.py ----

def test_c10_production_cost_cpu_schema_and_memo(tmp_path):
    pcost = _load_study("cost")
    assert hasattr(pcost, "measure_memo"), "measure_memo helper missing"
    samples, cpu_ms = pcost.timed(lambda: None, reps=3, warm=1, device=torch.device("cpu"))
    assert len(samples) == 3 and cpu_ms >= 0.0
    samples2, det = pcost.timed(lambda: None, reps=3, warm=1, device=torch.device("cpu"), details=True)
    assert len(samples2) == 3
    for k in ("cpu_ms_mean", "cpu_submit_ms_mean", "cpu_sync_ms_mean", "sync_exit_ms_mean", "gpu_event_ms_mean"):
        assert k in det

    out = tmp_path / "cost_cpu.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO / "src")
    proc = subprocess.run(
        [sys.executable, str(STUDY / "cost.py"), str(out), "--device", "cpu", "--reps", "2", "--warm", "1", "--batches", "4"],
        capture_output=True, text=True, env=env, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(out.read_text())
    assert data["meta"]["schema_version"] == 2
    assert data["meta"]["latency_stat"] == "p50_ms"
    assert "overhead_calibration" in data["meta"]
    lookups = [r for r in data["rows"] if r["mode"] == "memo" and r["phase"] == "lookup_only"]
    assert {r["select"] for r in lookups} == {"hit 0", "hit 0.5", "hit 0.9", "hit 1"}
    for r in lookups:
        assert "mean_ms" in r and "cpu_submit_mean_ms" in r and r["mean_ms"] >= 0.0
    train_updates = [r for r in data["rows"] if r["mode"] == "train" and r["phase"] == "update"]
    assert train_updates and all("cuda_peak_delta_bytes" in r for r in train_updates)
    assert any("peak" in r for r in train_updates)
    assert all("peak" in r for r in train_updates if r["select"] == "0.25")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_c10_production_cost_cuda_smoke(tmp_path):
    pcost = _load_study("cost")
    dev = torch.device("cuda", torch.cuda.current_device())
    x = torch.randn(4, 1, 2, 3, device=dev)
    samples, det = pcost.timed(lambda: x @ x.transpose(-1, -2), reps=3, warm=1, device=dev, details=True)
    assert len(samples) == 3 and det["gpu_event_ms_mean"] >= 0.0
    assert det["cpu_ms_mean"] == pytest.approx(det["cpu_submit_ms_mean"] + det["cpu_sync_ms_mean"])

    out = tmp_path / "cost_cuda.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO / "src")
    proc = subprocess.run(
        [sys.executable, str(STUDY / "cost.py"), str(out), "--device", "cuda", "--reps", "2", "--warm", "1", "--batches", "4"],
        capture_output=True, text=True, env=env, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(out.read_text())
    assert data["meta"]["schema_version"] == 2
    assert "gpu_sku" in data["meta"]
    copy_phases = {r["phase"] for r in data["rows"] if r["mode"] == "copy"}
    assert {"host_to_device", "forward", "device_to_host", "entry_sync"}.issubset(copy_phases)
    memo_phases = {r["phase"] for r in data["rows"] if r["mode"] == "memo" and r["select"] == "hit 1"}
    assert {"key", "memo", "lookup_only"}.issubset(memo_phases)
    train_updates = [r for r in data["rows"] if r["mode"] == "train" and r["phase"] == "update"]
    assert train_updates and all(type(r["cuda_peak_delta_bytes"]) is int and r["cuda_peak_delta_bytes"] >= 0 for r in train_updates)


# ---- C11: search.py NetEvaluator._forward splits d2h ----

def test_c11_net_evaluator_splits_network_and_d2h():
    game = MNK()
    state = game.initial()

    class TinyNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x):
            return torch.zeros((x.shape[0], game.actions + 1), dtype=torch.float32) + self.w

    class FailNet(torch.nn.Module):
        def forward(self, x):
            raise ZeroDivisionError("boom")

    m1 = Meter()
    ev = NetEvaluator(game, TinyNet(), "v1", meter=m1)
    prior, value = ev(state)
    assert np.isclose(prior.sum(), 1.0) and value == 0.0
    s1 = m1.summary()
    assert s1["network"]["calls"] == 1 and s1["d2h"]["calls"] == 1

    m2 = Meter()
    ev_fail = NetEvaluator(game, FailNet(), "v1", meter=m2)
    prior2, value2 = ev_fail(state)
    assert ev_fail.fallbacks == 1 and np.isclose(prior2.sum(), 1.0) and value2 == 0.0
    s2 = m2.summary()
    assert s2["network"]["calls"] == 1 and "d2h" not in s2


# ---- C12: search_check.py determinism ----

def test_c12_search_check_docstring_and_cuda_determinism():
    sc = _load_study("search_check")
    assert "CUBLAS_WORKSPACE_CONFIG=:4096:8" in (sc.__doc__ or "")
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    dev = torch.device("cuda", torch.cuda.current_device())
    states, x, pi, value, _ = sc.targets()
    legal = np.stack([sc.GAME.legal(s) for s in states])
    train = np.arange(len(states) // 2)
    full = BoardConfig(3, 3, 3, sc.GAME.actions + 1, hidden=8)
    for config in (full, full.with_(relational=False), full.with_(bound=1.0)):
        net1, loss1 = sc.fit(x, pi, value, legal, train, config, 3, 11, dev)
        net2, loss2 = sc.fit(x, pi, value, legal, train, config, 3, 11, dev)
        assert loss1 == loss2
        for p1, p2 in zip(net1.parameters(), net2.parameters(), strict=True):
            assert torch.equal(p1, p2)


# ---- C13: quartz_check.py server-reported identities ----

@pytest.mark.parametrize("tamper", [
    None,
    "missing_eval_cfg",
    "missing_obs_cfg",
    "mismatch_first",
    "mismatch_repeat",
    "mismatch_order",
    "mismatch_game",
    "mismatch_memo",
    "mismatch_weights_digest",
])
def test_c13_quartz_check_enforces_server_reported_identities(monkeypatch, tmp_path, tamper):
    qc = _load_study("quartz_check")
    eval_file = tmp_path / "eval.pt"
    obs_file = tmp_path / "obs.pt"
    eval_file.write_bytes(b"local-eval-bytes")
    obs_file.write_bytes(b"local-obs-bytes")
    out = tmp_path / "qc.json"

    server_eval = "11" * 32
    server_obs = "22" * 32
    server_wd = 42
    assert server_eval != qc.sha256(eval_file)
    assert server_obs != qc.sha256(obs_file)

    class FakeServer:
        def __init__(self, binary, cwd=None, timeout=60):
            self.requests = 0
            self.alive = True
            self.memo_version = "v1"
            self.info = {"version": "1.3.0"}
            self.identity = "1.3.0/" + ("aa" * 32)
            self._gpu = False
            self._obs = False
            self._gpu_moves = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def configure(self, lane, **fields):
            self._gpu = True
            self._obs = "observer_path" in fields
            reply = {"ok": True, "lane": lane, "weights_digest": server_wd}
            if tamper != "missing_eval_cfg":
                reply["evaluator_sha256"] = server_eval
            if self._obs and tamper != "missing_obs_cfg":
                reply["observer_sha256"] = server_obs
            return reply

        def move(self, game, *, way="direct", board=None, player=None, moves=None, fallback=False, retries=0, **control):
            self.requests += 1
            if fallback:
                return {"move": 0, "clipr_way": "direct", "clipr_retries": 0, "wall_ms": 0.1}
            if way in ("gpu", "both") and not self._gpu:
                raise qc.QuartzError("evaluator_not_loaded", "none")
            if board is not None:
                pick = list(board).index(0)
            else:
                state = qc.GAME.initial()
                for m in (moves or ()):
                    state = qc.GAME.play(state, int(m))
                pick = int(np.flatnonzero(qc.GAME.legal(state))[0])
            resp = {"move": pick, "clipr_way": way, "clipr_retries": 0, "wall_ms": 0.1}
            if way in ("gpu", "both"):
                self._gpu_moves += 1
                resp["evaluator_sha256"] = server_eval
                resp["observer_sha256"] = server_obs if self._obs else None
                resp["weights_digest"] = server_wd
                # Skip the 2 refusal probe calls ("gpu", "both") immediately after configure.
                idx = self._gpu_moves - 2
                n_pos = len(qc.reachable())
                if tamper == "mismatch_first" and idx == 1:
                    resp["evaluator_sha256"] = "ff" * 32
                elif tamper == "mismatch_repeat" and idx == n_pos + 1:
                    resp["evaluator_sha256"] = "ff" * 32
                elif tamper == "mismatch_order" and moves is not None:
                    resp["evaluator_sha256"] = "ff" * 32
                elif tamper == "mismatch_weights_digest" and idx == 2:
                    resp["weights_digest"] = 999
                else:
                    import inspect
                    names = {f.function for f in inspect.stack()}
                    if tamper == "mismatch_game" and "__call__" in names:
                        resp["evaluator_sha256"] = "ff" * 32
                    elif tamper == "mismatch_memo" and "compute" in names:
                        resp["evaluator_sha256"] = "ff" * 32
            return resp

    # Keep test fast by shortening positions/openings while preserving all passes
    all_pos = qc.reachable()
    small_pos = [p for p in all_pos if len(p[1]) <= 1][:8]
    order_item = next(p for p in all_pos if qc.other_order(p[1]) is not None)
    small_pos[0] = order_item
    small_open = qc.openings()[:1]
    monkeypatch.setattr(qc, "QuartzServer", FakeServer)
    monkeypatch.setattr(qc, "reachable", lambda: small_pos)
    monkeypatch.setattr(qc, "openings", lambda: small_open)
    monkeypatch.setattr(qc, "judge", lambda record: {"stub": True})
    monkeypatch.setattr(
        sys,
        "argv",
        ["quartz_check.py", str(out), "--binary", "fake", "--evaluator", str(eval_file),
         "--gpu-spec", "bin_io_fast_unix:/tmp/x.sock", "--observer", str(obs_file)],
    )

    if tamper is None:
        qc.main()
        rec = json.loads(out.read_text())
        assert rec["meta"]["attached"] == {
            "evaluator_sha256": server_eval,
            "observer_sha256": server_obs,
            "weights_digest": server_wd,
        }
    else:
        with pytest.raises(SystemExit):
            qc.main()
        assert not out.exists()
