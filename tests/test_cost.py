"""P5. The meter charges the phases that ran, with the rows they handled."""

import time

import torch

from clipr_net.board import BoardConfig, RelationalBoard
from clipr_net.cost import NULL, Meter, peak_memory, percentile

torch.set_num_threads(1)


def test_percentiles_use_the_nearest_rank():
    values = sorted(range(1, 101))
    assert [percentile(values, q) for q in (50, 95, 99, 100)] == [50, 95, 99, 100]
    assert percentile([7], 50) == percentile([7], 99) == 7
    assert percentile([1, 2, 3], 50) == 2 and percentile([1, 2, 3], 99) == 3
    assert percentile([], 50) != percentile([], 50)  # nan


def test_phases_and_rows_follow_the_executed_path():
    torch.manual_seed(1)
    net = RelationalBoard(BoardConfig(1, 2, 3, 4, bound=0.2))
    with torch.no_grad():
        net.base[-1].weight.mul_(12)  # direct margins on the scale of the bound
    x = torch.randn(64, 1, 2, 3)
    cases = {
        "dense": (None, {"check": 64, "trunk": 64, "select": 64, "relate": 64}),
        "none": ([], {"check": 64, "trunk": 64, "select": 64}),
        "five": ([1, 9, 20, 33, 63], {"check": 64, "trunk": 64, "select": 64, "gather": 5, "relate": 5, "scatter": 5}),
    }
    for name, (select, want) in cases.items():
        meter = Meter()
        out = net(x, select, meter=meter)
        assert torch.equal(out, net(x, select)), name  # measuring changes no value
        assert dict(meter.rows) == want and set(meter.calls.values()) == {1}, name
    meter = Meter()
    _, aux = net(x, "certified", details=True, meter=meter)
    k = aux["rows"].numel()
    assert 0 < k < 64 and meter.rows["relate"] == meter.rows["gather"] == k
    # above the threshold a certified call runs dense: no gather, the same decisions
    from clipr_net.board import decide

    meter = Meter()
    lazy = net(x, "certified")
    whole, aux = net(x, "certified", details=True, meter=meter, dense_above=k / 64 - 0.01)
    assert "gather" not in meter.rows and meter.rows["relate"] == 64 and aux["rows"].numel() == k
    assert torch.equal(decide(whole), decide(lazy)) and torch.equal(whole, net(x))
    meter = Meter()
    net(x, "certified", meter=meter, dense_above=k / 64)
    assert meter.rows["gather"] == k
    direct = RelationalBoard(BoardConfig.legacy(1, 2, 3, 4, "mlp"))
    meter = Meter()
    direct(x, meter=meter)
    assert set(meter.rows) == {"check", "trunk"}


def test_summary_reports_percentiles_cpu_time_throughput_and_overruns():
    meter = Meter()
    for k in range(20):
        with meter.phase("work", rows=10):
            time.sleep(0.004 if k == 19 else 0.0005)
    s = meter.summary(deadline_ms=2.0)["work"]
    # A short sleep may overshoot under load. Check every actual interval.
    expected = sum(ns > 2_000_000 for ns in meter.wall["work"])
    assert s["calls"] == 20 and s["rows"] == 200 and s["over"] == expected >= 1
    assert s["p50_ms"] <= s["p95_ms"] <= s["p99_ms"] <= s["max_ms"] and s["max_ms"] >= 4.0
    assert s["cpu_ms"] < s["wall_ms"] and s["rows_per_s"] > 0  # sleeping costs wall time only
    meter.reset()
    assert meter.summary() == {}
    with NULL.phase("anything", 5) as span:
        assert span is not None and not NULL
    assert peak_memory()["rss_bytes"] > 0


def test_kept_samples_are_bounded():
    meter = Meter(keep=8)
    for _ in range(50):
        with meter.phase("p"):
            pass
    assert len(meter.wall["p"]) == 8 and meter.calls["p"] == 50


def test_fixed_deadline_is_strict_even_at_one_nanosecond():
    meter = Meter(deadline_ms=2.0)
    for ns in (1_999_999, 2_000_000, 2_000_001):
        meter._add("synthetic", ns, 0, 1)
    r = meter.summary()["synthetic"]
    assert r["over"] == r["retained_over"] == 1
