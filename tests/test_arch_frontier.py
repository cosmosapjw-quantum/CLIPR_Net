"""Tests for A05 architecture utility/lifetime frontier study (CPU + CUDA-gated)."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from contextlib import contextmanager

import pytest
import torch

from clipr_net import policies
from clipr_net.cost import EventMeter
from studies.arch.frontier import (
    A05_AUDIT_SEED,
    A05_SEEDS,
    DEFAULT_CSV_OUT,
    DEFAULT_LOCK_OUT,
    MODEL_ORDER,
    OVERLAP_TOL_MS,
    TASK_SPLITS,
    TASKS,
    _run_one,
    _task_datasets,
    audit_all_models_zero_leakage,
    build_lock_spec,
    build_model,
    make_role_transport_data,
    verify_lock_file,
    verify_seed_disjointness,
)


@contextmanager
def _deterministic_cuda():
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_cudnn_det = torch.backends.cudnn.deterministic
    prev_cudnn_bench = torch.backends.cudnn.benchmark
    prev_cublas = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(prev_det)
        torch.backends.cudnn.deterministic = prev_cudnn_det
        torch.backends.cudnn.benchmark = prev_cudnn_bench
        if prev_cublas is None:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
        else:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = prev_cublas


def test_defaults_and_torch_free_import():
    code = (
        "import sys, clipr_net; "
        "assert 'torch' not in sys.modules; "
        "from clipr_net import policies; "
        "assert policies.DEFAULT == 'direct'; "
        "assert policies.DEFAULT_STYLE == 'mlp'"
    )
    proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert policies.DEFAULT == "direct"
    assert policies.DEFAULT_STYLE == "mlp"


def test_seed_disjointness_and_lock_integrity():
    audit = verify_seed_disjointness()
    assert audit["ok"], audit
    assert audit["prior_stream_seed_count"] >= 160
    assert audit["a02_seed_count"] == 6
    assert audit["a03_seed_count"] == 7
    assert audit["a04_seed_count"] == 6
    assert audit["j_collisions"] == []
    assert audit["a02_collisions"] == []
    assert audit["a03_collisions"] == []
    assert audit["a04_collisions"] == []
    assert audit["any_prior_seed_collisions"] == []
    assert audit["v1_overlap"] == []

    spec = build_lock_spec()
    for matched in ("mlp_matched", "cnn_matched", "self_attn"):
        assert abs(spec["models"][matched]["macs_rel_diff_vs_rf_full"]) <= 0.05

    assert DEFAULT_LOCK_OUT.is_file()
    saved = verify_lock_file(DEFAULT_LOCK_OUT)
    assert saved["protocol_sha256"] == spec["protocol_sha256"]
    assert saved["expected_csv_rows"] == 420


def test_all_seven_models_zero_heldout_leakage_cpu():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rep = audit_all_models_zero_leakage(A05_AUDIT_SEED)
    assert rep["all_ok"], rep
    for name in MODEL_ORDER:
        rec = rep["models"][name]
        assert rec["fwd_diff_logits"] == 0.0, (name, rec)
        assert rec["fwd_diff_decoded"] == 0.0, (name, rec)
        assert rec["autograd_grad_masked"] == 0.0, (name, rec)
        assert rec["dense_mask_bypass"] is False, (name, rec)


def test_cpu_event_meter_no_overlap_smoke():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    tr, evals = _task_datasets("stat_sufficient", A05_SEEDS[0])
    # Slice tiny batch for fast unit smoke check.
    tr_small = tuple(t[:16] for t in tr)
    ev_small = {k: tuple(t[:16] for t in v) for k, v in evals.items()}
    meter = EventMeter(device=None, sync_top_level_entry=True)
    m = build_model("direct", A05_SEEDS[0])
    with meter.phase("p_a", rows=16, kind="compute"):
        _ = m(tr_small[0], tr_small[1], tr_small[2], tr_small[3])
    with meter.phase("p_b", rows=16, kind="compute"):
        _ = m(ev_small["stat_id"][0], ev_small["stat_id"][1], ev_small["stat_id"][2], ev_small["stat_id"][3])
    s = meter.summary()
    totals = meter.equal_compute_totals()
    sum_excl = sum(r["excl_wall_ms"] for n, r in s.items() if n != "entry_sync")
    assert abs(totals["total_excl_wall_ms"] - sum_excl) <= OVERLAP_TOL_MS


def test_frontier_csv_completeness_and_honesty():
    assert DEFAULT_CSV_OUT.is_file()
    assert DEFAULT_CSV_OUT.stat().st_size < 500 * 1024
    with DEFAULT_CSV_OUT.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 420

    seen_keys = set()
    for r in rows:
        key = (r["device"], r["task"], r["eval_split"], r["model"], int(r["seed"]))
        assert key not in seen_keys
        seen_keys.add(key)
        assert int(r["dense_mask_bypass"]) == 0
        assert float(r["overlap_diff_ms"]) <= OVERLAP_TOL_MS
        acc = float(r["task_acc"])
        assert 0.0 <= acc <= 1.0
        # Principle 8: masked_r2 strictly populated only for relational role_transport models.
        if r["task"] == "role_transport" and r["model"] in ("rf_full", "rf_reduced", "rf_no_binding"):
            assert r["masked_r2"] != ""
        else:
            assert r["masked_r2"] == ""

    for dev in ("cpu", "cuda"):
        for task in TASKS:
            for split in TASK_SPLITS[task]:
                for model in MODEL_ORDER:
                    for seed in A05_SEEDS:
                        assert (dev, task, split, model, seed) in seen_keys

    # Confirm lock file explicitly states honest reporting policy and disjoint seeds.
    lock = json.loads(DEFAULT_LOCK_OUT.read_text(encoding="utf-8"))
    assert "negative regimes" in lock["honest_reporting_policy"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_deterministic_event_meter_and_zero_leakage():
    with _deterministic_cuda():
        dev = torch.device("cuda", 0)
        raw, roles, mask, q_roles, _ = make_role_transport_data(8, A05_AUDIT_SEED, split="role_rotated")
        raw, roles, mask, q_roles = raw.to(dev), roles.to(dev), mask.to(dev), q_roles.to(dev)
        meter = EventMeter(device=dev, sync_top_level_entry=True)
        for name in MODEL_ORDER:
            m = build_model(name, A05_AUDIT_SEED).to(dev)
            m.eval()
            r_bump = raw.clone()
            r_bump[mask] += 1e5
            with meter.phase(f"fwd_{name}", rows=8, kind="compute"):
                with torch.no_grad():
                    y0, aux0 = m(raw, roles, mask, q_roles)
                    y1, aux1 = m(r_bump, roles, mask, q_roles)
            assert float((y1 - y0).abs().max().item()) == 0.0, name
            if "decoded" in aux0:
                assert float((aux1["decoded"] - aux0["decoded"]).abs().max().item()) == 0.0, name
            bypass = bool(aux0.get("alin_stats", {}).get("dense_mask_bypass", False)) or bool(
                aux0.get("dense_mask_bypass", False)
            )
            assert bypass is False, name

        s = meter.summary()
        totals = meter.equal_compute_totals()
        sum_excl = sum(r["excl_wall_ms"] for n, r in s.items() if n != "entry_sync")
        assert abs(totals["total_excl_wall_ms"] - sum_excl) <= OVERLAP_TOL_MS
        assert totals["compute_gpu_ms"] >= 0.0

        # Ensure _run_one works end-to-end on CUDA for a single model with tiny slice?
        # Here just confirm direct runs cleanly on CUDA without double-counting.
        tr_c, ev_c = _task_datasets("stat_sufficient", A05_SEEDS[0])
        out_rows = _run_one("cuda", dev, "stat_sufficient", "direct", A05_SEEDS[0], tr_c, ev_c)
        assert len(out_rows) == 1
        assert float(out_rows[0]["overlap_diff_ms"]) <= OVERLAP_TOL_MS
        assert int(out_rows[0]["dense_mask_bypass"]) == 0
