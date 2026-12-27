"""RC2 B1 real measurement and fault-injection runner.

Executes:
- Single-thread CPU calibration across all 8 L1-locked B1 CPU seeds and 3 arms
  (direct, quadratic, roles) at the locked 350 ms short budget (plus a 2-seed
  paired check at the locked 700 ms long budget).
- CUDA exclusivity check via ``nvidia-smi``; runs real exclusive idle
  ``torch.cuda.Event`` calibration across the 8 L1-locked CUDA seeds only when
  CUDA is genuinely exclusive and idle (otherwise records sanitized concurrent
  app metadata and skips exclusive CUDA timing honestly).
- Fault-injection probes using L1-locked B1 fault seeds covering valid CPU
  (SGD replay and MCTS sim), valid CUDA (or non-exclusive skip record),
  ``fake_wait`` (sleep, disguised sleep, zero-work spin), ``missing_phase``
  (omitted phase and unrecorded wall gap), ``hard_deadline_overrun``,
  ``stage_deadline_overrun``, ``timing_ratio_violation``, and CPU/GPU
  interval-union overlap non-double-counting.

Writes ``production/rc2/validation/B1/timing.jsonl`` and
``production/rc2/validation/B1/summary.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from studies.arch.autonomous_roles import Direct, Roles
from studies.arch.role_budget import Quadratic
from studies.rc2.budget_meter import (
    INVALID_SUPERIORITY_STATUS,
    LOCK_RELPATH,
    REPO_ROOT,
    SECTION5_PHASES,
    ResidualBudgetRunner,
    ResidualStepResult,
    TotalComputeLedger,
    collect_versions_and_defaults,
    evaluate_timing_ratio_gate,
    probe_cuda_exclusivity,
    sha256_file,
    sha256_json,
)

OUT_DIR_DEFAULT = REPO_ROOT / "production/rc2/validation/B1"
ARMS = ("direct", "quadratic", "roles")
ARM_MODELS = {"direct": Direct, "quadratic": Quadratic, "roles": Roles}


def _collect_code_hashes(root: Path = REPO_ROOT) -> dict[str, str]:
    rel_paths = (
        LOCK_RELPATH,
        "production/rc2/plan.json",
        "studies/rc2/budget_meter.py",
        "tools/rc2_b1_bench.py",
        "studies/arch/autonomous_roles.py",
        "studies/arch/role_budget.py",
    )
    return {rel: sha256_file(root / rel) for rel in rel_paths}


def _make_batch(seed: int, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    x = torch.randn((batch_size, 4, 2), generator=gen, dtype=torch.float32)
    c = torch.randint(0, 2, (batch_size,), generator=gen, dtype=torch.long)
    y = torch.randint(0, 2, (batch_size,), generator=gen, dtype=torch.long)
    if device.type == "cuda":
        return x.to(device), c.to(device), y.to(device)
    return x, c, y


def _mcts_sim_step(seed: int, step_idx: int, visit_state: list[int]) -> ResidualStepResult:
    """Deterministic lightweight MCTS backup step with verified visit growth."""
    rng = random.Random(seed + 17 * step_idx)
    values = [rng.random() for _ in range(16)]
    score = sum(values) / float(len(values))
    _ = math.tanh(score)
    visit_state[0] += 16
    return ResidualStepResult(
        work_units=16,
        work_kind="mcts_sim",
        rows=16,
        state_changed=True,
    )


def run_b1_episode(
    *,
    label: str,
    arm: str,
    seed: int,
    budget_ms: float,
    device_str: str = "cpu",
    batch_size: int = 32,
    calibration_ms: float = 0.0,
    residual_mode: str = "sgd_replay",
    omit_phase: str | None = None,
    inject_wall_gap_ms: float = 0.0,
    force_stage_overrun: bool = False,
    force_hard_overrun: bool = False,
    use_cuda_events: bool = False,
    cuda_exclusivity: dict[str, Any] | None = None,
    baseline_per_deploy_ms: float | None = None,
) -> dict[str, Any]:
    """Run one metered episode covering all 14 Section 5 phases."""
    if arm not in ARM_MODELS:
        raise ValueError(f"unknown arm: {arm!r}")
    device = torch.device(device_str)
    stage_deadline_ms = 0.94 * budget_ms
    gap_tol_ms = 2.0
    ledger = TotalComputeLedger(
        device=device_str,
        budget_ms=budget_ms,
        stage_deadline_ms=stage_deadline_ms,
        gap_tolerance_ms=gap_tol_ms,
        use_cuda_events=use_cuda_events,
        require_exclusive_cuda=True,
        cuda_exclusivity=cuda_exclusivity,
        calibration_ms=calibration_ms,
        deploy_count=1,
    )
    stream_name = "cuda:0" if device.type == "cuda" else "cpu"
    criterion = nn.CrossEntropyLoss()
    cache: dict[int, torch.Tensor] = {}
    history: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    torch.manual_seed(int(seed))

    ledger.start()
    stage_deadline_ns = ledger.window_start_ns + round(stage_deadline_ms * 1e6)

    with ledger.phase("init_train", stream=stream_name, work_units=1):
        model = ARM_MODELS[arm]().to(device)
        opt = torch.optim.Adam(model.parameters(), lr=0.025)
        q_proj = torch.eye(2, device=device, dtype=torch.float32)

    with ledger.phase("data_encode", stream=stream_name, rows=batch_size * 16, work_units=batch_size * 16):
        for b_idx in range(16):
            history.append(_make_batch(seed + b_idx, batch_size, device))
        x, c, y = history[0]
        x_eval, c_eval, y_eval = _make_batch(seed + 1000, batch_size * 2, device)
        x_centered = x - x.mean(dim=1, keepdim=True)

    with ledger.phase("propose_align", stream=stream_name, rows=batch_size, work_units=batch_size):
        aligned = x_centered @ q_proj
        proposal_norm = aligned.pow(2).sum(dim=-1)
        _ = torch.topk(proposal_norm, k=2, dim=1).indices

    with ledger.phase("graph_attention", stream=stream_name, rows=batch_size, work_units=batch_size):
        scores = torch.matmul(aligned, aligned.transpose(1, 2)) / math.sqrt(2.0)
        attn = torch.softmax(scores, dim=-1)
        msg = torch.matmul(attn, aligned)

    with ledger.phase("interact_reconstruct", stream=stream_name, rows=batch_size, work_units=batch_size):
        gram = torch.matmul(msg.transpose(1, 2), msg) / 3.0
        recon_residual = (msg - aligned).pow(2).mean(dim=(1, 2))
        _ = gram[:, 0, 0] + recon_residual

    with ledger.phase("backward_opt", stream=stream_name, rows=batch_size, work_units=batch_size):
        opt.zero_grad(set_to_none=True)
        logits = model(x, c)
        loss = criterion(logits, y)
        loss.backward()
        opt.step()

    with ledger.phase("iterative_refine", stream=stream_name, rows=batch_size, work_units=2):
        ref = aligned
        for _ in range(2):
            ref = ref + 0.05 * torch.tanh(torch.matmul(attn, ref) - ref)

    with ledger.phase("crossfit_stat", stream=stream_name, rows=batch_size, work_units=2):
        half = batch_size // 2
        m_a = x_centered[:half].pow(4).mean()
        m_b = x_centered[half:].pow(4).mean()
        _ = float((m_a - m_b).detach().item()) if device.type == "cpu" else (m_a - m_b)

    with ledger.phase("explore_random", stream=stream_name, rows=batch_size, work_units=batch_size):
        gen_exp = torch.Generator(device="cpu").manual_seed(int(seed) + 77)
        explore_idx = torch.randint(0, 2, (batch_size,), generator=gen_exp)
        _ = int(explore_idx.sum().item())

    with ledger.phase("external_controller", stream=stream_name, work_units=1):
        # Observe-only gate check; never activates Quartz CPU or cpu_plus_gpu.
        ctrl_mode = "observe_only"
        _ = (ctrl_mode == "observe_only")

    if omit_phase != "memory_cache":
        with ledger.phase("memory_cache", stream=stream_name, rows=batch_size, work_units=2):
            cache[seed] = ref.detach()
            _ = cache.get(seed)
            if len(cache) > 4:
                cache.pop(next(iter(cache)))

    with ledger.phase("device_transfer_sync", stream=stream_name, rows=batch_size, work_units=1):
        if device.type == "cuda":
            host_copy = logits.detach().to("cpu", non_blocking=False)
            _ = host_copy.to(device, non_blocking=False)
            torch.cuda.synchronize(device)
        else:
            _ = logits.detach().contiguous().clone()

    if inject_wall_gap_ms > 0.0:
        time.sleep(inject_wall_gap_ms / 1000.0)

    with ledger.phase("withdraw_switch_reentry", stream=stream_name, work_units=1):
        lease_active = True
        lease_active = not lease_active
        lease_active = not lease_active
        _ = lease_active

    # Residual budget phase: strictly productive bounded work up to stage deadline.
    if residual_mode == "sgd_replay":
        params = [p for p in model.parameters() if p.requires_grad]
        runner = ResidualBudgetRunner(
            ledger, work_kind="sgd_replay_update", phase_name="backward_opt", stream=stream_name
        )

        def sgd_step(idx: int) -> ResidualStepResult:
            bx, bc, by = history[idx % len(history)]
            before = [p.detach().clone() for p in params]
            opt.zero_grad(set_to_none=True)
            out = model(bx, bc)
            step_loss = criterion(out, by)
            step_loss.backward()
            opt.step()
            changed = any(not torch.equal(b, p.detach()) for b, p in zip(before, params))
            return ResidualStepResult(
                work_units=1,
                work_kind="sgd_replay_update",
                rows=batch_size,
                state_changed=changed,
            )

        res_report = runner.run(sgd_step, stage_deadline_ns=stage_deadline_ns, min_steps=1)
    elif residual_mode == "mcts_sim":
        visit_state = [0]
        runner = ResidualBudgetRunner(
            ledger, work_kind="mcts_sim", phase_name="iterative_refine", stream="cpu"
        )
        res_report = runner.run(
            lambda idx: _mcts_sim_step(seed, idx, visit_state),
            stage_deadline_ns=stage_deadline_ns,
            min_steps=1,
        )
    elif residual_mode == "fake_wait_sleep":
        runner = ResidualBudgetRunner(
            ledger, work_kind="sgd_replay_update", phase_name="backward_opt", stream="cpu"
        )

        def sleep_step(_idx: int) -> ResidualStepResult:
            time.sleep(0.025)
            return ResidualStepResult(work_units=0, work_kind="sleep", rows=0, state_changed=False)

        res_report = runner.run(sleep_step, stage_deadline_ns=stage_deadline_ns, min_steps=1)
    elif residual_mode == "fake_wait_disguised_sleep":
        runner = ResidualBudgetRunner(
            ledger, work_kind="sgd_replay_update", phase_name="backward_opt", stream="cpu"
        )

        def disguised_step(_idx: int) -> ResidualStepResult:
            time.sleep(0.025)
            return ResidualStepResult(work_units=1, work_kind="sgd_replay_update", rows=1, state_changed=True)

        res_report = runner.run(disguised_step, stage_deadline_ns=stage_deadline_ns, min_steps=1)
    elif residual_mode == "fake_wait_spin":
        runner = ResidualBudgetRunner(
            ledger, work_kind="sgd_replay_update", phase_name="backward_opt", stream="cpu"
        )

        def spin_step(_idx: int) -> ResidualStepResult:
            acc = 0
            for k in range(50_000):
                acc += k
            _ = acc
            return ResidualStepResult(work_units=0, work_kind="spin", rows=0, state_changed=False)

        res_report = runner.run(spin_step, stage_deadline_ns=stage_deadline_ns, min_steps=1)
    else:
        raise ValueError(f"unknown residual_mode: {residual_mode!r}")

    # Re-check hard and stage overrun cleanly without artificial gap.
    if force_stage_overrun:
        with ledger.phase("iterative_refine", stream=stream_name, rows=batch_size, work_units=1):
            extra_target = ledger.window_start_ns + round((stage_deadline_ms + 0.02 * budget_ms) * 1e6)
            while time.perf_counter_ns() < extra_target:
                _ = torch.matmul(aligned, aligned.transpose(1, 2))

    if force_hard_overrun:
        with ledger.phase("iterative_refine", stream=stream_name, rows=batch_size, work_units=1):
            extra_target = ledger.window_start_ns + round((budget_ms + 15.0) * 1e6)
            while time.perf_counter_ns() < extra_target:
                _ = torch.matmul(aligned, aligned.transpose(1, 2))

    ledger.mark_stage_end()

    with ledger.phase("feedback_eval", stream=stream_name, rows=batch_size * 2, work_units=batch_size * 2):
        model.eval()
        with torch.no_grad():
            eval_logits = model(x_eval, c_eval)
            preds = eval_logits.argmax(dim=-1)
            accuracy = float((preds == y_eval).float().mean().item())

    ledger.stop()
    summary = ledger.summary(baseline_per_deploy_ms=baseline_per_deploy_ms)
    summary.update(
        {
            "label": label,
            "kind": "calibration" if label.startswith("cal_") else "probe",
            "arm": arm,
            "seed": int(seed),
            "accuracy": round(accuracy, 6),
            "residual_mode": residual_mode,
            "residual_steps": res_report.steps,
            "residual_productive_work_units": res_report.productive_work_units,
            "residual_fake_wait_detected": res_report.fake_wait_detected,
            "executed": True,
        }
    )
    return summary


def _run_overlap_union_probe(seed: int) -> dict[str, Any]:
    """Verify overlapping CPU/GPU intervals are counted once (never double-counted)."""
    base_ns = 1_000_000_000
    ledger = TotalComputeLedger(device="cpu", budget_ms=50.0, stage_deadline_ms=47.0)
    ledger.window_start_ns = base_ns
    ledger.stage_end_ns = base_ns + 14_000_000
    ledger.window_end_ns = base_ns + 14_000_000
    for i, pname in enumerate(SECTION5_PHASES):
        s = base_ns + i * 1_000_000
        e = s + 1_000_000
        ledger.record_interval(pname, s, e, stream="cpu", cpu_ns=900_000, work_units=1)
    # Overlapping GPU interval inside [4ms, 14ms] (10 ms overlap with CPU phases).
    ledger.record_interval(
        "backward_opt",
        base_ns + 4_000_000,
        base_ns + 14_000_000,
        stream="cuda:0",
        cpu_ns=100_000,
        gpu_event_ms=10.0,
        work_units=1,
    )
    summary = ledger.summary()
    summary.update(
        {
            "label": "probe_overlap_union",
            "kind": "probe",
            "arm": "synthetic_overlap",
            "seed": int(seed),
            "executed": True,
            "expected_raw_sum_ms": 24.0,
            "expected_wall_union_ms": 14.0,
            "expected_overlap_saved_ms": 10.0,
        }
    )
    return summary


def _run_timing_ratio_violation_probe(seed: int) -> dict[str, Any]:
    """Verify timing-ratio gate rejects median>1.05 or p90>1.10."""
    arms_ms = {
        "direct": [340.0, 341.0, 342.0, 343.0],
        "roles": [365.0, 368.0, 370.0, 382.0],
    }
    ratio_res = evaluate_timing_ratio_gate(arms_ms)
    return {
        "label": "probe_timing_ratio_violation",
        "kind": "probe",
        "arm": "synthetic_ratio",
        "seed": int(seed),
        "device": "cpu",
        "executed": True,
        "arm_totals_ms": arms_ms,
        "timing_ratio_gate": ratio_res,
        "detection_flags": {
            "fake_wait": False,
            "missing_phase": False,
            "hard_deadline_overrun": False,
            "stage_deadline_overrun": False,
            "timing_ratio_violation": bool(ratio_res["timing_ratio_violation"]),
            "cuda_non_exclusive": False,
        },
        "reasons": list(ratio_res["reasons"]),
        "status": ratio_res["status"],
        "eligible_for_superiority": bool(ratio_res["eligible_for_superiority"]),
    }


def _skipped_cuda_record(
    *,
    label: str,
    kind: str,
    seed: int,
    budget_ms: float,
    exclusivity: dict[str, Any],
) -> dict[str, Any]:
    return {
        "label": label,
        "kind": kind,
        "arm": "cuda_skipped",
        "seed": int(seed),
        "device": "cuda:0",
        "budget_ms": float(budget_ms),
        "executed": False,
        "cuda_exclusivity": exclusivity,
        "detection_flags": {
            "fake_wait": False,
            "missing_phase": False,
            "hard_deadline_overrun": False,
            "stage_deadline_overrun": False,
            "timing_ratio_violation": False,
            "cuda_non_exclusive": True,
        },
        "reasons": [f"cuda_not_exclusive_idle:{exclusivity.get('reason')}"],
        "status": INVALID_SUPERIORITY_STATUS,
        "eligible_for_superiority": False,
    }


def run_b1_suite(out_dir: Path = OUT_DIR_DEFAULT) -> dict[str, Any]:
    """Execute B1 CPU calibration, gated CUDA calibration, and all fault probes."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    lock = json.loads((REPO_ROOT / LOCK_RELPATH).read_text(encoding="utf-8"))
    b1_seeds = lock["seed_pools"]["B1"]
    short_ms = float(lock["protocol"]["budgets_ms"]["short_budget_ms"])
    long_ms = float(lock["protocol"]["budgets_ms"]["long_budget_ms"])
    cpu_seeds: list[int] = list(b1_seeds["cpu_calibration_seeds"])
    cuda_seeds: list[int] = list(b1_seeds["cuda_calibration_seeds"])
    fault_seeds: list[int] = list(b1_seeds["fault_injection_seeds"])
    warmup_seed = int(b1_seeds["warmup_seed"])

    versions = collect_versions_and_defaults()
    code_hashes = _collect_code_hashes(REPO_ROOT)
    config = {
        "node": "B1",
        "short_budget_ms": short_ms,
        "long_budget_ms": long_ms,
        "stage_fraction": 0.94,
        "gap_tolerance_ms": 2.0,
        "median_ratio_max": 1.05,
        "p90_ratio_max": 1.10,
        "arms": list(ARMS),
        "cpu_calibration_seeds": cpu_seeds,
        "cuda_calibration_seeds": cuda_seeds,
        "fault_injection_seeds": fault_seeds,
        "warmup_seed": warmup_seed,
        "sections5_phases": list(SECTION5_PHASES),
    }
    config_sha256 = sha256_json(config)
    common_meta = {
        "schema": "clipr-rc2-b1-timing/1",
        "node": "B1",
        "versions": versions,
        "hashes": {**code_hashes, "config_sha256": config_sha256},
    }

    # Measure one-time CPU warmup/calibration cost separately from per-deploy cost.
    cal_t0 = time.perf_counter_ns()
    for arm in ARMS:
        run_b1_episode(
            label=f"warmup_{arm}",
            arm=arm,
            seed=warmup_seed,
            budget_ms=40.0,
            device_str="cpu",
            batch_size=16,
        )
    cpu_calibration_ms = (time.perf_counter_ns() - cal_t0) / 1e6

    records: list[dict[str, Any]] = []

    # 1. Balanced single-thread CPU calibration across 8 locked seeds at short budget (350 ms).
    short_arm_totals: dict[str, list[float]] = {a: [] for a in ARMS}
    short_hard_misses = 0
    short_stage_misses = 0
    for j, seed in enumerate(cpu_seeds):
        for i in range(len(ARMS)):
            arm = ARMS[(i + j) % len(ARMS)]
            rec = run_b1_episode(
                label=f"cal_cpu_short_{seed}_{arm}",
                arm=arm,
                seed=seed,
                budget_ms=short_ms,
                device_str="cpu",
                calibration_ms=cpu_calibration_ms,
            )
            short_arm_totals[arm].append(float(rec["wall_union_ms"]))
            if rec["detection_flags"]["hard_deadline_overrun"]:
                short_hard_misses += 1
            if rec["detection_flags"]["stage_deadline_overrun"]:
                short_stage_misses += 1
            records.append({**common_meta, **rec})

    cpu_short_ratio = evaluate_timing_ratio_gate(
        short_arm_totals,
        median_max=1.05,
        p90_max=1.10,
        hard_misses=short_hard_misses,
        stage_misses=short_stage_misses,
    )

    # 2. Balanced CPU check at long budget (700 ms) on first 2 locked seeds.
    long_arm_totals: dict[str, list[float]] = {a: [] for a in ARMS}
    long_hard_misses = 0
    long_stage_misses = 0
    for j, seed in enumerate(cpu_seeds[:2]):
        for i in range(len(ARMS)):
            arm = ARMS[(i + j) % len(ARMS)]
            rec = run_b1_episode(
                label=f"cal_cpu_long_{seed}_{arm}",
                arm=arm,
                seed=seed,
                budget_ms=long_ms,
                device_str="cpu",
                calibration_ms=cpu_calibration_ms,
            )
            long_arm_totals[arm].append(float(rec["wall_union_ms"]))
            if rec["detection_flags"]["hard_deadline_overrun"]:
                long_hard_misses += 1
            if rec["detection_flags"]["stage_deadline_overrun"]:
                long_stage_misses += 1
            records.append({**common_meta, **rec})

    cpu_long_ratio = evaluate_timing_ratio_gate(
        long_arm_totals,
        median_max=1.05,
        p90_max=1.10,
        hard_misses=long_hard_misses,
        stage_misses=long_stage_misses,
    )

    # 3. Check CUDA exclusivity via nvidia-smi BEFORE touching CUDA context.
    # Passively wait past short transient spikes without touching any external process.
    exclusivity = probe_cuda_exclusivity()
    for _retry in range(3):
        if exclusivity.get("exclusive_idle", False):
            break
        time.sleep(5.0)
        exclusivity = probe_cuda_exclusivity()
    cuda_ratio: dict[str, Any] | None = None
    cuda_ran = False
    if versions["cuda_available"] and exclusivity.get("exclusive_idle", False):
        cuda_ran = True
        cuda_cal_t0 = time.perf_counter_ns()
        for arm in ARMS:
            run_b1_episode(
                label=f"warmup_cuda_{arm}",
                arm=arm,
                seed=warmup_seed,
                budget_ms=40.0,
                device_str="cuda:0",
                batch_size=16,
                use_cuda_events=True,
                cuda_exclusivity=exclusivity,
            )
        cuda_calibration_ms = (time.perf_counter_ns() - cuda_cal_t0) / 1e6
        cuda_totals: dict[str, list[float]] = {a: [] for a in ARMS}
        ch_miss = 0
        cs_miss = 0
        for j, seed in enumerate(cuda_seeds):
            for i in range(len(ARMS)):
                arm = ARMS[(i + j) % len(ARMS)]
                rec = run_b1_episode(
                    label=f"cal_cuda_short_{seed}_{arm}",
                    arm=arm,
                    seed=seed,
                    budget_ms=short_ms,
                    device_str="cuda:0",
                    calibration_ms=cuda_calibration_ms,
                    use_cuda_events=True,
                    cuda_exclusivity=exclusivity,
                )
                cuda_totals[arm].append(float(rec["wall_union_ms"]))
                if rec["detection_flags"]["hard_deadline_overrun"]:
                    ch_miss += 1
                if rec["detection_flags"]["stage_deadline_overrun"]:
                    cs_miss += 1
                records.append({**common_meta, **rec})
        cuda_ratio = evaluate_timing_ratio_gate(
            cuda_totals,
            median_max=1.05,
            p90_max=1.10,
            hard_misses=ch_miss,
            stage_misses=cs_miss,
        )
        valid_cuda_probe = run_b1_episode(
            label="probe_valid_cuda",
            arm="direct",
            seed=fault_seeds[2],
            budget_ms=100.0,
            device_str="cuda:0",
            calibration_ms=cuda_calibration_ms,
            use_cuda_events=True,
            cuda_exclusivity=exclusivity,
        )
    else:
        cuda_calibration_ms = 0.0
        records.append(
            {
                **common_meta,
                **_skipped_cuda_record(
                    label="cal_cuda_skipped_non_exclusive",
                    kind="calibration",
                    seed=cuda_seeds[0],
                    budget_ms=short_ms,
                    exclusivity=exclusivity,
                ),
            }
        )
        valid_cuda_probe = _skipped_cuda_record(
            label="probe_valid_cuda",
            kind="probe",
            seed=fault_seeds[2],
            budget_ms=100.0,
            exclusivity=exclusivity,
        )

    # 4. Fault-injection probes (valid CPU, valid CUDA / skip, fake_wait, missing_phase, deadline overruns, ratio, overlap).
    probe_specs = [
        run_b1_episode(
            label="probe_valid_cpu_sgd",
            arm="direct",
            seed=fault_seeds[0],
            budget_ms=100.0,
            device_str="cpu",
            calibration_ms=cpu_calibration_ms,
            residual_mode="sgd_replay",
        ),
        run_b1_episode(
            label="probe_valid_cpu_mcts",
            arm="direct",
            seed=fault_seeds[1],
            budget_ms=100.0,
            device_str="cpu",
            calibration_ms=cpu_calibration_ms,
            residual_mode="mcts_sim",
        ),
        valid_cuda_probe,
        run_b1_episode(
            label="probe_fake_wait_sleep",
            arm="direct",
            seed=fault_seeds[3],
            budget_ms=120.0,
            device_str="cpu",
            residual_mode="fake_wait_sleep",
        ),
        run_b1_episode(
            label="probe_fake_wait_disguised_sleep",
            arm="direct",
            seed=fault_seeds[4],
            budget_ms=120.0,
            device_str="cpu",
            residual_mode="fake_wait_disguised_sleep",
        ),
        run_b1_episode(
            label="probe_fake_wait_spin",
            arm="direct",
            seed=fault_seeds[5],
            budget_ms=120.0,
            device_str="cpu",
            residual_mode="fake_wait_spin",
        ),
        run_b1_episode(
            label="probe_missing_phase_omitted",
            arm="direct",
            seed=fault_seeds[6],
            budget_ms=100.0,
            device_str="cpu",
            omit_phase="memory_cache",
        ),
        run_b1_episode(
            label="probe_missing_phase_wall_gap",
            arm="direct",
            seed=fault_seeds[7],
            budget_ms=100.0,
            device_str="cpu",
            inject_wall_gap_ms=15.0,
        ),
        run_b1_episode(
            label="probe_hard_deadline_overrun",
            arm="direct",
            seed=fault_seeds[8],
            budget_ms=80.0,
            device_str="cpu",
            force_hard_overrun=True,
        ),
        run_b1_episode(
            label="probe_stage_deadline_overrun",
            arm="direct",
            seed=fault_seeds[9],
            budget_ms=120.0,
            device_str="cpu",
            force_stage_overrun=True,
        ),
        _run_timing_ratio_violation_probe(fault_seeds[10]),
        _run_overlap_union_probe(fault_seeds[11]),
    ]
    for rec in probe_specs:
        records.append({**common_meta, **rec})

    probe_map = {r["label"]: r for r in probe_specs}
    probes_ok = {
        "valid_cpu_sgd": probe_map["probe_valid_cpu_sgd"]["eligible_for_superiority"] is True,
        "valid_cpu_mcts": probe_map["probe_valid_cpu_mcts"]["eligible_for_superiority"] is True,
        "valid_cuda_executed": bool(cuda_ran and probe_map["probe_valid_cuda"]["eligible_for_superiority"]),
        "fake_wait_sleep_detected": probe_map["probe_fake_wait_sleep"]["detection_flags"]["fake_wait"] is True,
        "fake_wait_disguised_sleep_detected": (
            probe_map["probe_fake_wait_disguised_sleep"]["detection_flags"]["fake_wait"] is True
        ),
        "fake_wait_spin_detected": probe_map["probe_fake_wait_spin"]["detection_flags"]["fake_wait"] is True,
        "missing_phase_omitted_detected": (
            probe_map["probe_missing_phase_omitted"]["detection_flags"]["missing_phase"] is True
        ),
        "missing_phase_wall_gap_detected": (
            probe_map["probe_missing_phase_wall_gap"]["detection_flags"]["missing_phase"] is True
        ),
        "hard_deadline_overrun_detected": (
            probe_map["probe_hard_deadline_overrun"]["detection_flags"]["hard_deadline_overrun"] is True
            and probe_map["probe_hard_deadline_overrun"]["status"] == INVALID_SUPERIORITY_STATUS
        ),
        "stage_deadline_overrun_detected": (
            probe_map["probe_stage_deadline_overrun"]["detection_flags"]["stage_deadline_overrun"] is True
            and probe_map["probe_stage_deadline_overrun"]["status"] == INVALID_SUPERIORITY_STATUS
        ),
        "timing_ratio_violation_detected": (
            probe_map["probe_timing_ratio_violation"]["detection_flags"]["timing_ratio_violation"] is True
            and probe_map["probe_timing_ratio_violation"]["status"] == INVALID_SUPERIORITY_STATUS
        ),
        "overlap_union_not_double_counted": (
            math.isclose(probe_map["probe_overlap_union"]["wall_union_ms"], 14.0, abs_tol=1e-6)
            and math.isclose(probe_map["probe_overlap_union"]["raw_interval_sum_ms"], 24.0, abs_tol=1e-6)
            and math.isclose(probe_map["probe_overlap_union"]["overlap_saved_ms"], 10.0, abs_tol=1e-6)
        ),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    timing_path = out_dir / "timing.jsonl"
    with timing_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")

    timing_sha256 = sha256_file(timing_path)
    summary_payload = {
        "schema": "clipr-rc2-b1-summary/1",
        "node": "B1",
        "publication": "held_before_tag",
        "default_promotion_allowed": False,
        "versions": versions,
        "hashes": {
            **code_hashes,
            "config_sha256": config_sha256,
            "timing_jsonl_sha256": timing_sha256,
        },
        "config": config,
        "record_count": len(records),
        "timing_jsonl_bytes": timing_path.stat().st_size,
        "cpu_calibration_ms": round(cpu_calibration_ms, 6),
        "cpu_short_budget_gate": cpu_short_ratio,
        "cpu_long_budget_gate": cpu_long_ratio,
        "cuda_exclusivity": exclusivity,
        "cuda_exclusive_ran": cuda_ran,
        "cuda_calibration_ms": round(cuda_calibration_ms, 6),
        "cuda_short_budget_gate": cuda_ratio,
        "probe_checks": probes_ok,
        "all_cpu_and_fault_checks_passed": all(
            v for k, v in probes_ok.items() if k != "valid_cuda_executed"
        )
        and cpu_short_ratio["passed"]
        and cpu_long_ratio["passed"],
        "all_checks_including_exclusive_cuda_passed": all(probes_ok.values())
        and cpu_short_ratio["passed"]
        and cpu_long_ratio["passed"]
        and bool(cuda_ratio and cuda_ratio["passed"]),
        "limitations": (
            []
            if cuda_ran
            else [
                "Exclusive idle CUDA RTX 3070 Ti measurement could not run because "
                f"nvidia-smi reported non-exclusive GPU state ({exclusivity.get('reason')}); "
                "no shared-GPU timing was claimed as exclusive CUDA evidence."
            ]
        ),
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary_payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR_DEFAULT)
    args = parser.parse_args()
    summary = run_b1_suite(args.out_dir)
    print(
        json.dumps(
            {
                "record_count": summary["record_count"],
                "timing_jsonl_bytes": summary["timing_jsonl_bytes"],
                "timing_jsonl_sha256": summary["hashes"]["timing_jsonl_sha256"],
                "cpu_short_passed": summary["cpu_short_budget_gate"]["passed"],
                "cpu_short_median_ratio": summary["cpu_short_budget_gate"]["median_ratio"],
                "cpu_short_p90_ratio": summary["cpu_short_budget_gate"]["p90_ratio"],
                "cpu_long_passed": summary["cpu_long_budget_gate"]["passed"],
                "cuda_exclusive_ran": summary["cuda_exclusive_ran"],
                "cuda_exclusivity_reason": summary["cuda_exclusivity"]["reason"],
                "all_cpu_and_fault_checks_passed": summary["all_cpu_and_fault_checks_passed"],
                "probe_checks": summary["probe_checks"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
