"""P5. Where the time of a selective forward pass, a training step and a memo lookup goes.

    python studies/production/cost.py OUT.json [--device cpu|cuda] [--reps 200] [--warm 20]

Every configuration is warmed up, then measured twice: once unmetered, as one
``total`` per call (on CUDA with a single synchronization at the end), and once
with a meter that splits the call into phases. Times are milliseconds. The
file holds durations and counts only.
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import torch

from clipr_net.board import BoardConfig, RelationalBoard, sfl_loss
from clipr_net.cache import ExactMemo, state_key
from clipr_net.cost import EventMeter, calibrate_overhead, peak_memory, percentile

SHAPES = {  # name: (channels, height, width, outputs, hidden)
    "six-bit 2x3": (1, 2, 3, 4, 12),
    "3x3 board": (3, 3, 3, 9, 32),
    "9x9 board": (4, 9, 9, 82, 64),
}
FRACTIONS = (None, 0.0, 1 / 16, 1 / 4, 1 / 2)


def _read_uptime():
    try:
        return subprocess.check_output(["uptime"], text=True, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _nvidia_compute_apps():
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def _precision_meta():
    cudnn_conv = getattr(torch.backends.cudnn, "conv", None)
    matmul = getattr(torch.backends.cuda, "matmul", None)
    return dict(
        deterministic_algorithms=bool(torch.are_deterministic_algorithms_enabled()),
        cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        cudnn_deterministic=bool(torch.backends.cudnn.deterministic),
        cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
        matmul_fp32_precision=getattr(matmul, "fp32_precision", None),
        cudnn_conv_fp32_precision=getattr(cudnn_conv, "fp32_precision", None),
    )


def _env_metadata(device, reps, warm, uptime_before, uptime_after):
    meta = dict(
        schema_version=2,
        latency_stat="p50_ms",
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor() or "cpu",
        kind=device.type,
        threads=torch.get_num_threads(),
        reps=reps,
        warm=warm,
        overhead_calibration=calibrate_overhead(device),
        precision=_precision_meta(),
        uptime_before=uptime_before,
        uptime_after=uptime_after,
    )
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        meta.update(
            cuda_runtime=torch.version.cuda,
            cudnn_version=torch.backends.cudnn.version(),
            gpu_sku=props.name,
            gpu_pci_bus_id=getattr(props, "pci_bus_id", None),
            gpu_cc=f"{props.major}.{props.minor}",
            gpu_sm_count=int(props.multi_processor_count),
            gpu_vram_bytes=int(props.total_memory),
            compute_apps=_nvidia_compute_apps(),
        )
    return meta


def stats(samples_ns, rows):
    ordered = sorted(samples_ns)
    total = sum(ordered)
    return dict(
        calls=len(ordered), rows=rows * len(ordered), wall_ms=total / 1e6,
        p50_ms=percentile(ordered, 50) / 1e6, p95_ms=percentile(ordered, 95) / 1e6,
        p99_ms=percentile(ordered, 99) / 1e6, max_ms=ordered[-1] / 1e6,
        rows_per_s=rows * len(ordered) / (total / 1e9),
        over_1ms=sum(s > 1e6 for s in ordered), over_5ms=sum(s > 5e6 for s in ordered),
    )


def timed(fn, reps, warm, device, *, details=False):
    """Unmetered wall and CPU time per call.

    Returns ``(samples_ns, cpu_ms_mean)`` by default, or ``(samples_ns, info)``
    when ``details=True``. On CUDA, synchronizes only the current stream and
    separates ``cpu_submit_ms_mean`` from ``cpu_sync_ms_mean``.
    """
    cuda = device.type == "cuda"
    for _ in range(warm):
        fn()
    if cuda:
        stream = torch.cuda.current_stream(device)
        stream.synchronize()
        samples = []
        cpu_submit_ns = cpu_sync_ns = sync_exit_ns = 0
        gpu_ms_total = 0.0
        for _ in range(reps):
            ev_start = torch.cuda.Event(enable_timing=True)
            ev_end = torch.cuda.Event(enable_timing=True)
            t0, c0 = time.perf_counter_ns(), time.process_time_ns()
            ev_start.record(stream)
            fn()
            ev_end.record(stream)
            cpu_submit_ns += time.process_time_ns() - c0
            ts0, cs0 = time.perf_counter_ns(), time.process_time_ns()
            ev_end.synchronize()
            t_end, cs_end = time.perf_counter_ns(), time.process_time_ns()
            sync_exit_ns += t_end - ts0
            cpu_sync_ns += cs_end - cs0
            samples.append(t_end - t0)
            gpu_ms_total += float(ev_start.elapsed_time(ev_end))
        cpu_submit_ms = cpu_submit_ns / 1e6 / reps
        cpu_sync_ms = cpu_sync_ns / 1e6 / reps
        sync_exit_ms = sync_exit_ns / 1e6 / reps
        gpu_event_ms = gpu_ms_total / reps
    else:
        samples, cpu0 = [], time.process_time_ns()
        for _ in range(reps):
            t0 = time.perf_counter_ns()
            fn()
            samples.append(time.perf_counter_ns() - t0)
        cpu_submit_ms = (time.process_time_ns() - cpu0) / 1e6 / reps
        cpu_sync_ms = sync_exit_ms = gpu_event_ms = 0.0
    cpu_ms_mean = cpu_submit_ms + cpu_sync_ms
    if details:
        return samples, dict(
            cpu_ms_mean=cpu_ms_mean,
            cpu_submit_ms_mean=cpu_submit_ms,
            cpu_sync_ms_mean=cpu_sync_ms,
            sync_exit_ms_mean=sync_exit_ms,
            gpu_event_ms_mean=gpu_event_ms,
        )
    return samples, cpu_ms_mean


def measure_memo(net, x, boards, batch, hit, device, reps, warm):
    """Measure memo key construction, lookup, and miss evaluation with EventMeter."""
    memo = ExactMemo(capacity=4 * batch + 8)
    meter = EventMeter(device)
    fresh = iter(range(10**9))

    def step(record):
        keys = []
        n_hit = round(hit * batch)
        with record.phase("key", batch, kind="cpu"):
            for i in range(batch):
                salt = 0 if i < n_hit else next(fresh) + 1  # a salt makes the key new
                keys.append(state_key(boards[i], salt))

        def compute(rows):
            with record.phase("evaluate", len(rows), kind="compute"):
                return list(net(x[torch.as_tensor(rows, device=device)]).cpu().numpy())

        with record.phase("memo", batch, kind="cpu"):
            memo.evaluate("v1", keys, compute)

    for k in range(warm + reps):
        if k == warm:
            meter.reset()
        step(meter)
    summary = meter.summary()
    memo_rec = summary["memo"]
    calls = memo_rec["calls"]
    lookup = max(0.0, memo_rec["excl_wall_ms"] - memo_rec["sync_exit_ms"]) / calls
    cpu_submit_mean = memo_rec["excl_cpu_submit_ms"] / calls
    return summary, dict(
        calls=calls,
        rows=memo_rec["rows"],
        mean_ms=lookup,
        cpu_submit_mean_ms=cpu_submit_mean,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("output")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--warm", type=int, default=20)
    ap.add_argument("--batches", type=int, nargs="*", default=None)
    args = ap.parse_args()
    if os.path.exists(args.output):
        sys.exit("choose a new output path")
    device = torch.device(args.device)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    batches = args.batches or ([1, 16, 64, 256, 1024] if device.type == "cuda" else [1, 16, 64, 256])
    uptime_before = _read_uptime()
    out = []

    def emit(shape, batch, mode, select, phase, rec, **extra):
        out.append(dict(shape=shape, batch=batch, mode=mode, select=select, phase=phase, **rec, **extra))

    for shape, (c, h, w, outputs, hidden) in SHAPES.items():
        torch.manual_seed(7)
        net = RelationalBoard(BoardConfig(c, h, w, outputs, hidden=hidden, bound=0.5)).to(device)
        direct = RelationalBoard(BoardConfig(c, h, w, outputs, hidden=hidden, relational=False)).to(device)
        for batch in batches:
            gen = torch.Generator().manual_seed(batch)
            host = torch.randn(batch, c, h, w, generator=gen)
            x = host.to(device)
            order = torch.randperm(batch, generator=gen).to(device)
            # ---- inference: dense, fractions, certified, and the direct model alone
            plans = [("dense" if f is None else f"{f:g}", None if f is None else order[: round(f * batch)].sort().values)
                     for f in FRACTIONS]
            plans.append(("certified", "certified"))
            with torch.no_grad():
                samples, info = timed(lambda: direct(x), args.reps, args.warm, device, details=True)
                emit(shape, batch, "infer", "direct-model", "total", stats(samples, batch), **info)
                for label, select in plans:
                    if label != "dense" and label != "certified" and len(select) == 0 and label != "0":
                        continue  # the fraction rounds to no row at this batch size
                    picked = batch if select is None else (
                        int(net(x, "certified", details=True)[1]["rows"].numel()) if label == "certified" else len(select))
                    samples, info = timed(lambda: net(x, select), args.reps, args.warm, device, details=True)
                    emit(shape, batch, "infer", label, "total", stats(samples, batch), **info, selected=picked)
                    meter = EventMeter(device)
                    for _ in range(args.warm):
                        net(x, select, meter=meter)
                    meter.reset()
                    for _ in range(args.reps):
                        net(x, select, meter=meter)
                    for phase, rec in meter.summary().items():
                        emit(shape, batch, "infer", label, phase, rec, selected=picked)
                # ---- copies between host and device with preallocated pinned buffers
                if device.type == "cuda":
                    host_pinned = host.pin_memory()
                    y_proto = net(x)
                    dst_pinned = torch.empty_like(y_proto, device="cpu", pin_memory=True)
                    meter = EventMeter(device)
                    for k in range(args.warm + args.reps):
                        if k == args.warm:
                            meter.reset()
                        with meter.phase("roundtrip", batch, kind="overhead"):
                            with meter.phase("host_to_device", batch, kind="transfer_h2d"):
                                moved = host_pinned.to(device, non_blocking=True)
                            with meter.phase("forward", batch, kind="compute"):
                                y = net(moved)
                            with meter.phase("device_to_host", batch, kind="transfer_d2h"):
                                dst_pinned.copy_(y, non_blocking=True)
                    for phase, rec in meter.summary().items():
                        emit(shape, batch, "copy", "dense", phase, rec)
                # ---- memo: key construction, lookup, and evaluation of the misses only
                boards = host.numpy()
                for hit in (0.0, 0.5, 0.9, 1.0):
                    summary, lookup_row = measure_memo(net, x, boards, batch, hit, device, args.reps, args.warm)
                    for phase, rec in summary.items():
                        emit(shape, batch, "memo", f"hit {hit:g}", phase, rec)
                    emit(shape, batch, "memo", f"hit {hit:g}", "lookup_only", lookup_row)
            # ---- one training step, dense and a quarter of the rows
            index = torch.randint(batch, (outputs, 32), generator=gen).to(device)
            label = torch.randint(2, (outputs, 32), generator=gen).float().to(device)
            for name, select in (("dense", None), ("0.25", order[: max(1, batch // 4)].sort().values)):
                model = RelationalBoard(net.config).to(device)
                opt = torch.optim.Adam(model.parameters(), lr=0.012)
                meter = EventMeter(device)
                for k in range(args.warm + args.reps):
                    if k == args.warm:
                        meter.reset()
                    with meter.phase("forward", batch, kind="compute"):
                        logits, aux = model(x, select, details=True)
                        loss = sfl_loss(logits, aux, index, label, x)
                    with meter.phase("backward", batch, kind="compute"):
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                    with meter.phase("update", batch, kind="compute"):
                        opt.step()
                # Dedicated single-rep peak delta pass so reset_peak does not perturb timing loops.
                delta_meter = EventMeter(device)
                with delta_meter.phase("forward", batch, kind="compute", reset_peak=True):
                    logits, aux = model(x, select, details=True)
                    loss = sfl_loss(logits, aux, index, label, x)
                with delta_meter.phase("backward", batch, kind="compute", reset_peak=True):
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                with delta_meter.phase("update", batch, kind="compute", reset_peak=True):
                    opt.step()
                delta_summary = delta_meter.summary()
                for phase, rec in meter.summary().items():
                    extra = {}
                    if phase in ("forward", "backward", "update"):
                        extra["cuda_peak_delta_bytes"] = delta_summary[phase].get("max_peak_delta_bytes")
                    emit(shape, batch, "train", name, phase, rec, **extra)
            out[-1]["peak"] = peak_memory(device if device.type == "cuda" else None)
            print(shape, batch, len(out), flush=True)
    uptime_after = _read_uptime()
    meta = _env_metadata(device, args.reps, args.warm, uptime_before, uptime_after)
    with open(args.output, "x") as f:
        json.dump(dict(meta=meta, rows=out), f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
