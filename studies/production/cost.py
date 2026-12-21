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
import sys
import time

import numpy as np
import torch

from clipr_net.board import BoardConfig, RelationalBoard, sfl_loss
from clipr_net.cache import ExactMemo, state_key
from clipr_net.cost import Meter, peak_memory, percentile

SHAPES = {  # name: (channels, height, width, outputs, hidden)
    "six-bit 2x3": (1, 2, 3, 4, 12),
    "3x3 board": (3, 3, 3, 9, 32),
    "9x9 board": (4, 9, 9, 82, 64),
}
FRACTIONS = (None, 0.0, 1 / 16, 1 / 4, 1 / 2)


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


def timed(fn, reps, warm, device):
    """Unmetered wall and CPU time per call. Returns samples (ns) and mean CPU ms."""
    cuda = device.type == "cuda"
    for _ in range(warm):
        fn()
    if cuda:
        torch.cuda.synchronize(device)
    samples, cpu0 = [], time.process_time_ns()
    for _ in range(reps):
        t = time.perf_counter_ns()
        fn()
        if cuda:
            torch.cuda.synchronize(device)
        samples.append(time.perf_counter_ns() - t)
    return samples, (time.process_time_ns() - cpu0) / 1e6 / reps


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
    meta = dict(
        python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor() or "cpu",
        kind=device.type, threads=torch.get_num_threads(), reps=args.reps, warm=args.warm,
    )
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
                samples, cpu = timed(lambda: direct(x), args.reps, args.warm, device)
                emit(shape, batch, "infer", "direct-model", "total", stats(samples, batch), cpu_ms_mean=cpu)
                for label, select in plans:
                    if label != "dense" and label != "certified" and len(select) == 0 and label != "0":
                        continue  # the fraction rounds to no row at this batch size
                    picked = batch if select is None else (
                        int(net(x, "certified", details=True)[1]["rows"].numel()) if label == "certified" else len(select))
                    samples, cpu = timed(lambda: net(x, select), args.reps, args.warm, device)
                    emit(shape, batch, "infer", label, "total", stats(samples, batch), cpu_ms_mean=cpu, selected=picked)
                    meter = Meter(device)
                    for _ in range(args.warm):
                        net(x, select, meter=meter)
                    meter.reset()
                    for _ in range(args.reps):
                        net(x, select, meter=meter)
                    for phase, rec in meter.summary().items():
                        emit(shape, batch, "infer", label, phase, rec, selected=picked)
                # ---- copies between host and device
                if device.type == "cuda":
                    meter = Meter(device)
                    for k in range(args.warm + args.reps):
                        if k == args.warm:
                            meter.reset()
                        with meter.phase("host_to_device", batch):
                            moved = host.to(device)
                        y = net(moved)
                        with meter.phase("device_to_host", batch):
                            y.cpu()
                    for phase, rec in meter.summary().items():
                        if phase != "sync":
                            emit(shape, batch, "copy", "dense", phase, rec)
                # ---- memo: key construction, lookup, and evaluation of the misses only
                boards = host.numpy()
                for hit in (0.0, 0.5, 0.9):
                    memo, meter = ExactMemo(capacity=4 * batch + 8), Meter(device)
                    fresh = iter(range(10**9))

                    def step(record):
                        keys = []
                        n_hit = round(hit * batch)
                        with record.phase("key", batch):
                            for i in range(batch):
                                salt = 0 if i < n_hit else next(fresh) + 1  # a salt makes the key new
                                keys.append(state_key(boards[i], salt))

                        def compute(rows):
                            with record.phase("evaluate", len(rows)):
                                return list(net(x[torch.as_tensor(rows, device=device)]).cpu().numpy())

                        with record.phase("memo", batch):
                            memo.evaluate("v1", keys, compute)

                    for k in range(args.warm + args.reps):
                        if k == args.warm:
                            meter.reset()
                        step(meter)
                    summary = meter.summary()
                    inner = summary.get("evaluate", dict(wall_ms=0.0))["wall_ms"]
                    for phase, rec in summary.items():
                        if phase != "sync":
                            emit(shape, batch, "memo", f"hit {hit:g}", phase, rec)
                    lookup = (summary["memo"]["wall_ms"] - inner) / summary["memo"]["calls"]
                    emit(shape, batch, "memo", f"hit {hit:g}", "lookup_only",
                         dict(calls=summary["memo"]["calls"], rows=summary["memo"]["rows"], mean_ms=lookup))
            # ---- one training step, dense and a quarter of the rows
            index = torch.randint(batch, (outputs, 32), generator=gen).to(device)
            label = torch.randint(2, (outputs, 32), generator=gen).float().to(device)
            for name, select in (("dense", None), ("0.25", order[: max(1, batch // 4)].sort().values)):
                model = RelationalBoard(net.config).to(device)
                opt = torch.optim.Adam(model.parameters(), lr=0.012)
                meter = Meter(device)
                for k in range(args.warm + args.reps):
                    if k == args.warm:
                        meter.reset()
                    with meter.phase("forward", batch):
                        logits, aux = model(x, select, details=True)
                        loss = sfl_loss(logits, aux, index, label, x)
                    with meter.phase("backward", batch):
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                    with meter.phase("update", batch):
                        opt.step()
                for phase, rec in meter.summary().items():
                    emit(shape, batch, "train", name, phase, rec)
            out[-1]["peak"] = peak_memory(device if device.type == "cuda" else None)
            print(shape, batch, len(out), flush=True)
    with open(args.output, "x") as f:
        json.dump(dict(meta=meta, rows=out), f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
