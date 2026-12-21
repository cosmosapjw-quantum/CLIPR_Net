"""Per-phase accounting of wall time, CPU time, calls and rows.

A :class:`Meter` charges each named phase its elapsed time, its process CPU
time, the number of calls and the number of rows it handled. On a CUDA device
the meter synchronizes at both ends of a phase, so queued GPU work is charged
to the phase that queued it; that synchronization is itself a cost of
measuring and is reported under ``sync``. Phase times are inclusive.
Sum only the exclusive columns for non-overlapping charges, including sync.
Warm-up is the caller's business:
call :meth:`Meter.reset` after it.

``NULL`` is a meter that records nothing. Model code takes ``meter=NULL`` so
that the unmeasured path pays one attribute lookup per phase.
"""

from __future__ import annotations

import math
import sys
import time
from collections import defaultdict

__all__ = ["NULL", "Meter", "peak_memory", "percentile"]


def percentile(sorted_values, q):
    """Nearest-rank percentile of an ascending list. ``q`` in (0, 100]."""
    if not sorted_values:
        return float("nan")
    k = max(0, -(-len(sorted_values) * q // 100) - 1)
    return sorted_values[int(k)]


def peak_memory(device=None):
    """Process high-water RSS in bytes and, on CUDA, the allocator's peak.

    ``rss_bytes`` is ``None`` on a platform without the ``resource`` module."""
    try:  # imported here: the meter, and every module that takes one, must import where the probe cannot run
        import resource
    except ImportError:
        rss = None
    else:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss = peak if sys.platform == "darwin" else peak * 1024  # bytes on macOS, kibibytes on Linux
    out = {"rss_bytes": rss}
    if device is not None and str(device).startswith("cuda"):
        import torch

        out["cuda_bytes"] = int(torch.cuda.max_memory_allocated(device))
    return out


class _Null:
    __slots__ = ()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _NullMeter:
    __slots__ = ()
    _span = _Null()

    def phase(self, name, rows=0):
        return self._span

    def __bool__(self):
        return False


NULL = _NullMeter()


class _Span:
    __slots__ = ("meter", "name", "rows", "wall", "cpu", "child_wall", "child_cpu")

    def __init__(self, meter, name, rows):
        self.meter, self.name, self.rows = meter, name, rows

    def __enter__(self):
        self.meter._sync()
        self.child_wall = self.child_cpu = 0
        self.meter._stack.append(self)
        self.wall, self.cpu = time.perf_counter_ns(), time.process_time_ns()
        return self

    def __exit__(self, *exc):
        try:
            self.meter._sync()
        finally:
            wall = time.perf_counter_ns() - self.wall
            cpu = time.process_time_ns() - self.cpu
            self.meter._stack.pop()
            self.meter._add(self.name, wall, cpu, self.rows, self.child_wall, self.child_cpu)
        return False


class Meter:
    """One meter per serial execution, supporting nested spans.

    ``keep`` bounds the prefix retained for quantiles per phase. Supply a
    deadline at construction for exact overrun counts with bounded storage.
    CPU is process time. Unmetered work still needs an outer budget clock.
    """

    def __init__(self, device=None, keep=100000, *, deadline_ms=None):
        if type(keep) is not int or keep < 1:
            raise ValueError("keep must be a positive integer")
        self.device = None if device is None or not str(device).startswith("cuda") else device
        self.keep = keep
        self._deadline_ms = self._deadline(deadline_ms)
        self._stack = []
        self.reset()

    @staticmethod
    def _deadline(value):
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError("deadline must be finite and nonnegative")
        return value

    def reset(self):
        if self._stack:
            raise RuntimeError("cannot reset inside a phase")
        self.wall = defaultdict(list)
        self.wall_total = defaultdict(int)
        self.wall_max = defaultdict(int)
        self.over = defaultdict(int)
        self.exclusive_wall = defaultdict(int)
        self.exclusive_cpu = defaultdict(int)
        self.cpu = defaultdict(int)
        self.rows = defaultdict(int)
        self.calls = defaultdict(int)

    def phase(self, name, rows=0):
        if name == "sync":
            raise ValueError("sync is reserved for device synchronization")
        return _Span(self, name, int(rows))

    def _sync(self):
        if self.device is not None:
            import torch

            t, c = time.perf_counter_ns(), time.process_time_ns()
            torch.cuda.synchronize(self.device)
            self._add("sync", time.perf_counter_ns() - t, time.process_time_ns() - c, 0)

    def _add(self, name, wall, cpu, rows, child_wall=0, child_cpu=0):
        if self._stack:
            self._stack[-1].child_wall += wall
            self._stack[-1].child_cpu += cpu
        samples = self.wall[name]
        if len(samples) < self.keep:
            samples.append(wall)
        self.wall_total[name] += wall
        self.wall_max[name] = max(self.wall_max[name], wall)
        self.exclusive_wall[name] += wall - child_wall
        self.exclusive_cpu[name] += cpu - child_cpu
        if self._deadline_ms is not None and wall > self._deadline_ms * 1e6:
            self.over[name] += 1
        self.cpu[name] += cpu
        self.rows[name] += rows
        self.calls[name] += 1

    def summary(self, deadline_ms=None):
        """One record per phase, in milliseconds. Quantiles describe the retained
        prefix. ``over`` is an all-call count, or None if a post-hoc deadline
        cannot be evaluated after truncation. ``retained_over`` is prefix only.
        """
        deadline_ms = self._deadline_ms if deadline_ms is None else self._deadline(deadline_ms)
        out = {}
        for name, samples in self.wall.items():
            ordered = sorted(samples)
            total = self.wall_total[name]
            rec = dict(
                calls=self.calls[name],
                retained=len(ordered),
                truncated=len(ordered) < self.calls[name],
                rows=self.rows[name],
                wall_ms=total / 1e6,
                cpu_ms=self.cpu[name] / 1e6,
                exclusive_wall_ms=self.exclusive_wall[name] / 1e6,
                exclusive_cpu_ms=self.exclusive_cpu[name] / 1e6,
                p50_ms=percentile(ordered, 50) / 1e6,
                p95_ms=percentile(ordered, 95) / 1e6,
                p99_ms=percentile(ordered, 99) / 1e6,
                max_ms=self.wall_max[name] / 1e6,
            )
            if self.rows[name] and total:
                rec["rows_per_s"] = self.rows[name] / (total / 1e9)
            if deadline_ms is not None:
                rec["deadline_ms"] = deadline_ms
                rec["retained_over"] = sum(s > deadline_ms * 1e6 for s in ordered)
                if deadline_ms == self._deadline_ms:
                    rec["over"] = self.over[name]
                else:
                    rec["over"] = None if rec["truncated"] else rec["retained_over"]
            out[name] = rec
        return out
