"""Per-phase accounting of wall time, CPU time, calls and rows.

A :class:`Meter` charges each named phase its elapsed time, its process CPU
time, the number of calls and the number of rows it handled. On a CUDA device
the meter synchronizes at both ends of a phase, so queued GPU work is charged
to the phase that queued it; that synchronization is itself a cost of
measuring and is reported under ``sync``. Warm-up is the caller's business:
call :meth:`Meter.reset` after it.

``NULL`` is a meter that records nothing. Model code takes ``meter=NULL`` so
that the unmeasured path pays one attribute lookup per phase.
"""

from __future__ import annotations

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
    __slots__ = ("meter", "name", "rows", "wall", "cpu")

    def __init__(self, meter, name, rows):
        self.meter, self.name, self.rows = meter, name, rows

    def __enter__(self):
        self.meter._sync()
        self.wall, self.cpu = time.perf_counter_ns(), time.process_time_ns()
        return self

    def __exit__(self, *exc):
        self.meter._sync()
        wall = time.perf_counter_ns() - self.wall
        self.meter._add(self.name, wall, time.process_time_ns() - self.cpu, self.rows)
        return False


class Meter:
    """Accumulates phases. ``device`` set to a CUDA device turns on synchronization."""

    def __init__(self, device=None, keep=100000):
        self.device = None if device is None or not str(device).startswith("cuda") else device
        self.keep = keep
        self.reset()

    def reset(self):
        self.wall = defaultdict(list)
        self.cpu = defaultdict(int)
        self.rows = defaultdict(int)
        self.calls = defaultdict(int)

    def phase(self, name, rows=0):
        return _Span(self, name, int(rows))

    def _sync(self):
        if self.device is not None:
            import torch

            t = time.perf_counter_ns()
            torch.cuda.synchronize(self.device)
            self._add("sync", time.perf_counter_ns() - t, 0, 0)

    def _add(self, name, wall, cpu, rows):
        samples = self.wall[name]
        if len(samples) < self.keep:
            samples.append(wall)
        self.cpu[name] += cpu
        self.rows[name] += rows
        self.calls[name] += 1

    def summary(self, deadline_ms=None):
        """One record per phase. Times in milliseconds. ``over`` counts calls above
        ``deadline_ms`` among the kept samples."""
        out = {}
        for name, samples in self.wall.items():
            ordered = sorted(samples)
            total = sum(ordered)
            rec = dict(
                calls=self.calls[name],
                rows=self.rows[name],
                wall_ms=total / 1e6,
                cpu_ms=self.cpu[name] / 1e6,
                p50_ms=percentile(ordered, 50) / 1e6,
                p95_ms=percentile(ordered, 95) / 1e6,
                p99_ms=percentile(ordered, 99) / 1e6,
                max_ms=ordered[-1] / 1e6,
            )
            if self.rows[name] and total:
                rec["rows_per_s"] = self.rows[name] / (total / 1e9)
            if deadline_ms is not None:
                rec["over"] = sum(s > deadline_ms * 1e6 for s in ordered)
            out[name] = rec
        return out
