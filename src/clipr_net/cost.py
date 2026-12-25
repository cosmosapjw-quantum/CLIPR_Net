"""Per-phase accounting of wall time, CPU time, calls and rows.

A :class:`Meter` charges each named phase its elapsed time, its process CPU
time, the number of calls and the number of rows it handled. On a CUDA device
the meter synchronizes at both ends of a phase, so queued GPU work is charged
to the phase that queued it; that synchronization is itself a cost of
measuring and is reported under ``sync``. Phase times are inclusive.
On CUDA a phase's wall time, and so its deadline overrun count, includes the
synchronization that closes it.
Sum only the exclusive columns for non-overlapping charges, including sync.
Warm-up is the caller's business:
call :meth:`Meter.reset` after it.

:class:`EventMeter` uses stream-scoped CUDA Events with top-level-only entry
synchronization and separates ``cpu_submit_ms`` from ``cpu_sync_ms``.

``NULL`` is a meter that records nothing. Model code takes ``meter=NULL`` so
that the unmeasured path pays one attribute lookup per phase.
"""

from __future__ import annotations

import math
import numbers
import re
import sys
import time
import warnings
from collections import defaultdict

__all__ = ["NULL", "EventMeter", "Meter", "calibrate_overhead", "peak_memory", "percentile"]

_DEVICE_RE = re.compile(r"(?:cpu|cuda(?::(?:0|[1-9][0-9]*))?)")
_VALID_KINDS = ("compute", "transfer_h2d", "transfer_d2h", "cpu", "overhead")


def _is_real(value):
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _integral_count(value, message="rows must be a nonnegative integer"):
    try:
        if hasattr(value, "shape"):
            if tuple(value.shape) != ():
                raise ValueError(message)
            value = value.item()
    except (TypeError, AttributeError) as error:
        raise ValueError(message) from error
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(message)
    return int(value)


def _validate_deadline(value):
    if value is not None and not (_is_real(value) and math.isfinite(value) and value >= 0):
        raise ValueError("deadline must be finite and nonnegative")
    return value


def _warn_cpu_with_cuda():
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    cuda = getattr(torch_mod, "cuda", None)
    is_initialized = getattr(cuda, "is_initialized", None)
    if callable(is_initialized) and is_initialized():
        warnings.warn(
            "CPU metering cannot observe asynchronous CUDA work or GPU deadline overruns",
            RuntimeWarning,
            stacklevel=3,
        )


def _validate_device(device, *, allow_unavailable_bare_cuda=False):
    if device is None:
        return None
    if isinstance(device, (bool, int)):
        raise ValueError(f"invalid device: {device!r}")
    if isinstance(device, str):
        if not _DEVICE_RE.fullmatch(device):
            raise ValueError(f"invalid device: {device!r}")
        if device == "cpu":
            return None
        idx = None if device == "cuda" else int(device.split(":", 1)[1])
    else:
        import torch

        if not isinstance(device, torch.device):
            raise ValueError(f"invalid device: {device!r}")
        if device.type == "cpu":
            if device.index is not None:
                raise ValueError(f"cpu device cannot have an index: {device!r}")
            return None
        if device.type != "cuda":
            raise ValueError(f"unsupported device: {device!r}")
        if device.index is not None and device.index < 0:
            raise ValueError(f"invalid cuda device index: {device!r}")
        idx = device.index

    import torch

    if idx is not None:
        if not torch.cuda.is_available() or idx >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {device!r} is not available")
        return torch.device("cuda", idx)
    if torch.cuda.is_available():
        cur = torch.cuda.current_device()
        if type(cur) is not int or not (0 <= cur < torch.cuda.device_count()):
            raise ValueError(f"invalid current CUDA device index: {cur!r}")
        return torch.device("cuda", cur)
    if allow_unavailable_bare_cuda:
        return "cuda"
    raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")


def percentile(sorted_values, q):
    """Nearest-rank percentile of an ascending list. ``q`` in (0, 100].

    Other ``q`` raise ``ValueError``.
    """
    if not (_is_real(q) and 0 < q <= 100):
        raise ValueError("percentile rank must be in (0, 100]")
    if not sorted_values:
        return float("nan")
    k = max(0, -(-len(sorted_values) * q // 100) - 1)
    return sorted_values[int(k)]


def peak_memory(device=None):
    """Process high-water RSS in bytes and, on CUDA, the allocator's peak.

    ``rss_bytes`` is ``None`` on a platform without the ``resource`` module."""
    resolved = _validate_device(device, allow_unavailable_bare_cuda=False)
    try:  # imported here: the meter, and every module that takes one, must import where the probe cannot run
        import resource
    except ImportError:
        rss = None
    else:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss = peak if sys.platform == "darwin" else peak * 1024  # bytes on macOS, kibibytes on Linux
    out = {"rss_bytes": rss}
    if resolved is not None:
        import torch

        out["cuda_bytes"] = int(torch.cuda.max_memory_allocated(resolved))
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

    Spans exit in last-in, first-out order and each span is entered once.
    A ``with meter.phase(...)`` block guarantees both only when one thread uses
    the meter and no yield or await occurs while the block is open. Any other
    use, including a span held open across a yield or await or a meter shared
    between threads, is unsupported and is not detected. ``rows`` is a
    nonnegative integer.

    ``keep`` bounds the prefix retained for quantiles per phase. Supply a
    deadline at construction for exact overrun counts with bounded storage.
    CPU is process time. Unmetered work still needs an outer budget clock.
    """

    def __init__(self, device=None, keep=100000, *, deadline_ms=None):
        if type(keep) is not int or keep < 1:
            raise ValueError("keep must be a positive integer")
        self.device = _validate_device(device, allow_unavailable_bare_cuda=True)
        if device is not None and self.device is None:
            _warn_cpu_with_cuda()
        self.keep = keep
        self._deadline_ms = self._deadline(deadline_ms)
        self._stack = []
        self.reset()

    @staticmethod
    def _deadline(value):
        return _validate_deadline(value)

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
        return _Span(self, name, _integral_count(rows))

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


class _EventSpan:
    __slots__ = (
        "meter",
        "name",
        "rows",
        "kind",
        "req_stream",
        "reset_peak",
        "_state",
        "is_top",
        "parent",
        "stream",
        "ev_start",
        "ev_end",
        "t_wall0",
        "c_submit0",
        "host_enqueue_ns",
        "cpu_submit_ns",
        "wall_ns",
        "sync_entry_ns",
        "sync_exit_ns",
        "cpu_sync_ns",
        "child_wall_ns",
        "child_cpu_submit_ns",
        "child_gpu_ms",
        "peak_before",
        "peak_delta_bytes",
        "_tree_spans",
        "_cuda_children",
    )

    def __init__(self, meter, name, rows, kind, stream, reset_peak):
        self.meter = meter
        self.name = name
        self.rows = rows
        self.kind = kind
        self.req_stream = stream
        self.reset_peak = reset_peak
        self._state = 0
        self.is_top = False
        self.parent = None
        self.stream = None
        self.ev_start = None
        self.ev_end = None
        self.t_wall0 = 0
        self.c_submit0 = 0
        self.host_enqueue_ns = 0
        self.cpu_submit_ns = 0
        self.wall_ns = 0
        self.sync_entry_ns = 0
        self.sync_exit_ns = 0
        self.cpu_sync_ns = 0
        self.child_wall_ns = 0
        self.child_cpu_submit_ns = 0
        self.child_gpu_ms = 0.0
        self.peak_before = None
        self.peak_delta_bytes = None
        self._tree_spans = []
        self._cuda_children = []

    def __enter__(self):
        if self._state != 0:
            raise RuntimeError("span already entered")
        self.is_top = not self.meter._stack
        if self.meter.device is not None:
            import torch

            self.stream = (
                self.req_stream
                if self.req_stream is not None
                else torch.cuda.current_stream(self.meter.device)
            )
            if self.is_top and self.meter.sync_top_level_entry:
                e0, ec0 = time.perf_counter_ns(), time.process_time_ns()
                self.stream.synchronize()
                self.sync_entry_ns = time.perf_counter_ns() - e0
                entry_cpu_sync_ns = time.process_time_ns() - ec0
                self.meter._add_entry_sync(self.sync_entry_ns, entry_cpu_sync_ns)
            if self.reset_peak:
                torch.cuda.reset_peak_memory_stats(self.meter.device)
                self.peak_before = int(torch.cuda.memory_allocated(self.meter.device))
            else:
                self.peak_before = int(torch.cuda.max_memory_allocated(self.meter.device))
            if self.kind != "cpu":
                self.ev_start = torch.cuda.Event(enable_timing=True)
                self.ev_end = torch.cuda.Event(enable_timing=True)
                self.ev_start.record(self.stream)
        self._state = 1
        self.meter._stack.append(self)
        self.t_wall0 = time.perf_counter_ns()
        self.c_submit0 = time.process_time_ns()
        return self

    def __exit__(self, *exc):
        if self._state != 1:
            raise RuntimeError("span is not active")
        if not self.meter._stack or self.meter._stack[-1] is not self:
            raise RuntimeError("spans must exit in LIFO order")
        t_body_end = time.perf_counter_ns()
        c_body_end = time.process_time_ns()
        self.host_enqueue_ns = t_body_end - self.t_wall0
        self.cpu_submit_ns = c_body_end - self.c_submit0
        self.wall_ns = self.host_enqueue_ns

        if self.meter.device is not None:
            import torch

            if self.ev_end is not None:
                self.ev_end.record(self.stream)
            peak_after = int(torch.cuda.max_memory_allocated(self.meter.device))
            self.peak_delta_bytes = max(0, peak_after - self.peak_before)

        if self.is_top:
            synced = False
            try:
                if self.meter.device is not None:
                    ts0, cs0 = time.perf_counter_ns(), time.process_time_ns()
                    if self.ev_end is not None:
                        self.ev_end.synchronize()
                    for child in self._cuda_children:
                        if self.ev_end is None or child.stream != self.stream:
                            child.ev_end.synchronize()
                    t_wall_end, c_sync_end = time.perf_counter_ns(), time.process_time_ns()
                    self.sync_exit_ns = t_wall_end - ts0
                    self.cpu_sync_ns = c_sync_end - cs0
                    self.wall_ns = t_wall_end - self.t_wall0
                synced = True
            finally:
                self.meter._stack.pop()
                self._state = 2
            if synced:
                for sp in self._tree_spans:
                    self.meter._finalize_span(sp)
                self.meter._finalize_span(self)
        else:
            self.meter._stack.pop()
            self._state = 2
            parent = self.meter._stack[-1]
            self.parent = parent
            parent.child_wall_ns += self.wall_ns
            parent.child_cpu_submit_ns += self.cpu_submit_ns
            top = self.meter._stack[0]
            top._tree_spans.append(self)
            if self.ev_end is not None:
                top._cuda_children.append(self)
        return False


class EventMeter:
    """Stream-scoped CUDA Event meter with top-level-only entry sync.

    Spans exit in last-in, first-out order and each span is entered once;
    violations raise ``RuntimeError``. ``keep`` bounds per-phase retained wall
    and GPU sample prefixes while preserving exact ``calls``, ``max_ms``,
    ``wall_over``, and ``gpu_over``.

    Keeping ``sync_top_level_entry=True`` drains prior work on the active
    stream before top-level timing. Setting ``sync_top_level_entry=False``
    leaks prior unmetered GPU wait into ``wall_ms`` and ``sync_exit_ms`` while
    ``gpu_event_ms`` stays clean for the span's own events.

    ``reset_peak=True`` calls ``torch.cuda.reset_peak_memory_stats`` on the
    device, which is device-global: calling it inside a nested span resets the
    enclosing span's high-water mark too.
    """

    def __init__(self, device="cuda", keep=100000, *, sync_top_level_entry=True, deadline_ms=None):
        if type(keep) is not int or keep < 1:
            raise ValueError("keep must be a positive integer")
        if type(sync_top_level_entry) is not bool:
            raise ValueError("sync_top_level_entry must be a bool")
        self.device = _validate_device(device, allow_unavailable_bare_cuda=False)
        if device is not None and self.device is None:
            _warn_cpu_with_cuda()
        self.keep = keep
        self.sync_top_level_entry = sync_top_level_entry
        self._deadline_ms = _validate_deadline(deadline_ms)
        self._stack = []
        self.reset()

    def reset(self):
        if self._stack:
            raise RuntimeError("cannot reset inside a phase")
        self._kinds = {}
        self._wall = defaultdict(list)
        self._gpu = defaultdict(list)
        self._calls = defaultdict(int)
        self._rows = defaultdict(int)
        self._wall_total = defaultdict(int)
        self._wall_max = defaultdict(int)
        self._excl_wall_total = defaultdict(int)
        self._host_enqueue_total = defaultdict(int)
        self._cpu_submit_total = defaultdict(int)
        self._excl_cpu_submit_total = defaultdict(int)
        self._cpu_sync_total = defaultdict(int)
        self._gpu_event_total = defaultdict(float)
        self._excl_gpu_event_total = defaultdict(float)
        self._sync_entry_total = defaultdict(int)
        self._sync_exit_total = defaultdict(int)
        self._overlap_total = defaultdict(float)
        self._cpu_only_est_total = defaultdict(float)
        self._gpu_tail_est_total = defaultdict(float)
        self._max_peak_delta = {}
        self._wall_over = defaultdict(int)
        self._gpu_over = defaultdict(int)

    def phase(self, name, rows=0, *, kind="compute", stream=None, reset_peak=False):
        if name in ("sync", "entry_sync"):
            raise ValueError("sync and entry_sync are reserved")
        count = _integral_count(rows)
        if kind not in _VALID_KINDS:
            raise ValueError(f"kind must be one of {_VALID_KINDS}")
        if type(reset_peak) is not bool:
            raise ValueError("reset_peak must be a bool")
        if stream is not None and self.device is not None and getattr(stream, "device", None) != self.device:
            raise ValueError("stream device must match meter device")
        return _EventSpan(self, name, count, kind, stream, reset_peak)

    def _add_entry_sync(self, wall_ns, cpu_sync_ns):
        name = "entry_sync"
        self._kinds[name] = "overhead"
        samples = self._wall[name]
        if len(samples) < self.keep:
            samples.append(wall_ns)
            self._gpu[name].append(0.0)
        self._calls[name] += 1
        self._wall_total[name] += wall_ns
        self._wall_max[name] = max(self._wall_max[name], wall_ns)
        self._excl_wall_total[name] += wall_ns
        self._cpu_sync_total[name] += cpu_sync_ns
        self._sync_entry_total[name] += wall_ns
        if self._deadline_ms is not None and wall_ns > self._deadline_ms * 1e6:
            self._wall_over[name] += 1

    def _finalize_span(self, sp):
        name = sp.name
        self._kinds[name] = sp.kind
        gpu_ms = max(0.0, float(sp.ev_start.elapsed_time(sp.ev_end))) if sp.ev_end is not None else 0.0
        excl_gpu_ms = max(0.0, gpu_ms - sp.child_gpu_ms)
        if (
            sp.parent is not None
            and sp.ev_end is not None
            and sp.parent.ev_end is not None
            and sp.stream == sp.parent.stream
        ):
            sp.parent.child_gpu_ms += gpu_ms

        wall_ms = sp.wall_ns / 1e6
        host_enqueue_ms = sp.host_enqueue_ns / 1e6
        if sp.is_top:
            overlap_ms = max(0.0, host_enqueue_ms + gpu_ms - wall_ms)
            cpu_only_est_ms = max(0.0, host_enqueue_ms - overlap_ms)
            gpu_tail_est_ms = max(0.0, wall_ms - host_enqueue_ms)
        else:
            overlap_ms = 0.0
            cpu_only_est_ms = 0.0
            gpu_tail_est_ms = 0.0

        samples = self._wall[name]
        if len(samples) < self.keep:
            samples.append(sp.wall_ns)
            self._gpu[name].append(gpu_ms)
        self._calls[name] += 1
        self._rows[name] += sp.rows
        self._wall_total[name] += sp.wall_ns
        self._wall_max[name] = max(self._wall_max[name], sp.wall_ns)
        self._excl_wall_total[name] += max(0, sp.wall_ns - sp.child_wall_ns)
        self._host_enqueue_total[name] += sp.host_enqueue_ns
        self._cpu_submit_total[name] += sp.cpu_submit_ns
        self._excl_cpu_submit_total[name] += max(0, sp.cpu_submit_ns - sp.child_cpu_submit_ns)
        self._cpu_sync_total[name] += sp.cpu_sync_ns
        self._gpu_event_total[name] += gpu_ms
        self._excl_gpu_event_total[name] += excl_gpu_ms
        self._sync_entry_total[name] += sp.sync_entry_ns
        self._sync_exit_total[name] += sp.sync_exit_ns
        self._overlap_total[name] += overlap_ms
        self._cpu_only_est_total[name] += cpu_only_est_ms
        self._gpu_tail_est_total[name] += gpu_tail_est_ms
        if sp.peak_delta_bytes is not None:
            prev = self._max_peak_delta.get(name, 0)
            self._max_peak_delta[name] = max(prev, sp.peak_delta_bytes)
        if self._deadline_ms is not None:
            if sp.wall_ns > self._deadline_ms * 1e6:
                self._wall_over[name] += 1
            if gpu_ms > self._deadline_ms:
                self._gpu_over[name] += 1

    def summary(self, deadline_ms=None):
        """One record per phase, in milliseconds, with bounded sample quantiles."""
        deadline_ms = self._deadline_ms if deadline_ms is None else _validate_deadline(deadline_ms)
        out = {}
        for name, samples in self._wall.items():
            ordered = sorted(samples)
            total = self._wall_total[name]
            excl_wall_ms = self._excl_wall_total[name] / 1e6
            cpu_submit_ms = self._cpu_submit_total[name] / 1e6
            excl_cpu_submit_ms = self._excl_cpu_submit_total[name] / 1e6
            cpu_sync_ms = self._cpu_sync_total[name] / 1e6
            rec = dict(
                kind=self._kinds[name],
                calls=self._calls[name],
                retained=len(ordered),
                truncated=len(ordered) < self._calls[name],
                rows=self._rows[name],
                wall_ms=total / 1e6,
                excl_wall_ms=excl_wall_ms,
                exclusive_wall_ms=excl_wall_ms,
                host_enqueue_ms=self._host_enqueue_total[name] / 1e6,
                cpu_submit_ms=cpu_submit_ms,
                excl_cpu_submit_ms=excl_cpu_submit_ms,
                cpu_sync_ms=cpu_sync_ms,
                cpu_ms=cpu_submit_ms + cpu_sync_ms,
                exclusive_cpu_ms=excl_cpu_submit_ms + cpu_sync_ms,
                gpu_event_ms=self._gpu_event_total[name],
                excl_gpu_event_ms=self._excl_gpu_event_total[name],
                sync_entry_ms=self._sync_entry_total[name] / 1e6,
                sync_exit_ms=self._sync_exit_total[name] / 1e6,
                overlap_ms=self._overlap_total[name],
                cpu_only_est_ms=self._cpu_only_est_total[name],
                gpu_tail_est_ms=self._gpu_tail_est_total[name],
                p50_ms=percentile(ordered, 50) / 1e6,
                p95_ms=percentile(ordered, 95) / 1e6,
                p99_ms=percentile(ordered, 99) / 1e6,
                max_ms=self._wall_max[name] / 1e6,
            )
            if self._rows[name] and total:
                rec["rows_per_s"] = self._rows[name] / (total / 1e9)
            if name in self._max_peak_delta:
                rec["max_peak_delta_bytes"] = self._max_peak_delta[name]
            if deadline_ms is not None:
                rec["deadline_ms"] = deadline_ms
                wall_retained_over = sum(s > deadline_ms * 1e6 for s in ordered)
                gpu_retained_over = sum(g > deadline_ms for g in self._gpu[name])
                rec["retained_over"] = wall_retained_over
                if deadline_ms == self._deadline_ms:
                    rec["wall_over"] = self._wall_over[name]
                    rec["gpu_over"] = self._gpu_over[name]
                    rec["over"] = self._wall_over[name]
                else:
                    rec["wall_over"] = None if rec["truncated"] else wall_retained_over
                    rec["gpu_over"] = None if rec["truncated"] else gpu_retained_over
                    rec["over"] = rec["wall_over"]
            out[name] = rec
        return out

    def equal_compute_totals(self):
        """Aggregate exclusive GPU, CPU submit, sync spin and wall totals.

        ``total_excl_wall_ms`` sums exclusive wall time across measured
        (non-``entry_sync``) phases in integer nanoseconds, so it telescopes
        to top-level ``wall_ms`` without adding prior unmetered stream drain.
        Top-level entry drain wall time is reported separately in
        ``sync_entry_ms`` (and its CPU spin time is included in
        ``cpu_sync_spin_ms``).
        """
        s = self.summary()
        entry = s.get("entry_sync")
        entry_wall = entry["wall_ms"] if entry is not None else 0.0
        total_excl_wall_ns = sum(
            ns for n, ns in self._excl_wall_total.items() if n != "entry_sync"
        )
        return dict(
            compute_gpu_ms=sum(r["excl_gpu_event_ms"] for n, r in s.items() if n != "entry_sync" and r["kind"] == "compute"),
            transfer_h2d_gpu_ms=sum(r["excl_gpu_event_ms"] for n, r in s.items() if n != "entry_sync" and r["kind"] == "transfer_h2d"),
            transfer_d2h_gpu_ms=sum(r["excl_gpu_event_ms"] for n, r in s.items() if n != "entry_sync" and r["kind"] == "transfer_d2h"),
            cpu_submit_ms=sum(r["excl_cpu_submit_ms"] for n, r in s.items() if n != "entry_sync"),
            cpu_sync_spin_ms=sum(r["cpu_sync_ms"] for r in s.values()),
            sync_entry_ms=entry_wall,
            sync_exit_ms=sum(r["sync_exit_ms"] for n, r in s.items() if n != "entry_sync"),
            total_excl_wall_ms=total_excl_wall_ns / 1e6,
        )


def calibrate_overhead(device="cuda", reps=200, warm=20):
    """Measure median synchronization, event-pair and tiny-launch overhead (ms)."""
    resolved = _validate_device(device, allow_unavailable_bare_cuda=False)
    if type(reps) is not int or reps < 1:
        raise ValueError("reps must be a positive integer")
    if type(warm) is not int or warm < 0:
        raise ValueError("warm must be a nonnegative integer")
    if resolved is None:
        return dict(sync_empty_ms=0.0, event_pair_record_ms=0.0, event_pair_sync_ms=0.0, tiny_launch_ms=0.0)

    import torch

    stream = torch.cuda.Stream(device=resolved)
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    buf = torch.zeros(1, device=resolved)

    with torch.cuda.stream(stream):
        for _ in range(warm):
            stream.synchronize()
            e0.record(stream)
            e1.record(stream)
            e1.synchronize()
            buf.add_(1.0)
        stream.synchronize()

        sync_samples = []
        for _ in range(reps):
            t0 = time.perf_counter_ns()
            stream.synchronize()
            sync_samples.append((time.perf_counter_ns() - t0) / 1e6)

        rec_samples = []
        for _ in range(reps):
            t0 = time.perf_counter_ns()
            e0.record(stream)
            e1.record(stream)
            rec_samples.append((time.perf_counter_ns() - t0) / 1e6)
            e1.synchronize()

        pair_sync_samples = []
        for _ in range(reps):
            t0 = time.perf_counter_ns()
            e0.record(stream)
            e1.record(stream)
            e1.synchronize()
            pair_sync_samples.append((time.perf_counter_ns() - t0) / 1e6)

        tiny_samples = []
        for _ in range(reps):
            e0.record(stream)
            buf.add_(1.0)
            e1.record(stream)
            e1.synchronize()
            tiny_samples.append(max(0.0, float(e0.elapsed_time(e1))))

    stream.synchronize()
    return dict(
        sync_empty_ms=float(percentile(sorted(sync_samples), 50)),
        event_pair_record_ms=float(percentile(sorted(rec_samples), 50)),
        event_pair_sync_ms=float(percentile(sorted(pair_sync_samples), 50)),
        tiny_launch_ms=float(percentile(sorted(tiny_samples), 50)),
    )
