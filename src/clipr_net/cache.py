"""Exact memoization and licensed reuse are different mechanisms. Both live here.

:class:`ExactMemo`
    Returns the stored output of the same model version on the same input and
    legal set. A hit is the value an earlier evaluation produced, so decisions
    with and without the memo are the same. It carries no statistical claim.

:class:`TransferReuse`
    Returns an earlier decision under a different model version. That is a
    transplant, not a memo. It is off without explicit consent, it is served
    only while a :class:`clipr_net.gate.MismatchMonitor` holds a licence earned
    on the selected population, and it is withdrawn at once on an alarm.
"""

from __future__ import annotations

import math
import numbers
from collections import OrderedDict
from copy import deepcopy

import numpy as np

from .contract import ContractError

__all__ = ["CacheCorrupt", "ExactMemo", "TransferReuse", "state_key"]


class CacheCorrupt(RuntimeError):
    """A verified hit disagreed with a fresh evaluation. Drop the cache and go direct."""


def state_key(*parts):
    """Canonical bytes of plain arrays, bytes, strings and integers.

    Array values use logical C order, including rank zero. Unsupported dtypes
    are rejected because dtype.str alone cannot describe their semantics.
    Integers outside arrays are keyed by mathematical value.
    """
    out = []
    for p in parts:
        if hasattr(p, "detach"):
            try:
                p = p.detach().cpu().numpy()
            except Exception as exc:
                raise ContractError(f"cannot convert {type(p).__name__} to a numpy array for key") from exc
        if isinstance(p, np.ndarray):
            if (type(p) is not np.ndarray or p.dtype.hasobject or p.dtype.fields is not None
                    or p.dtype.metadata is not None or p.dtype.kind not in "biufcMmSU"):
                raise ContractError("key requires a plain array with a primitive dtype")
            out.append(f"a{p.dtype.str}{p.shape}".encode() + p.tobytes(order="C"))
        elif isinstance(p, bytes):
            out.append(b"b" + p)
        elif isinstance(p, str):
            try:
                encoded = p.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise ContractError("string key must be valid UTF-8") from exc
            out.append(b"s" + encoded)
        elif isinstance(p, (int, np.integer)) and not isinstance(p, bool):
            out.append(b"i%d" % int(p))
        else:
            raise ContractError(f"cannot key a {type(p).__name__}")
    return b"\x1f".join(len(o).to_bytes(8, "little") + o for o in out)


def _real_same_scalar(x, y):
    if x == y:
        return True
    return (
        isinstance(x, (float, np.floating))
        and isinstance(y, (float, np.floating))
        and math.isnan(x)
        and math.isnan(y)
    )


def _torch_real_same(a, b):
    return bool(((a == b) | (a.isnan() & b.isnan())).all())


def _same(a, b):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)
                and a.dtype == b.dtype and a.shape == b.shape):
            return False
        if a.dtype.kind == "c":
            return (np.array_equal(a.real, b.real, equal_nan=True)
                    and np.array_equal(a.imag, b.imag, equal_nan=True))
        if a.dtype.kind == "f":
            return np.array_equal(a, b, equal_nan=True)
        return np.array_equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if hasattr(a, "detach") and hasattr(a, "equal"):
        if not (hasattr(b, "detach") and hasattr(b, "equal")):
            return False
        if a.device != b.device or a.dtype != b.dtype or a.shape != b.shape:
            return False
        if a.is_complex():
            return _torch_real_same(a.real, b.real) and _torch_real_same(a.imag, b.imag)
        if a.is_floating_point():
            return _torch_real_same(a, b)
        return bool(a.equal(b))
    if isinstance(a, (complex, np.complexfloating)) or isinstance(b, (complex, np.complexfloating)):
        if (isinstance(a, (complex, np.complexfloating, numbers.Real))
                and isinstance(b, (complex, np.complexfloating, numbers.Real))):
            return _real_same_scalar(a.real, b.real) and _real_same_scalar(a.imag, b.imag)
        return a == b
    return _real_same_scalar(a, b)


def _normalize_device(device):
    if device is None:
        return None
    if isinstance(device, (bool, int)):
        raise ContractError("device must be a device string or torch.device")
    if isinstance(device, str):
        if not device or device != device.strip() or device != device.lower():
            raise ContractError(f"invalid device specification {device!r}")
    import torch

    try:
        dev = torch.device(device)
    except (ValueError, TypeError, RuntimeError) as exc:
        raise ContractError(f"invalid device specification {device!r}") from exc
    if dev.type == "cuda":
        return f"{dev.type}:{0 if dev.index is None else dev.index}"
    return str(dev)


def _normalize_dtype(dtype):
    if dtype is None:
        return None
    if isinstance(dtype, str):
        if not dtype.strip():
            raise ContractError("dtype must be a nonempty string or dtype object")
        return dtype
    if isinstance(dtype, np.dtype):
        return str(dtype)
    if isinstance(dtype, (bool, int, float, complex, bytes)):
        raise ContractError(f"invalid dtype specification {dtype!r}")
    import torch

    if isinstance(dtype, torch.dtype):
        return str(dtype)
    raise ContractError(f"invalid dtype specification {type(dtype).__name__}")


def _normalize_precision(precision):
    if precision is None:
        return None
    if not isinstance(precision, str) or not precision.strip():
        raise ContractError("precision must be a nonempty string")
    return precision


def _capture_cuda_precision():
    import torch

    cudnn = torch.backends.cudnn
    matmul = torch.backends.cuda.matmul
    conv = (
        cudnn.conv.fp32_precision
        if hasattr(cudnn, "conv")
        else getattr(cudnn, "allow_tf32", None)
    )
    mm = (
        matmul.fp32_precision
        if hasattr(matmul, "fp32_precision")
        else getattr(matmul, "allow_tf32", None)
    )
    return f"conv={conv}|matmul={mm}"


def _normalize_env(device, dtype, precision):
    dev_tag = _normalize_device(device)
    dtype_tag = _normalize_dtype(dtype)
    if precision is None:
        prec_tag = _capture_cuda_precision() if (dev_tag is not None and dev_tag.startswith("cuda:")) else None
    else:
        prec_tag = _normalize_precision(precision)
    return (dev_tag, dtype_tag, prec_tag)


def _snapshot(value):
    """Separate ownership even on duplicate keys and writable array views."""
    result = deepcopy(value)
    if isinstance(result, np.ndarray):
        result.setflags(write=False)
    return result


class ExactMemo:
    """Bounded memo of a deterministic evaluation, keyed by model version and input.

    The ``version`` string is the model's identity (alongside optional device,
    dtype and precision tags). Weights changed in place or loaded under the same
    version return stale entries; use a new version or ``drop()`` after any change.

    capacity   entries kept, least recently used evicted first
    verify     probability that a hit is recomputed and compared
    digest     optional map from key bytes to a shorter key. The full key is
               stored and compared on every hit, so a digest collision is a miss.
    device     optional device tag binding (or per-call slot separation when unbound)
    dtype      optional dtype tag binding (or per-call slot separation when unbound)
    precision  optional precision tag binding; captured from PyTorch FP32 flags
               for CUDA when omitted

    Outputs must support independent deep copies. Store inference values,
    not autograd graphs. Returned rows never own the cache's backing storage.
    """

    def __init__(self, capacity=65536, verify=0.0, seed=0, digest=None, same=_same,
                 *, device=None, dtype=None, precision=None):
        if not (isinstance(capacity, int) and capacity >= 1 and 0 <= verify <= 1):
            raise ContractError("capacity must be positive and verify a probability")
        self.capacity, self.verify = capacity, verify
        self._digest, self._same = digest, same
        self._env = (
            None if (device is None and dtype is None and precision is None)
            else _normalize_env(device, dtype, precision)
        )
        self._rng = np.random.default_rng(seed)
        self._data = OrderedDict()
        self.stats = dict(requests=0, unique=0, hits=0, computed=0, verified=0, collisions=0, evictions=0)

    def __len__(self):
        return len(self._data)

    def _slot(self, version, key, env=(None, None, None)):
        key_or_digest = key if self._digest is None else self._digest(key)
        if env == (None, None, None):
            return (version, key_or_digest)
        return (version, env, key_or_digest)

    def evaluate(self, version, keys, compute, *, device=None, dtype=None, precision=None):
        """Outputs for ``keys`` in order. ``compute(rows)`` is called at most once,
        with the positions of the missing distinct keys and the stored keys drawn
        for verification."""
        if not isinstance(version, str) or not version:
            raise ContractError("model version must be a nonempty string")
        keys = list(keys)
        if any(not isinstance(k, bytes) for k in keys):
            raise ContractError("keys are bytes; build them with state_key")
        if self._env is None:
            env = _normalize_env(device, dtype, precision)
        else:
            dev_in = self._env[0] if device is None else _normalize_device(device)
            dtype_in = self._env[1] if dtype is None else _normalize_dtype(dtype)
            prec_in = self._env[2] if precision is None else _normalize_precision(precision)
            env = (dev_in, dtype_in, prec_in)
            if env != self._env:
                raise ContractError("evaluation environment conflicts with memo binding")
        s = self.stats
        s["requests"] += len(keys)
        first, found, missing, checks = {}, {}, [], []
        for i, key in enumerate(keys):
            if key in first:
                continue
            first[key] = i
            slot = self._slot(version, key, env)
            entry = self._data.get(slot)
            if entry is not None and entry[0] != key:
                s["collisions"] += 1
                entry = None
            if entry is None:
                missing.append(i)
                continue
            self._data.move_to_end(slot)
            s["hits"] += 1
            found[key] = entry[1]
            if self.verify and self._rng.random() < self.verify:
                checks.append(i)
        s["unique"] += len(first)
        rows = missing + checks
        fresh = [_snapshot(v) for v in compute(rows)] if rows else []
        if len(fresh) != len(rows):
            raise ContractError("compute must return one output per requested row")
        bound_device = None if self._env is None else self._env[0]
        if bound_device is not None:
            for i, value in zip(rows, fresh):
                if keys[i] not in found and hasattr(value, "detach"):
                    if _normalize_device(value.device) != bound_device:
                        raise ContractError(
                            f"computed tensor device {value.device} does not match bound device {bound_device}"
                        )
        for i, value in zip(rows, fresh):
            key = keys[i]
            if key in found:
                s["verified"] += 1
                if not self._same(found[key], value):
                    self._data.clear()
                    raise CacheCorrupt("a stored output differs from a fresh evaluation")
                continue
            found[key] = value
            slot = self._slot(version, key, env)
            self._data[slot] = (key, value)
            self._data.move_to_end(slot)
        s["computed"] += len(missing)
        while len(self._data) > self.capacity:
            self._data.popitem(last=False)
            s["evictions"] += 1
        return [_snapshot(found[k]) for k in keys]

    def drop(self, version=None):
        """Forget one model version, or everything."""
        if version is None:
            self._data.clear()
        else:
            for slot in [k for k in self._data if k[0] == version]:
                del self._data[slot]


class TransferReuse:
    """Time-limited store of decisions with licensed reuse across model versions.

    consent     must be ``True`` for any cross-version reuse to happen
    monitor     the licence; audits are drawn from requests that have a live
                entry of another version, which is the population reuse acts on
    audit_rate  share of licensed hits that are recomputed and compared
    relicense   ``"never"`` pools audits over versions; ``"version"`` starts a
                new epoch, on probation, whenever a new version is first seen

    ``decide`` returns ``(decision, how)`` with ``how`` one of

    paid      no live entry: computed and stored
    same      live entry of the same version: stored value, nothing transplanted
    transfer  licensed cross-version hit: stored decision used, lease not extended
    audit     cross-version hit recomputed and compared; the fresh value is used
    """

    HOW = ("paid", "same", "transfer", "audit")

    def __init__(self, monitor=None, consent=False, audit_rate=0.1, seed=0,
                 capacity=65536, relicense="never"):
        if relicense not in ("never", "version") or not 0 < audit_rate <= 1:
            raise ContractError("relicense is 'never' or 'version'; audit_rate in (0, 1]")
        if type(capacity) is not int or capacity < 1 or type(consent) is not bool:
            raise ContractError("capacity must be a positive integer and consent a bool")
        if consent and monitor is None:
            raise ContractError("cross-version reuse needs a monitor")
        self.monitor, self.consent = monitor, bool(consent)
        self.audit_rate, self.capacity, self.relicense = audit_rate, capacity, relicense
        self._rng = np.random.default_rng(seed)
        self._data = OrderedDict()
        self._version = None
        self.stats = dict.fromkeys(self.HOW + ("blocked", "expired", "mismatch"), 0)

    def __len__(self):
        return len(self._data)

    def _store(self, key, decision, tick, lifetime, version):
        life = lifetime(decision) if callable(lifetime) else lifetime
        if not (isinstance(life, (int, np.integer)) and life >= 0):
            raise ContractError("lifetime must be a nonnegative integer")
        self._data[key] = (_snapshot(decision), tick, tick + int(life), version)
        self._data.move_to_end(key)
        while len(self._data) > self.capacity:
            self._data.popitem(last=False)

    def decide(self, key, tick, version, compute, lifetime):
        """One request. ``compute()`` is the paid evaluation and runs only when needed.

        Version relicensing, monitor reset, and stats commit only after
        ``compute()``, comparison, and ``lifetime`` validation succeed.
        """
        relicense_pending = (
            self._version != version
            and self.relicense == "version"
            and self.monitor is not None
            and self._version is not None
        )
        s = self.stats
        entry = self._data.get(key)
        expired = entry is not None and tick > entry[2]
        if expired:
            entry = None
        if entry is not None and entry[3] == version:
            if relicense_pending:
                self.monitor.reset()
            self._version = version
            s["same"] += 1
            return _snapshot(entry[0]), "same"
        live = entry is not None
        blocked = False
        if live and (not self.consent or (not relicense_pending and self.monitor.state == "withdrawn")):
            blocked = True
            live = False
        if live and not relicense_pending and self.monitor.licensed and self._rng.random() >= self.audit_rate:
            self._version = version
            s["transfer"] += 1
            return _snapshot(entry[0]), "transfer"
        fresh = compute()
        differs = False
        if live:
            differs = not _same(entry[0], fresh)
            how = "audit"
        else:
            how = "paid"
        life = lifetime(fresh) if callable(lifetime) else lifetime
        if not (isinstance(life, (int, np.integer)) and life >= 0):
            raise ContractError("lifetime must be a nonnegative integer")
        if expired:
            self._data.pop(key, None)
            s["expired"] += 1
        if blocked:
            s["blocked"] += 1
        if relicense_pending:
            self.monitor.reset()
        self._version = version
        if live:
            s["mismatch"] += differs
            self.monitor.add(differs)
        s[how] += 1
        self._data[key] = (_snapshot(fresh), tick, tick + int(life), version)
        self._data.move_to_end(key)
        while len(self._data) > self.capacity:
            self._data.popitem(last=False)
        return fresh, how

    def sweep(self, tick):
        dead = [k for k, e in self._data.items() if tick > e[2]]
        for k in dead:
            del self._data[k]
        self.stats["expired"] += len(dead)
        return len(dead)

    def calls(self):
        """Paid evaluations so far."""
        return self.stats["paid"] + self.stats["audit"]
