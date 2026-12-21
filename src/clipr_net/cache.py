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
            p = p.detach().cpu().numpy()
        if isinstance(p, np.ndarray):
            if (type(p) is not np.ndarray or p.dtype.hasobject or p.dtype.fields is not None
                    or p.dtype.metadata is not None or p.dtype.kind not in "biufcMmSU"):
                raise ContractError("key requires a plain array with a primitive dtype")
            out.append(f"a{p.dtype.str}{p.shape}".encode() + p.tobytes(order="C"))
        elif isinstance(p, bytes):
            out.append(b"b" + p)
        elif isinstance(p, str):
            out.append(b"s" + p.encode())
        elif isinstance(p, (int, np.integer)) and not isinstance(p, bool):
            out.append(b"i%d" % int(p))
        else:
            raise ContractError(f"cannot key a {type(p).__name__}")
    return b"\x1f".join(len(o).to_bytes(8, "little") + o for o in out)


def _same(a, b):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)
                and a.dtype == b.dtype and np.array_equal(a, b))
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if hasattr(a, "detach") and hasattr(a, "equal"):
        return hasattr(b, "detach") and a.dtype == b.dtype and a.equal(b)
    return a == b


def _snapshot(value):
    """Separate ownership even on duplicate keys and writable array views."""
    result = deepcopy(value)
    if isinstance(result, np.ndarray):
        result.setflags(write=False)
    return result


class ExactMemo:
    """Bounded memo of a deterministic evaluation, keyed by model version and input.

    capacity  entries kept, least recently used evicted first
    verify    probability that a hit is recomputed and compared
    digest    optional map from key bytes to a shorter key. The full key is
              stored and compared on every hit, so a digest collision is a miss.

    Outputs must support independent deep copies. Store inference values,
    not autograd graphs. Returned rows never own the cache's backing storage.
    """

    def __init__(self, capacity=65536, verify=0.0, seed=0, digest=None, same=_same):
        if not (isinstance(capacity, int) and capacity >= 1 and 0 <= verify <= 1):
            raise ContractError("capacity must be positive and verify a probability")
        self.capacity, self.verify = capacity, verify
        self._digest, self._same = digest, same
        self._rng = np.random.default_rng(seed)
        self._data = OrderedDict()
        self.stats = dict(requests=0, unique=0, hits=0, computed=0, verified=0, collisions=0, evictions=0)

    def __len__(self):
        return len(self._data)

    def _slot(self, version, key):
        return (version, key if self._digest is None else self._digest(key))

    def evaluate(self, version, keys, compute):
        """Outputs for ``keys`` in order. ``compute(rows)`` is called at most once,
        with the positions of the distinct keys that are not stored."""
        if not isinstance(version, str) or not version:
            raise ContractError("model version must be a nonempty string")
        keys = list(keys)
        if any(not isinstance(k, bytes) for k in keys):
            raise ContractError("keys are bytes; build them with state_key")
        s = self.stats
        s["requests"] += len(keys)
        first, found, missing, checks = {}, {}, [], []
        for i, key in enumerate(keys):
            if key in first:
                continue
            first[key] = i
            slot = self._slot(version, key)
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
        for i, value in zip(rows, fresh):
            key = keys[i]
            if key in found:
                s["verified"] += 1
                if not self._same(found[key], value):
                    self._data.clear()
                    raise CacheCorrupt("a stored output differs from a fresh evaluation")
                continue
            found[key] = value
            self._data[self._slot(version, key)] = (key, value)
            self._data.move_to_end(self._slot(version, key))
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
        """One request. ``compute()`` is the paid evaluation and runs only when needed."""
        if self._version != version:
            if self.relicense == "version" and self.monitor is not None and self._version is not None:
                self.monitor.reset()
            self._version = version
        s = self.stats
        entry = self._data.get(key)
        if entry is not None and tick > entry[2]:
            del self._data[key]
            s["expired"] += 1
            entry = None
        if entry is not None and entry[3] == version:
            s["same"] += 1
            return _snapshot(entry[0]), "same"
        live = entry is not None
        if live and (not self.consent or self.monitor.state == "withdrawn"):
            s["blocked"] += 1
            live = False
        if live and self.monitor.licensed and self._rng.random() >= self.audit_rate:
            s["transfer"] += 1
            return _snapshot(entry[0]), "transfer"
        fresh = compute()
        if live:
            differs = not _same(entry[0], fresh)
            s["mismatch"] += differs
            self.monitor.add(differs)
            how = "audit"
        else:
            how = "paid"
        s[how] += 1
        self._store(key, fresh, tick, lifetime, version)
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
