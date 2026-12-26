"""Issue ledger. Every read is recorded when issued and applied at most once.

A response can be late, early, repeated, out of order, addressed to another
scope, or never arrive. The ledger turns such a transport into the clean
contract of :mod:`clipr_net.contract`:

* one issue is applied at most once;
* a missing or late response is censored, never counted as a wrong answer;
* a response from before a reset, or from another scope, changes nothing;
* open records and remembered closures together never exceed ``capacity``;
* with a journal, the state after a crash equals the state after the last
  complete journal line, and damage before that line is refused.

Censoring by the time rule is independent of the bit. Dropping a response
because of its value would bias every estimate built on the applied set.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import stat
import tempfile
from dataclasses import dataclass
from numbers import Complex, Integral, Number, Real
from pathlib import Path

from .contract import ContractError, Feedback

__all__ = ["Ledger", "LedgerCorrupt", "LedgerFull", "Receipt"]

REJECTED = ("duplicate", "closed", "early", "late", "stale", "foreign", "unknown", "cancelled")
COUNTERS = ("issued", "applied", "censored", "withdrawn", "resets") + REJECTED
FORMAT = 1
_MAX_INT = 2**63 - 1  # every recorded integer fits a signed 64-bit integer
_OPS = ("issue", "resolve", "cancel", "sweep", "reset", "snapshot")  # records after the header


class LedgerFull(RuntimeError):
    """Too many unresolved issues. Sweep or resolve before issuing more."""


class LedgerCorrupt(RuntimeError):
    """A complete record is corrupt or a required record is missing."""


@dataclass(frozen=True)
class Receipt:
    scope: str
    generation: int
    issue: int


def _index(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value <= _MAX_INT:
        raise ContractError(f"{name} must be a nonnegative integer below 2**63")
    return int(value)


def _probability(value):
    # Some NumPy complex scalars silently drop their imaginary part on
    # conversion to float. Keep real numeric inputs such as Decimal/Fraction.
    if (isinstance(value, bool) or not isinstance(value, Number)
            or (isinstance(value, Complex) and not isinstance(value, Real))):
        raise ContractError("propensity must be real numeric")
    try:
        p = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ContractError("propensity must fit a float") from exc
    if not (math.isfinite(p) and 0 < p <= 1 and math.isfinite(1.0 / p)):
        raise ContractError("propensity must be in (0, 1] with finite inverse")
    return p


def _receipt_fields(receipt):
    if not isinstance(receipt, Receipt) or not isinstance(receipt.scope, str) or not receipt.scope:
        raise ContractError("receipt must carry a nonempty string scope")
    return dict(scope=receipt.scope, gen=_index(receipt.generation, "generation"),
                issue=_index(receipt.issue, "issue"))


def _pack(event):
    return json.dumps(event, sort_keys=True, separators=(",", ":"))


def _body(event):
    """Serialize a record before anything changes. Failure is the caller's error, not a write failure."""
    try:
        return _pack(event)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ContractError("record cannot be serialized") from exc


class Ledger:
    """Single-writer ledger with at most one application per issued receipt.

    After a write error the handle refuses further commands. Close and recover
    the journal before deciding whether to retry. A complete record can survive
    even when its acknowledgement failed. The transaction covers ledger state
    only. External model updates need their own recovery protocol. Journal
    handles are unbuffered, so a failed or closed ledger never writes again.

    Every recorded integer (tick, delay, action, generation, issue, lifetime,
    capacity) is a non-bool integer below 2**63. The due tick must fit too.
    The inclusive acceptance window ends at most at 2**63 - 1. A command
    that is refused changes neither the state nor the journal.

    scope     name of the game, search or stream this ledger belongs to
    lifetime  ticks after the due tick during which a response is accepted
    capacity  bound on open issues plus remembered closures
    journal   optional path of an append-only record for crash recovery; a
              constructor that fails after creating it removes it again
    """

    def __init__(self, scope, lifetime, capacity=65536, journal=None, sync=False, limit=200000):
        if not isinstance(scope, str) or not scope:
            raise ContractError("scope must be a nonempty string")
        if isinstance(lifetime, bool) or not isinstance(lifetime, int) or not 0 <= lifetime <= _MAX_INT:
            raise ContractError("lifetime must be a nonnegative integer below 2**63")
        if isinstance(capacity, bool) or not isinstance(capacity, int) or not 1 <= capacity <= _MAX_INT:
            raise ContractError("capacity must be a positive integer below 2**63")
        self.scope, self.lifetime, self.capacity = scope, lifetime, capacity
        self.generation = self.next = self.floor = 0
        self.open, self.closed = {}, {}
        self.counts = dict.fromkeys(COUNTERS, 0)
        self.stats = {}
        self._file, self._path = None, None
        self._closed = self._failed = False
        self._chain, self._lines = "", 0
        self._sync, self._limit = sync, limit
        if journal is not None:
            path = Path(journal)
            header = _body(dict(op="open", scope=scope, lifetime=lifetime, capacity=capacity, format=FORMAT))
            self._path, self._file = path, open(path, "xb", buffering=0)
            created = None
            try:
                created = os.fstat(self._file.fileno())
                self._write(header)
                self._sync_directory()
            except BaseException:
                self._discard(created)
                raise

    def _discard(self, created):
        """Close the journal this constructor created and remove it, never another file at its path."""
        handle, self._file, self._closed = self._file, None, True
        with contextlib.suppress(OSError):
            handle.close()
        with contextlib.suppress(OSError):
            if created is None or os.path.samestat(os.lstat(self._path), created):
                os.unlink(self._path)

    # ------------------------------------------------------------- commands
    def issue(self, tick, action, propensity=1.0, population="deploy", key=None, model="", delay=0):
        """Record a read before its outcome exists. Returns the receipt to send with it."""
        self._ensure_writable()
        if key is not None and not isinstance(key, str):
            raise ContractError("key must be a string or None")
        if not isinstance(population, str) or not population:
            raise ContractError("population must be a nonempty string")
        if not isinstance(model, str):
            raise ContractError("model must be a string")
        if self.next - self.floor >= self.capacity:
            raise LedgerFull(f"{self.capacity} unresolved or remembered issues in {self.scope}")
        tick = _index(tick, "tick")
        due = _index(tick + _index(delay, "delay"), "due tick")
        event = dict(
            op="issue", tick=tick, due=due, action=_index(action, "action"),
            p=_probability(propensity), pop=population, key=key, model=model,
        )
        self._commit(event)
        return Receipt(self.scope, self.generation, self.next - 1)

    def resolve(self, receipt, bit, tick):
        """Offer a response. Returns ``(outcome, feedback)``; feedback only if applied.

        The bit is an integer 0 or 1; bools, floats and arrays are refused.
        """
        if isinstance(bit, bool) or not isinstance(bit, Integral) or bit not in (0, 1):
            raise ContractError("a response carries one bit")
        event = dict(op="resolve", **_receipt_fields(receipt), bit=int(bit), tick=_index(tick, "tick"))
        return self._commit(event)

    def cancel(self, receipt, tick):
        """Withdraw an open issue. It is never applied and never counted as wrong."""
        event = dict(op="cancel", **_receipt_fields(receipt), tick=_index(tick, "tick"))
        return self._commit(event)[0]

    def sweep(self, tick):
        """Censor every open issue whose acceptance window ended before ``tick``."""
        return self._commit(dict(op="sweep", tick=_index(tick, "tick")))[0]

    def reset(self, tick):
        """Start a new generation. Open issues are censored; old receipts go stale."""
        return self._commit(dict(op="reset", tick=_index(tick, "tick")))[0]

    # --------------------------------------------------------------- state
    def _close(self, issue, status):
        del self.open[issue]
        self.closed[issue] = status
        while self.floor in self.closed:
            del self.closed[self.floor]
            self.floor += 1

    def _apply(self, e):
        op, c = e["op"], self.counts
        if op == "issue":
            expiry = min(e["due"] + self.lifetime, _MAX_INT)
            self.open[self.next] = (e["tick"], e["due"], expiry,
                                    e["action"], e["p"], e["pop"], e["key"], e["model"])
            self.next += 1
            c["issued"] += 1
            return "issued", None
        if op == "sweep":
            dead = [i for i, r in self.open.items() if r[2] < e["tick"]]
            for i in dead:
                self._close(i, "censored")
            c["censored"] += len(dead)
            return len(dead), None
        if op == "reset":
            c["censored"] += len(self.open)
            c["resets"] += 1
            self.open, self.closed = {}, {}
            self.floor = self.next
            self.generation += 1
            return self.generation, None
        if op == "snapshot":
            s = e["state"]
            self.generation, self.next, self.floor = s["generation"], s["next"], s["floor"]
            # Legacy snapshots may extend the valid window past the last
            # representable tick. Only truncate that mathematically valid tail.
            self.open = {}
            for k, v in s["open"].items():
                tick, due, expiry, action, p, pop, key, model = v
                if expiry == due + self.lifetime:
                    expiry = min(expiry, _MAX_INT)
                self.open[int(k)] = (tick, due, expiry, action, p, pop, key, model)
            self.closed = {int(k): v for k, v in s["closed"].items()}
            self.counts = dict(s["counts"])
            self.stats = {k: list(v) for k, v in s["stats"].items()}
            return "snapshot", None
        if op not in ("resolve", "cancel"):
            raise ValueError(f"unknown op '{op}'")
        i = e["issue"]
        if e["scope"] != self.scope:
            out = "foreign"
        elif e["gen"] != self.generation:
            out = "stale"
        elif not 0 <= i < self.next:
            out = "unknown"
        elif i < self.floor:
            out = "closed"
        elif i in self.closed:
            out = {"applied": "duplicate", "cancelled": "cancelled"}.get(self.closed[i], "late")
        elif op == "cancel":
            self._close(i, "cancelled")
            c["withdrawn"] += 1
            return "withdrawn", None
        else:
            tick, due, expiry, action, p, pop, key, model = self.open[i]
            if e["tick"] < due:
                out = "early"
            elif e["tick"] > expiry:
                self._close(i, "censored")
                c["censored"] += 1
                out = "late"
            else:
                self._close(i, "applied")
                c["applied"] += 1
                s = self.stats.setdefault(pop, [0, 0, 0.0])
                s[0] += 1
                s[1] += e["bit"]
                s[2] += e["bit"] / p
                return "applied", Feedback(i, tick, e["tick"], action, p, pop, e["bit"], key)
        c[out] += 1
        return out, None

    def _check_weight(self, event):
        if event["op"] != "resolve" or event["scope"] != self.scope or event["gen"] != self.generation:
            return
        row = self.open.get(event["issue"])
        if row is None or not row[1] <= event["tick"] <= row[2]:
            return
        # Check the larger of the two possible increments before recording
        # either outcome. Numeric capacity must never select on correctness.
        total = self.stats.get(row[5], (0, 0, 0.0))[2]
        if not math.isfinite(total + 1.0 / _probability(row[4])):
            raise ContractError("cumulative inverse propensity weight would overflow")

    def _commit(self, event):
        self._ensure_writable()
        self._check_weight(event)
        body = _body(event)  # outside the failure region: a record that cannot be written changes nothing
        if self._file is None:
            return self._apply(event)
        try:
            self._write(body)
            result = self._apply(event)
            if self._lines > self._limit:
                self.compact()
            return result
        except BaseException:
            self._failed = True
            raise

    def _ensure_writable(self):
        if self._closed:
            raise RuntimeError("ledger is closed")
        if self._failed:
            raise RuntimeError("ledger write failed, close and recover the journal")

    def check(self):
        """Return True for a valid state, else raise :class:`LedgerCorrupt`.

        Conservation: every issue is open, applied, withdrawn or censored. The
        tests are explicit, so they also hold under ``python -O``.
        """
        try:
            problem = self._violation()
        except Exception:  # malformed types, e.g. from a forged snapshot
            problem = "malformed state"
        if problem is not None:
            raise LedgerCorrupt(f"ledger invariant violated: {problem}")
        return True

    def _violation(self):
        def natural(value):
            return isinstance(value, int) and not isinstance(value, bool) and value >= 0

        c = self.counts
        if not isinstance(c, dict) or set(c) != set(COUNTERS) or not all(natural(v) for v in c.values()):
            return "counts"
        if not all(natural(v) for v in (self.next, self.floor, self.generation)):
            return "next, floor or generation"
        if not (self.floor <= self.next and self.next - self.floor <= self.capacity):
            return "capacity"
        if not all(natural(i) and self.floor <= i < self.next for i in (*self.open, *self.closed)):
            return "issue outside [floor, next)"
        if set(self.open) & set(self.closed):
            return "issue both open and closed"
        for tick, due, expiry, action, p, _, _, _ in self.open.values():
            if not all(natural(v) and v <= _MAX_INT for v in (tick, due, expiry, action)):
                return "invalid open record"
            if due < tick or expiry != min(due + self.lifetime, _MAX_INT):
                return "invalid release window"
            _probability(p)
        if not all(isinstance(s, (list, tuple)) and len(s) == 3 and natural(s[0]) for s in self.stats.values()):
            return "stats"
        if sum(s[0] for s in self.stats.values()) != c["applied"]:
            return "stats do not sum to applied"
        if c["issued"] != len(self.open) + c["applied"] + c["withdrawn"] + c["censored"]:
            return "conservation"
        return None

    def state(self):
        return dict(
            scope=self.scope, generation=self.generation, next=self.next, floor=self.floor,
            open={str(k): list(v) for k, v in sorted(self.open.items())},
            closed={str(k): v for k, v in sorted(self.closed.items())},
            counts=dict(self.counts), stats={k: list(v) for k, v in sorted(self.stats.items())},
        )

    def digest(self):
        return hashlib.sha256(_pack(self.state()).encode()).hexdigest()

    # ------------------------------------------------------------- journal
    @staticmethod
    def _append(handle, body, previous, number, sync):
        """Write one line in a single unbuffered write; a partial write raises."""
        chain = hashlib.sha256(f"{previous}|{number}|{body}".encode()).hexdigest()
        data = f'{{"n":{number},"h":"{chain}","e":{body}}}\n'.encode("ascii")
        if handle.write(data) != len(data):
            raise OSError("short journal write")
        if sync:
            os.fsync(handle.fileno())
        return chain

    def _write(self, body):
        chain = self._append(self._file, body, self._chain, self._lines + 1, self._sync)
        self._chain, self._lines = chain, self._lines + 1

    def _sync_directory(self, directory=None):
        if self._sync and os.name == "posix":
            fd = os.open(self._path.parent if directory is None else directory, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)

    def compact(self):
        """Replace the journal with a header and snapshot on the same filesystem.

        A symlinked journal stays a symlink: its target receives the compacted
        journal and keeps its permission bits.
        """
        self._ensure_writable()
        if self._file is None:
            return
        tmp = None
        try:
            target = Path(os.path.realpath(self._path))
            mode = stat.S_IMODE(os.stat(target).st_mode)
            with tempfile.NamedTemporaryFile(mode="wb", buffering=0, dir=target.parent, delete=False) as handle:
                tmp = Path(handle.name)
                if hasattr(os, "fchmod"):
                    os.fchmod(handle.fileno(), mode)
                else:
                    os.chmod(tmp, mode)
                header = dict(op="open", scope=self.scope, lifetime=self.lifetime,
                              capacity=self.capacity, format=FORMAT, snapshot_required=True)
                chain = self._append(handle, _pack(header), "", 1, False)
                snapshot = dict(op="snapshot", state=self.state(), prior=self._chain)
                chain = self._append(handle, _pack(snapshot), chain, 2, True)
            self._file.close()
            os.replace(tmp, target)
            tmp = None
            self._sync_directory(target.parent)
            self._file = open(self._path, "ab", buffering=0)
            self._chain, self._lines = chain, 2
        except BaseException:
            self._failed = True
            raise
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)

    def close(self):
        self._closed = True
        if self._file is not None:
            self._file.close()
            self._file = None

    @classmethod
    def recover(cls, journal, sync=False, limit=200000):
        """Rebuild a ledger from its journal and reopen it for appending.

        Only an unterminated suffix may be discarded as a torn append.
        Corrupt complete lines, unknown or malformed records, a state that
        fails :meth:`check` and missing mandatory snapshots raise
        :class:`LedgerCorrupt` without changing the journal. Legacy headers
        cannot distinguish a missing whole snapshot from a fresh ledger.
        """
        path = Path(journal)
        raw = path.read_bytes()
        lines = raw.split(b"\n")
        tail = lines.pop()  # bytes after the last newline; empty when the file is clean
        self, good, chain, torn = None, 0, "", int(bool(tail))
        snapshot_required = False
        for k, line in enumerate(lines):
            try:
                rec = json.loads(line)
                body = _pack(rec["e"])
                want = hashlib.sha256(f"{chain}|{k + 1}|{body}".encode()).hexdigest()
                if rec["n"] != k + 1 or rec["h"] != want:
                    raise ValueError("chain")
                e = rec["e"]
                if k == 0:
                    if e["op"] != "open" or e["format"] != FORMAT:
                        raise ValueError("header")
                    self = cls(e["scope"], e["lifetime"], e["capacity"])
                    snapshot_required = e.get("snapshot_required", False)
                else:
                    if e["op"] not in _OPS:
                        raise ValueError(f"unknown op '{e['op']}'")
                    if snapshot_required and e["op"] != "snapshot":
                        raise ValueError("missing required snapshot")
                    if e["op"] == "issue":
                        if _index(e["due"], "due tick") < _index(e["tick"], "tick"):
                            raise ValueError("due tick precedes issue")
                        _probability(e["p"])
                    self._check_weight(e)
                    self._apply(e)
                    snapshot_required = False
            except Exception as err:  # any damage is corruption, never a partial replay
                raise LedgerCorrupt(f"journal line {k + 1}: {err}") from None
            chain, good = want, good + len(line) + 1
        if self is None:
            raise LedgerCorrupt("journal has no complete header")
        if snapshot_required:
            raise LedgerCorrupt("journal has no complete required snapshot")
        self.check()  # before the torn tail is cut: a refused journal is never modified
        if good != len(raw):
            with open(path, "r+b") as f:
                f.truncate(good)
        self._path, self._chain, self._lines = path, chain, raw[:good].count(b"\n")
        self._sync, self._limit, self.torn = sync, limit, torn
        self._file = open(path, "ab", buffering=0)
        return self
