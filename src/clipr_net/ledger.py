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

import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass
from numbers import Integral, Number
from pathlib import Path

from .contract import ContractError, Feedback

__all__ = ["Ledger", "LedgerCorrupt", "LedgerFull", "Receipt"]

REJECTED = ("duplicate", "closed", "early", "late", "stale", "foreign", "unknown", "cancelled")
COUNTERS = ("issued", "applied", "censored", "withdrawn", "resets") + REJECTED
FORMAT = 1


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
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ContractError(f"{name} must be a nonnegative integer")
    return int(value)


def _probability(value):
    if isinstance(value, (bool, complex)) or not isinstance(value, Number):
        raise ContractError("propensity must be numeric")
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


class Ledger:
    """Single-writer ledger with at most one application per issued receipt.

    After a write error the handle refuses further commands. Close and recover
    the journal before deciding whether to retry. A complete record can survive
    even when its acknowledgement failed. The transaction covers ledger state
    only. External model updates need their own recovery protocol.

    scope     name of the game, search or stream this ledger belongs to
    lifetime  ticks after the due tick during which a response is accepted
    capacity  bound on open issues plus remembered closures
    journal   optional path of an append-only record for crash recovery
    """

    def __init__(self, scope, lifetime, capacity=65536, journal=None, sync=False, limit=200000):
        if not isinstance(scope, str) or not scope:
            raise ContractError("scope must be a nonempty string")
        if not (isinstance(lifetime, int) and lifetime >= 0):
            raise ContractError("lifetime must be a nonnegative integer")
        if not (isinstance(capacity, int) and capacity >= 1):
            raise ContractError("capacity must be a positive integer")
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
            self._path = Path(journal)
            self._file = open(self._path, "x", encoding="utf-8")
            try:
                self._write(dict(op="open", scope=scope, lifetime=lifetime, capacity=capacity, format=FORMAT))
                self._sync_directory()
            except BaseException:
                self.close()
                raise

    # ------------------------------------------------------------- commands
    def issue(self, tick, action, propensity=1.0, population="deploy", key=None, model="", delay=0):
        """Record a read before its outcome exists. Returns the receipt to send with it."""
        self._ensure_writable()
        if key is not None and not isinstance(key, str):
            raise ContractError("key must be a string or None")
        if self.next - self.floor >= self.capacity:
            raise LedgerFull(f"{self.capacity} unresolved or remembered issues in {self.scope}")
        tick = _index(tick, "tick")
        event = dict(
            op="issue", tick=tick, due=tick + _index(delay, "delay"), action=_index(action, "action"),
            p=_probability(propensity), pop=str(population), key=key, model=str(model),
        )
        self._commit(event)
        return Receipt(self.scope, self.generation, self.next - 1)

    def resolve(self, receipt, bit, tick):
        """Offer a response. Returns ``(outcome, feedback)``; feedback only if applied."""
        if bit not in (0, 1):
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
            self.open[self.next] = (e["tick"], e["due"], e["due"] + self.lifetime,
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
            self.open = {int(k): tuple(v) for k, v in s["open"].items()}
            self.closed = {int(k): v for k, v in s["closed"].items()}
            self.counts = dict(s["counts"])
            self.stats = {k: list(v) for k, v in s["stats"].items()}
            return "snapshot", None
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
        if self._file is None:
            return self._apply(event)
        try:
            self._write(event)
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
        """Conservation: every issue is open, applied, withdrawn or censored."""
        c = self.counts
        assert c["issued"] == len(self.open) + c["applied"] + c["withdrawn"] + c["censored"]
        assert self.floor <= self.next and self.next - self.floor <= self.capacity
        assert all(self.floor <= i < self.next for i in (*self.open, *self.closed))
        assert not set(self.open) & set(self.closed)
        assert sum(s[0] for s in self.stats.values()) == c["applied"]
        return True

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
    def _append(handle, event, previous, number, sync):
        body = _pack(event)
        chain = hashlib.sha256(f"{previous}|{number}|{body}".encode()).hexdigest()
        line = f'{{"n":{number},"h":"{chain}","e":{body}}}\n'
        if handle.write(line) != len(line):
            raise OSError("short journal write")
        handle.flush()
        if sync:
            os.fsync(handle.fileno())
        return chain

    def _write(self, event):
        chain = self._append(self._file, event, self._chain, self._lines + 1, self._sync)
        self._chain, self._lines = chain, self._lines + 1

    def _sync_directory(self):
        if self._sync and os.name == "posix":
            fd = os.open(self._path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)

    def compact(self):
        """Replace the journal with a header and snapshot on the same filesystem."""
        self._ensure_writable()
        if self._file is None:
            return
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self._path.parent, delete=False
            ) as handle:
                tmp = Path(handle.name)
                header = dict(op="open", scope=self.scope, lifetime=self.lifetime,
                              capacity=self.capacity, format=FORMAT, snapshot_required=True)
                chain = self._append(handle, header, "", 1, False)
                snapshot = dict(op="snapshot", state=self.state(), prior=self._chain)
                chain = self._append(handle, snapshot, chain, 2, True)
            self._file.close()
            os.replace(tmp, self._path)
            tmp = None
            self._sync_directory()
            self._file = open(self._path, "a", encoding="utf-8")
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
        Corrupt complete lines and missing mandatory snapshots raise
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
                    if snapshot_required and e["op"] != "snapshot":
                        raise ValueError("missing required snapshot")
                    if e["op"] == "issue":
                        _probability(e["p"])
                    self._check_weight(e)
                    self._apply(e)
                    snapshot_required = False
            except (ValueError, KeyError, TypeError) as err:
                raise LedgerCorrupt(f"journal line {k + 1}: {err}") from None
            chain, good = want, good + len(line) + 1
        if self is None:
            raise LedgerCorrupt("journal has no complete header")
        if snapshot_required:
            raise LedgerCorrupt("journal has no complete required snapshot")
        if good != len(raw):
            with open(path, "r+b") as f:
                f.truncate(good)
        self._path, self._chain, self._lines = path, chain, raw[:good].count(b"\n")
        self._sync, self._limit, self.torn = sync, limit, torn
        self.check()
        self._file = open(path, "a", encoding="utf-8")
        return self
