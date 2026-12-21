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
import os
from dataclasses import dataclass
from pathlib import Path

from .contract import ContractError, Feedback

__all__ = ["Ledger", "LedgerCorrupt", "LedgerFull", "Receipt"]

REJECTED = ("duplicate", "closed", "early", "late", "stale", "foreign", "unknown", "cancelled")
COUNTERS = ("issued", "applied", "censored", "withdrawn", "resets") + REJECTED
FORMAT = 1


class LedgerFull(RuntimeError):
    """Too many unresolved issues. Sweep or resolve before issuing more."""


class LedgerCorrupt(RuntimeError):
    """The journal is damaged before its last line."""


@dataclass(frozen=True)
class Receipt:
    scope: str
    generation: int
    issue: int


def _pack(event):
    return json.dumps(event, sort_keys=True, separators=(",", ":"))


class Ledger:
    """Exactly-once application of delayed single-bit responses.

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
        self._chain, self._lines = "", 0
        self._sync, self._limit = sync, limit
        if journal is not None:
            self._path = Path(journal)
            self._file = open(self._path, "x", encoding="utf-8")
            self._write(dict(op="open", scope=scope, lifetime=lifetime, capacity=capacity, format=FORMAT))

    # ------------------------------------------------------------- commands
    def issue(self, tick, action, propensity=1.0, population="deploy", key=None, model="", delay=0):
        """Record a read before its outcome exists. Returns the receipt to send with it."""
        if self.next - self.floor >= self.capacity:
            raise LedgerFull(f"{self.capacity} unresolved or remembered issues in {self.scope}")
        if not (isinstance(delay, int) and delay >= 0 and 0 < propensity <= 1):
            raise ContractError("delay must be a nonnegative integer and propensity in (0, 1]")
        event = dict(
            op="issue", tick=int(tick), due=int(tick) + delay, action=int(action),
            p=float(propensity), pop=str(population), key=key, model=str(model),
        )
        self._commit(event)
        return Receipt(self.scope, self.generation, self.next - 1)

    def resolve(self, receipt, bit, tick):
        """Offer a response. Returns ``(outcome, feedback)``; feedback only if applied."""
        if bit not in (0, 1):
            raise ContractError("a response carries one bit")
        event = dict(op="resolve", scope=receipt.scope, gen=int(receipt.generation),
                     issue=int(receipt.issue), bit=int(bit), tick=int(tick))
        return self._commit(event)

    def cancel(self, receipt, tick):
        """Withdraw an open issue. It is never applied and never counted as wrong."""
        event = dict(op="cancel", scope=receipt.scope, gen=int(receipt.generation),
                     issue=int(receipt.issue), tick=int(tick))
        return self._commit(event)[0]

    def sweep(self, tick):
        """Censor every open issue whose acceptance window ended before ``tick``."""
        return self._commit(dict(op="sweep", tick=int(tick)))[0]

    def reset(self, tick):
        """Start a new generation. Open issues are censored; old receipts go stale."""
        return self._commit(dict(op="reset", tick=int(tick)))[0]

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

    def _commit(self, event):
        result = self._apply(event)
        if self._file is not None:
            self._write(event)
            if self._lines > self._limit:
                self.compact()
        return result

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
    def _write(self, event):
        body = _pack(event)
        self._lines += 1
        self._chain = hashlib.sha256(f"{self._chain}|{self._lines}|{body}".encode()).hexdigest()
        self._file.write(f'{{"n":{self._lines},"h":"{self._chain}","e":{body}}}\n')
        self._file.flush()
        if self._sync:
            os.fsync(self._file.fileno())

    def compact(self):
        """Replace the journal by one snapshot line. Atomic on POSIX file systems."""
        if self._file is None:
            return
        prior = self._chain
        tmp = self._path.with_name(self._path.name + ".tmp")
        self._file.close()
        self._file = open(tmp, "w", encoding="utf-8")
        self._chain, self._lines = "", 0
        self._write(dict(op="open", scope=self.scope, lifetime=self.lifetime,
                         capacity=self.capacity, format=FORMAT))
        self._write(dict(op="snapshot", state=self.state(), prior=prior))
        os.fsync(self._file.fileno())
        self._file.close()
        os.replace(tmp, self._path)
        self._file = open(self._path, "a", encoding="utf-8")

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None

    @classmethod
    def recover(cls, journal, sync=False, limit=200000):
        """Rebuild a ledger from its journal and reopen it for appending.

        A damaged or incomplete final line is the trace of a crash: it is cut
        off and reported in ``torn``. Damage anywhere else raises
        :class:`LedgerCorrupt`.
        """
        path = Path(journal)
        raw = path.read_bytes()
        lines = raw.split(b"\n")
        tail = lines.pop()  # bytes after the last newline; empty when the file is clean
        self, good, chain, torn = None, 0, "", int(bool(tail))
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
                else:
                    self._apply(e)
            except (ValueError, KeyError, TypeError) as err:
                if k == len(lines) - 1 and k > 0 and not tail:
                    torn = 1
                    break
                raise LedgerCorrupt(f"journal line {k + 1}: {err}") from None
            chain, good = want, good + len(line) + 1
        if self is None:
            raise LedgerCorrupt("journal has no complete header")
        if good != len(raw):
            with open(path, "r+b") as f:
                f.truncate(good)
        self._path, self._chain, self._lines = path, chain, raw[:good].count(b"\n")
        self._sync, self._limit, self.torn = sync, limit, torn
        self._file = open(path, "a", encoding="utf-8")
        self.check()
        return self
