"""Opt-in Quartz tic-tac-toe CPU router. No torch is imported for deployment.

Production code must never use game-theoretic audit labels. A route requests
virtual search blocks, not a real-time deadline. Each call uses one move.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[2]
PROTO = ROOT / "production/followup/protocol.json"
BINARY = "5c1da2fcd75a913df0d5530deafc77d1de83ccef30b7791546bd4b0cea9fbad5"
ARMS = ("one", "two", "four", "stage", "learned")
LINES = ((0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8),(0,4,8),(2,4,6))


def permutations():
    for swap, fx, fy in itertools.product((False, True), repeat=3):
        p = []
        for i in range(9):
            x, y = divmod(i, 3)
            if swap:
                x, y = y, x
            p.append(3*(2-x if fx else x)+(2-y if fy else y))
        yield tuple(p)


D4 = tuple(permutations())


def canonical(b):
    return min(bytes(b[i] for i in p) for p in D4)


def held(b):
    return hashlib.sha256(b"crq28"+canonical(b)).digest()[0] % 3 == 0


def end(b):
    for a,i,j in LINES:
        if b[a] and b[a] == b[i] == b[j]:
            return 3-2*b[a]
    return None if 0 in b else 0


def child(b,m):
    if type(m) is not int or not 0 <= m < 9 or b[m] or end(b) is not None:
        raise ValueError("illegal move or terminal position")
    return b[:m]+bytes([1+(9-b.count(0))%2])+b[m+1:]


def position(moves):
    b = bytes(9)
    for m in moves:
        b = child(b,m)
    if end(b) is not None:
        raise ValueError("terminal position")
    return b


def board_histories():
    seen = {}
    def visit(b, path):
        if b in seen or end(b) is not None:
            return
        seen[b] = path
        for i in range(9):
            if not b[i]:
                visit(child(b,i),path+(i,))
    visit(bytes(9),())
    return seen


def check_binary(path):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != BINARY:
        raise ValueError("different engine; revalidate block semantics")


class Router:
    """An immutable map from valid board bytes to real block caps."""
    def __init__(self, mode="four", table=None):
        if mode not in ARMS or (mode=="learned" and not table):
            raise ValueError("unsupported route or missing policy")
        self.mode = mode
        self._table = dict(table or {})
        if mode=="learned":
            if set(self._table) != set(board_histories()):
                raise ValueError("incomplete board coverage")
            for b,k in self._table.items():
                if type(k) is not int or k not in (1,4) or k != self._table[canonical(b)]:
                    raise ValueError("invalid or asymmetric budget")

    def cap(self,b):
        if self.mode=="learned":
            return self._table[b]
        if self.mode=="stage":
            return 4 if b.count(0)>5 else 1
        return {"one":1, "two":2, "four":4}[self.mode]

    @classmethod
    def load(cls,path,engine):
        check_binary(engine)
        import gzip
        raw = json.loads(gzip.decompress(Path(path).read_bytes()))
        if raw["binary"] != BINARY or raw["schema"] != 1:
            raise ValueError("wrong policy")
        return cls("learned",{bytes.fromhex(k):v for k,v in raw["table"].items()})

    def request(self,server,moves,seed):
        """Include validation, routing, state reset and all synchronous IPC."""
        start = time.monotonic_ns()
        path = tuple(moves)
        b = position(path)
        cap = self.cap(b)
        server.configure("tictactoe",clear_cache=True)
        z = server.move("tictactoe",way="cpu",moves=path,iters=64,seed=int(seed),
                        virtual_clock_blocks=cap)
        m = z["move"]
        child(b,m)
        if (z["clock"] != "virtual" or z["clipr_way"] != "cpu" or
                z["deadline_miss"] or not 0 <= z["sims_total"] <= 16*cap or
                not 0 <= z["blocks"] <= cap):
            raise RuntimeError("clock or engine contract drift")
        return [m,cap,z["blocks"],z["sims_total"],time.monotonic_ns()-start]
