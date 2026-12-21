"""Adapter for the QUARTZ production server, connected from the CLIPR side.

QUARTZ is a separate project. This module does not import it and changes
nothing in it. It starts a released server binary (``mcts_demo --server``) as
a child process and speaks its JSON-lines request contract, API 1.x.

Four ways of asking for a move are named after what answers:

direct  the isolated baseline search of the server; no network takes part
cpu     the production controller with no GPU evaluator attached
gpu     the production controller with the GPU evaluator, no neural CPU observer
both    the production controller with the GPU evaluator and a neural CPU observer

The server states in every response what was attached. A response that does
not match the requested way raises; it is never passed on under another name.
With ``fallback=True`` a request for ``gpu`` or ``both`` that the server
refuses because no evaluator is loaded (no CUDA, no worker), or whose evaluator
call failed, is asked again as ``direct``, and the result says so in
``clipr_way`` and ``clipr_fallback_from``. A failed evaluator call is a typed
error of the server and can be transient; ``retries`` asks the same question
again before any fallback, and the result counts the repeats in
``clipr_retries``.

Answers may be memoized with :class:`QuartzMemo`. Its key holds the identity of
the server binary, the way, the game, the full position and every search
control, so a hit is what the same server answered to the same request.
"""

from __future__ import annotations

import hashlib
import json
import os
import select
import subprocess
import time

import numpy as np

from .cache import ExactMemo, state_key
from .contract import ContractError
from .games import MNK

__all__ = ["WAYS", "QuartzError", "QuartzMemo", "QuartzPlayer", "QuartzServer", "QuartzUnavailable", "TicTacToe",
           "observed_way"]

WAYS = ("direct", "cpu", "gpu", "both")
_BUDGET = ("budget_us", "budget_scope", "budget_reserve_us", "hard_budget", "require_evaluator", "evaluator")
_NO_EVALUATOR = ("evaluator_not_loaded", "evaluator_call_failed")


class QuartzError(RuntimeError):
    """The server answered with an error, or its answer broke the contract."""

    def __init__(self, code, message=""):
        super().__init__(f"{code}: {message}" if message else str(code))
        self.code = str(code)


class QuartzUnavailable(QuartzError):
    """No usable server: missing binary, wrong API, dead process or a timeout."""


def observed_way(response):
    """The way a move response was produced, read from the server's own fields."""
    if response.get("controller_mode") in ("baseline", "legacy"):
        return "direct"
    if not response.get("evaluator_loaded"):
        return "cpu"
    return "both" if response.get("observer_sha256") else "gpu"


class QuartzServer:
    """One child process of ``mcts_demo --server``. Use as a context manager.

    binary   path of the executable
    timeout  seconds to wait for one response. After a timeout the process is
             killed, so a late answer cannot be read as the answer to a later
             request.
    cwd      working directory of the child; give a scratch directory to keep
             anything the server writes out of other trees
    """

    def __init__(self, binary, *, args=("--server",), env=None, cwd=None, timeout=30.0):
        self.binary = os.fspath(binary)
        if not (os.path.isfile(self.binary) and os.access(self.binary, os.X_OK)):
            raise QuartzUnavailable("no_binary", f"{self.binary} is not an executable file")
        if not timeout > 0:
            raise ContractError("timeout must be positive")
        self.timeout = float(timeout)
        self.requests = 0
        self._buffer = b""
        self._identity = None
        try:
            self._proc = subprocess.Popen([self.binary, *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                          stderr=subprocess.DEVNULL, env=env, cwd=cwd, bufsize=0)
        except OSError as error:
            raise QuartzUnavailable("no_binary", str(error)) from error
        try:
            self.info = self.request({"cmd": "version"})
        except QuartzError as error:
            self.close(kill=True)
            raise QuartzUnavailable("no_handshake", str(error)) from error
        api = str(self.info.get("api_version", ""))
        if not api.startswith("1."):
            self.close(kill=True)
            raise QuartzUnavailable("api_mismatch", f"server speaks API {api!r}; this adapter speaks 1.x")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def alive(self):
        return self._proc.poll() is None

    @property
    def identity(self):
        """Name, version, API and SHA-256 of the binary: the model version of a memo."""
        if self._identity is None:
            digest = hashlib.sha256()
            with open(self.binary, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    digest.update(chunk)
            info = self.info
            self._identity = f"{info.get('name')}/{info.get('version')}/api{info.get('api_version')}/{digest.hexdigest()}"
        return self._identity

    def _line(self):
        deadline = time.monotonic() + self.timeout
        fd = self._proc.stdout.fileno()
        while b"\n" not in self._buffer:
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([fd], [], [], left)[0]:
                self.close(kill=True)
                raise QuartzUnavailable("timeout", f"no response within {self.timeout:g} s; the server was stopped")
            chunk = os.read(fd, 65536)
            if not chunk:
                self.close(kill=True)
                raise QuartzUnavailable("server_exited", "the server closed its output")
            self._buffer += chunk
        line, _, self._buffer = self._buffer.partition(b"\n")
        return line

    def request(self, message):
        """Send one JSON object and return the JSON object of its response."""
        if not isinstance(message, dict):
            raise ContractError("a request is a JSON object")
        if not self.alive:
            raise QuartzUnavailable("server_exited", "the server is not running")
        try:
            data = json.dumps(message, separators=(",", ":"), allow_nan=False).encode() + b"\n"
        except (TypeError, ValueError) as error:
            raise ContractError(f"request is not strict JSON: {error}") from error
        try:
            self._proc.stdin.write(data)
            self._proc.stdin.flush()
        except OSError as error:
            self.close(kill=True)
            raise QuartzUnavailable("server_exited", str(error)) from error
        self.requests += 1
        line = self._line()
        try:
            out = json.loads(line)
        except ValueError as error:
            self.close(kill=True)
            raise QuartzUnavailable("bad_response", f"not JSON: {line[:80]!r}") from error
        if not isinstance(out, dict):
            self.close(kill=True)
            raise QuartzUnavailable("bad_response", "the response is not a JSON object")
        if "error" in out or "error_code" in out:
            raise QuartzError(out.get("error_code", "error"), str(out.get("error", "")))
        return out

    def configure(self, lane, **fields):
        """``configure_prod`` for one lane: attach or detach evaluator and observer."""
        return self.request({"cmd": "configure_prod", "lane": lane, **fields})

    def move(self, game, *, way="direct", board=None, player=None, moves=None, fallback=False, retries=0, **control):
        """Ask for a move. ``control`` holds contract fields such as ``iters`` and ``seed``."""
        if way not in WAYS:
            raise ContractError(f"way must be one of {WAYS}")
        if not (isinstance(retries, int) and retries >= 0):
            raise ContractError("retries is a nonnegative integer")
        if "controller_mode" in control and way == "direct":
            raise ContractError("the direct way fixes controller_mode")
        if board is None and moves is None:
            raise ContractError("give a board, a move list, or both")
        request = {"cmd": "move", "game": game}
        if board is not None:
            if player is None:
                raise ContractError("a raw board needs the player to move")
            request.update(board=[int(c) for c in board], player=int(player))
        if moves is not None:
            request["moves"] = list(moves)
        request.update(control)
        if way == "direct":
            request["controller_mode"] = "baseline"
        else:
            request.setdefault("controller_mode", "quartz_prod")
            request["require_evaluator"] = way != "cpu"
        repeats = 0
        while True:
            try:
                out = self.request(request)
                break
            except QuartzUnavailable:
                raise
            except QuartzError as error:
                if error.code == "evaluator_call_failed" and repeats < retries:
                    repeats += 1
                    continue
                if not (fallback and way in ("gpu", "both") and error.code in _NO_EVALUATOR):
                    raise
                plain = {k: v for k, v in request.items() if k not in _BUDGET}
                out = self.request({**plain, "controller_mode": "baseline"})
                out["clipr_fallback_from"] = way
                way = "direct"
                break
        seen = observed_way(out)
        if seen != way:
            raise QuartzError("way_mismatch", f"asked for {way}, the server answered as {seen}")
        if not isinstance(out.get("move"), int) or isinstance(out.get("move"), bool):
            raise QuartzError("bad_response", "the response has no integer move")
        out["clipr_way"], out["clipr_retries"] = way, repeats
        return out

    def close(self, kill=False):
        proc = self._proc
        if proc.poll() is None and not kill:
            try:
                proc.stdin.write(b'{"cmd":"quit"}\n')
                proc.stdin.flush()
                proc.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                pass
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        for pipe in (proc.stdin, proc.stdout):
            try:
                pipe.close()
            except OSError:
                pass


class TicTacToe:
    """Positions of ``MNK(3, 3, 3)`` as requests of the QUARTZ lane ``tictactoe``."""

    name = "tictactoe"

    def __init__(self):
        self.game = MNK(3, 3, 3)

    def position(self, state):
        return dict(board=[(0, 1, -1)[c] for c in state], player=1 if self.game.mover(state) == 1 else -1)


class QuartzMemo:
    """Memo of engine answers. A hit is the move the same binary gave to the same request.

    The key holds the server identity, the way, the game, the board, the side
    to move and every control field. With ``verify`` a share of the hits is
    asked again; a different move raises :class:`clipr_net.cache.CacheCorrupt`
    and empties the memo. ``digest`` is passed to the underlying
    :class:`clipr_net.cache.ExactMemo`: full keys are stored, so two positions
    with the same digest never share an answer.
    """

    def __init__(self, server, capacity=65536, verify=0.0, seed=0, digest=None, retries=0):
        self.server, self.retries = server, retries
        self.memo = ExactMemo(capacity, verify, seed, digest)

    @property
    def stats(self):
        return self.memo.stats

    def move(self, game, *, way="direct", board, player, **control):
        """The move for a position given as a raw board. Returns ``(move, response or None)``;
        the response is ``None`` on a hit."""
        key = state_key(way, game, np.asarray(board, dtype=np.int8), int(player),
                        json.dumps(control, sort_keys=True, separators=(",", ":")))
        fresh = []

        def compute(rows):
            fresh.append(self.server.move(game, way=way, board=board, player=player, retries=self.retries, **control))
            if fresh[-1]["clipr_way"] != way:
                raise QuartzError("way_mismatch", "a fallback answer is not stored under the requested way")
            return [int(fresh[-1]["move"])] * len(rows)

        move = self.memo.evaluate(self.server.identity, [key], compute)[0]
        return move, (fresh[-1] if fresh else None)


class QuartzPlayer:
    """A player for :func:`clipr_net.games.play_game` whose moves come from the server.

    An answer that is illegal in the CLIPR rules raises; it is never replaced.
    ``ways`` counts the answers by the way that produced them.
    """

    def __init__(self, server, mapping, *, way="direct", fallback=False, retries=0, memo=None, **control):
        if memo is not None and fallback:
            raise ContractError("a memo stores one way per key; do not combine it with fallback")
        self.server, self.mapping, self.way, self.fallback = server, mapping, way, fallback
        self.retries, self.memo, self.control = retries, memo, control
        self.ways = dict.fromkeys(WAYS, 0)
        self.retried = 0

    def __call__(self, state):
        position = self.mapping.position(state)
        if self.memo is not None:
            move, _ = self.memo.move(self.mapping.name, way=self.way, **position, **self.control)
            self.ways[self.way] += 1
        else:
            out = self.server.move(self.mapping.name, way=self.way, fallback=self.fallback, retries=self.retries,
                                   **position, **self.control)
            move = out["move"]
            self.ways[out["clipr_way"]] += 1
            self.retried += out["clipr_retries"]
        legal = self.mapping.game.legal(state)
        if not (0 <= move < len(legal) and legal[move]):
            raise ContractError(f"the server answered the illegal move {move}")
        return int(move)
