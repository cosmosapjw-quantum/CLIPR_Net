"""PUCT search over a game interface with a memoized policy and value evaluator.

An evaluator maps a state to a prior over actions (zero on illegal ones) and a
value for the player to move. :class:`NetEvaluator` wraps a network whose
output is ``actions`` policy logits followed by one value logit. With an
:class:`clipr_net.cache.ExactMemo` it returns the stored output of the same
model version on the same state and legal set, so a search with the memo
visits the same nodes as a search without it and only pays for distinct states.

The selection score of action ``a`` at a node with ``n`` completed visits is

    Q(a) + c * P(a) * sqrt(n + 1) / (1 + N(a)),

with ``Q = 0`` for an unvisited action and ties resolved to the lowest index.
Values are stored in the frame of the player who moves at the parent.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from numbers import Complex, Integral, Real

import numpy as np

from .cache import state_key
from .contract import ContractError
from .cost import NULL
from .games import MNK

__all__ = ["NetEvaluator", "Result", "Search", "TableEvaluator", "greedy"]


def _is_real_candidate(x):
    if isinstance(x, (str, bytes, bytearray, memoryview)):
        return False
    kind = type(x)
    if not (hasattr(kind, "__float__") or hasattr(kind, "__index__")):
        return False
    return not (isinstance(x, Complex) and not isinstance(x, Real))


def _is_finite_real(x):
    if not _is_real_candidate(x):
        return False
    try:
        return math.isfinite(x)
    except (TypeError, ValueError, OverflowError):
        return False


def _game_value(x):
    """Validate a signed game reward before negamax touches its representation."""
    message = "the evaluator or game must return a finite value in [-1, 1]"
    if isinstance(x, (bool, np.bool_, np.ndarray, np.timedelta64)) or not _is_real_candidate(x):
        raise ContractError(message)
    try:
        v = float(x)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ContractError(message) from exc
    if not -1.0 <= v <= 1.0:
        raise ContractError(message)
    # Preserve the documented/tested float32 leaf representation. All other
    # arithmetic, in particular negation of unsigned integers, uses Python float.
    return x if type(x) is np.float32 else v


@dataclass(frozen=True)
class Result:
    action: int
    visits: tuple
    value: float
    simulations: int
    evaluations: int


class TableEvaluator:
    """Priors and values read from tables indexed by ``index(state)``."""

    def __init__(self, prior, value, index):
        self.prior, self.value, self.index = prior, value, index
        self.requests = 0

    def __call__(self, state):
        self.requests += 1
        i = self.index(state)
        return self.prior[i], self.value[i]


class NetEvaluator:
    """Policy and value of one state from a network, legal-masked and optionally memoized.

    net       maps a float tensor ``1 x C x H x W`` to ``1 x (actions + 1)`` logits
    version   name of the weights; part of every memo key
    memo      optional :class:`clipr_net.cache.ExactMemo`
    device    target device; ``None`` (default) follows ``net``'s first
              parameter device, falling back to ``"cpu"`` when parameterless

    The memo trusts ``version``: weights changed in place under the same
    version, or a network sampled in training mode, are served from the memo;
    give new weights a new version. A non-finite network output is replaced by
    the uniform prior over legal actions and value 0, and counted in
    ``fallbacks``.

    A memo hit still pays for CPU encoding and key construction. The key binds
    the exact network input (including shape and dtype), device, game family,
    legal mask, state and, for MNK, the winning length.
    """

    def __init__(self, game, net, version, memo=None, device=None, meter=NULL):
        import torch

        self._torch = torch
        self.game, self.net, self.version, self.memo = game, net, str(version), memo
        if device is None:
            params = getattr(net, "parameters", None)
            if callable(params):
                try:
                    first = next(params())
                except StopIteration:
                    resolved = torch.device("cpu")
                else:
                    resolved = torch.device(first.device)
            else:
                resolved = torch.device("cpu")
        else:
            resolved = torch.device(device)
        self.device, self.meter = resolved, meter
        self.requests = self.forwards = self.fallbacks = 0

    def _forward(self, encoded, legal):
        torch = self._torch
        self.forwards += 1
        with self.meter.phase("h2d", 1):
            x = torch.from_numpy(encoded).unsqueeze(0).to(self.device)
        with self.meter.phase("network", 1), torch.no_grad():
            try:
                raw = self.net(x)[0]
            except ArithmeticError:
                out = np.full(self.game.actions + 1, np.nan)
                failed = True
            else:
                failed = False
        if not failed:
            with self.meter.phase("d2h", 1), torch.no_grad():
                out = raw.double().cpu().numpy()
        if out.shape != (self.game.actions + 1,):
            raise ContractError("the network must return actions + 1 logits per state")
        packed = np.zeros(self.game.actions + 1)
        if np.isfinite(out).all():
            logits = np.where(legal, out[:-1], -np.inf)
            p = np.exp(logits - logits.max())
            packed[:-1], packed[-1] = p / p.sum(), math.tanh(out[-1])
        else:
            self.fallbacks += 1
            packed[:-1] = legal / legal.sum()
        return packed

    def __call__(self, state):
        self.requests += 1
        legal = self.game.legal(state)
        if not legal.any():
            raise ContractError("no legal action in a state that is not terminal")
        with self.meter.phase("encode", 1):
            encoded = self.game.encode(state)
        if self.memo is None:
            packed = self._forward(encoded, legal)
        else:
            with self.meter.phase("key", 1):
                # game.key is local to the game. Equal flattened bytes can
                # denote distinct tensor geometries or distinct rule sets.
                kind = type(self.game)
                key = state_key(
                    "NetEvaluator/v2", kind.__module__, kind.__qualname__,
                    self.game.k if isinstance(self.game, MNK) else "",
                    str(self.device), self.game.key(state), legal, encoded,
                )
            with self.meter.phase("memo", 1):
                packed = self.memo.evaluate(self.version, [key], lambda rows: [self._forward(encoded, legal)])[0]
        return packed[:-1], float(packed[-1])


def greedy(evaluator):
    """Player that takes the largest prior, without search."""
    return lambda state: int(np.argmax(evaluator(state)[0]))


class _Node:
    __slots__ = ("state", "prior", "legal", "n", "visits", "sums", "children")

    def __init__(self, state, prior, legal):
        self.state, self.prior, self.legal = state, prior, legal
        self.n = 0
        self.visits = [0] * len(prior)
        self.sums = [0.0] * len(prior)
        self.children = [None] * len(prior)


class Search:
    """Deterministic PUCT. One evaluation per expanded node, none batched.

    ``clock`` times a search that is given ``seconds``. The default is wall time;
    ``time.process_time`` charges only the CPU time of this process, which keeps
    a budget comparable on a host that other jobs share.
    """

    def __init__(self, game, evaluator, c_puct=1.5, clock=time.perf_counter):
        if not (isinstance(c_puct, Real) and not isinstance(c_puct, bool)
                and _is_finite_real(c_puct) and c_puct > 0):
            raise ContractError("c_puct must be positive and finite")
        self.game, self.evaluator, self.c, self.clock = game, evaluator, float(c_puct), clock
        self.simulations = self.evaluations = self.calls = 0

    def _node(self, state, prior=None):
        value = None
        if prior is None:
            prior, value = self.evaluator(state)
            self.evaluations += 1
            value = _game_value(value)
        legal = [int(a) for a in np.flatnonzero(self.game.legal(state))]
        if not legal:
            raise ContractError("no legal action in a state that is not terminal")
        try:
            iterator = iter(prior)
        except TypeError as error:
            raise ContractError("provide one finite nonnegative prior weight per action") from error
        weights = []
        for p in iterator:
            if not _is_real_candidate(p):
                raise ContractError("provide one finite nonnegative prior weight per action")
            try:
                weights.append(float(p))
            except (TypeError, ValueError, OverflowError) as error:
                raise ContractError("provide one finite nonnegative prior weight per action") from error
        if len(weights) != self.game.actions or any(not math.isfinite(p) or p < 0 for p in weights):
            raise ContractError("provide one finite nonnegative prior weight per action")
        return _Node(state, weights, legal), value

    def run(self, state, simulations=None, seconds=None, prior=None):
        """Use a positive simulation count or a positive, finite soft time budget.

        Invalid arguments raise :class:`ContractError` and change no counter.
        Charge root evaluation inside the deadline. An already started root or
        simulation can overrun. On root expiry, return the legal prior argmax
        with zero visits. Time spent computing a caller's prior is external.
        """
        if (simulations is None) == (seconds is None):
            raise ContractError("give exactly one of simulations and seconds")
        if simulations is not None and (not isinstance(simulations, Integral)
                                        or isinstance(simulations, bool) or simulations <= 0):
            raise ContractError("simulations must be a positive integer")
        if seconds is not None and (not isinstance(seconds, Real) or isinstance(seconds, bool)
                                    or not _is_finite_real(seconds) or seconds <= 0):
            raise ContractError("seconds must be positive and finite")
        deadline = None if seconds is None else self.clock() + seconds
        if deadline is not None and not math.isfinite(deadline):
            raise ContractError("the deadline must be finite")
        if self.game.outcome(state) is not None:
            raise ContractError("cannot search from a finished game")
        game = self.game
        before = self.evaluations
        root, value = self._node(state, prior)
        if prior is not None:
            self.evaluations += 1  # the caller paid for this prior; count it as the root evaluation
        root_value = 0.0 if value is None else float(value)
        done = 0
        while True:
            if deadline is None:
                if done >= simulations:
                    break
            else:
                now = self.clock()
                if not math.isfinite(now):
                    raise ContractError("the search clock must be finite")
                if now >= deadline:
                    break
            node, path = root, []
            while True:
                scale = self.c * math.sqrt(node.n + 1)
                if not math.isfinite(scale):
                    raise ContractError("non-finite PUCT scale")
                top, best = -math.inf, -1
                for a in node.legal:
                    count = node.visits[a]
                    score = (node.sums[a] / count if count else 0.0) + node.prior[a] * scale / (1 + count)
                    if not math.isfinite(score):
                        raise ContractError("non-finite PUCT score")
                    if score > top:
                        top, best = score, a
                path.append((node, best))
                child = node.children[best]
                if child is None:
                    after = game.play(node.state, best)
                    val = game.outcome(after)
                    if val is None:
                        node.children[best], val = self._node(after)
                    else:
                        val = float(_game_value(val))
                        node.children[best] = val  # terminal: remember the result
                    break
                if isinstance(child, float):
                    val = child
                    break
                node = child
            val = float(val)
            for parent, a in reversed(path):
                val = -val
                parent.n += 1
                parent.visits[a] += 1
                parent.sums[a] += val
            done += 1
        self.simulations += done
        self.calls += 1
        visits = tuple(root.visits)
        action = max(root.legal, key=(visits if done else root.prior).__getitem__)
        mean = root.sums[action] / visits[action] if visits[action] else root_value
        return Result(action, visits, mean, done, self.evaluations - before)

    def player(self, simulations=None, seconds=None):
        """A player for :func:`clipr_net.games.play_game`."""
        return lambda state: self.run(state, simulations, seconds).action
