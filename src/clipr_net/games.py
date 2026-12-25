"""Small two-player games behind one interface: legal sets, transitions, outcomes, keys.

A game is alternating, zero-sum and fully observed. The interface is

actions            number of action indices
legal(state)       boolean vector over actions
play(state, a)     successor state; the opponent is to move
outcome(state)     ``None`` while play continues, else the result for the player
                   to move: +1 win, 0 draw, -1 loss
encode(state)      float32 planes ``C x H x W`` from the mover's point of view
key(state)         bytes that identify the state and whose turn it is

States are hashable and immutable. :func:`solve` returns exact values by
exhaustive search and serves as an evaluator that is independent of any network.
"""

from __future__ import annotations

from numbers import Integral

import numpy as np

from .contract import ContractError

__all__ = ["MNK", "Ring", "play_game", "solve"]


class MNK:
    """``k`` in a row on a ``rows x cols`` board. Tic-tac-toe is ``MNK(3, 3, 3)``.

    A state is a tuple of cells: 0 empty, 1 first player, 2 second player.
    """

    planes = 3

    def __init__(self, rows=3, cols=3, k=3):
        if not (1 <= k <= max(rows, cols) and rows >= 1 and cols >= 1 and rows * cols >= 2):
            raise ContractError("need a board of at least two cells and 1 <= k <= longest side")
        self.rows, self.cols, self.k = rows, cols, k
        self.actions = rows * cols
        self.shape = (self.planes, rows, cols)
        lines = []
        for r in range(rows):
            for c in range(cols):
                for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                    cells = [(r + i * dr, c + i * dc) for i in range(k)]
                    if all(0 <= rr < rows and 0 <= cc < cols for rr, cc in cells):
                        lines.append(tuple(rr * cols + cc for rr, cc in cells))
        self._lines = lines

    def initial(self):
        return (0,) * self.actions

    def mover(self, state):
        return 1 if state.count(1) == state.count(2) else 2

    def legal(self, state):
        return np.array([c == 0 for c in state])

    def play(self, state, action):
        if not 0 <= action < self.actions or state[action] != 0 or self.outcome(state) is not None:
            raise ContractError(f"illegal action {action}")
        cells = list(state)
        cells[action] = self.mover(state)
        return tuple(cells)

    def outcome(self, state):
        last = 3 - self.mover(state)  # the player who moved last
        if any(all(state[i] == last for i in line) for line in self._lines):
            return -1.0
        return 0.0 if 0 not in state else None

    def encode(self, state):
        me = self.mover(state)
        board = np.array(state).reshape(self.rows, self.cols)
        return np.stack((board == me, board == 3 - me, board == 0)).astype(np.float32)

    def key(self, state):
        return bytes(state)


class Ring:
    """Tokens on a ring of ``sites`` sites, at most two per site.

    A move takes one token from a site that has one. If both neighbours hold
    tokens it also takes one from a neighbour: the next site if the chosen
    site held two tokens, the previous one otherwise. The player who takes the
    last token wins. A state is a tuple of counts.
    """

    planes = 3

    def __init__(self, sites=8, start=None):
        if sites < 3:
            raise ContractError("a ring needs at least three sites")
        self.sites = self.actions = sites
        self.shape = (self.planes, 1, sites)
        self._start = tuple(start) if start is not None else (2,) * sites
        if len(self._start) != sites or any(c not in (0, 1, 2) for c in self._start):
            raise ContractError("start must give 0, 1 or 2 tokens per site")

    def initial(self):
        return self._start

    def legal(self, state):
        return np.array([c > 0 for c in state])

    def play(self, state, action):
        d = self.sites
        if not 0 <= action < d or state[action] == 0:
            raise ContractError(f"illegal action {action}")
        cells = list(state)
        cells[action] -= 1
        if state[action - 1] and state[(action + 1) % d]:
            cells[(action + (1 if state[action] == 2 else -1)) % d] -= 1
        return tuple(cells)

    def outcome(self, state):
        return None if any(state) else -1.0

    def encode(self, state):
        counts = np.array(state)
        return np.stack((counts == 0, counts == 1, counts == 2)).astype(np.float32)[:, None, :]

    def key(self, state):
        return bytes(state)

    def index(self, state):
        """Base-3 index with the first site most significant, as in the archived engine."""
        out = 0
        for c in state:
            out = 3 * out + c
        return out


def solve(game, state=None, table=None):
    """Exact value of ``state`` for the player to move, by exhaustive negamax.
    ``table`` collects the value of every state reached, keyed by ``game.key``."""
    table = {} if table is None else table
    state = game.initial() if state is None else state

    def value(s):
        k = game.key(s)
        if k in table:
            return table[k]
        out = game.outcome(s)
        if out is None:
            out = max(-value(game.play(s, int(a))) for a in np.flatnonzero(game.legal(s)))
        table[k] = out
        return out

    return value(state), table


def play_game(game, first, second, state=None, limit=10000):
    """Play one game. ``first`` and ``second`` map a state to an action.

    Returns the result for the first player (+1, 0, -1) and the list of moves.
    An action must be an integer (``int`` or NumPy integer scalar, not
    ``bool``; 0-d arrays and tensor scalars are refused) in range and legal;
    otherwise :class:`ContractError` is raised without coercion.
    """
    state = game.initial() if state is None else state
    players, moves = (first, second), []
    for ply in range(limit):
        result = game.outcome(state)
        if result is not None:
            return (result if ply % 2 == 0 else -result), moves
        action = players[ply % 2](state)
        if not isinstance(action, Integral) or isinstance(action, bool):
            raise ContractError(f"non-integer action {action!r} at ply {ply}")
        action = int(action)
        legal = game.legal(state)
        if not 0 <= action < len(legal) or not legal[action]:
            raise ContractError(f"illegal action {action} at ply {ply}")
        moves.append(action)
        state = game.play(state, action)
    raise ContractError("game did not end within the ply limit")
