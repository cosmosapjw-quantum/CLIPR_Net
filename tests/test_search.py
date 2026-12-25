"""P7. Game interface, PUCT search, memoized evaluation and the eight-site ring regression."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from clipr_net.board import BoardConfig, RelationalBoard
from clipr_net.cache import ExactMemo
from clipr_net.contract import ContractError
from clipr_net.games import MNK, Ring, play_game, solve
from clipr_net.search import NetEvaluator, Search, greedy

torch.set_num_threads(1)
ENGINE = Path(__file__).resolve().parents[1] / "studies" / "azopen" / "engine"

REGRESSION = r"""
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import board8 as e
from clipr_net.games import Ring, solve
from clipr_net.search import Search, TableEvaluator

game = Ring(8)
states = [tuple(int(c) for c in row) for row in e.B]
assert all(game.index(s) == i for i, s in enumerate(states))
moves = 0
for i, s in enumerate(states):
    assert [int(a) for a in np.flatnonzero(game.legal(s))] == e.LEGAL[i]
    for a in e.LEGAL[i]:
        assert game.index(game.play(s, a)) == e.NEXT[i][a]
        moves += 1
exact = e.solve()
table = {}
for i, s in enumerate(states[1:], start=1):
    assert solve(game, s, table)[0] == exact[i]
rng = np.random.default_rng(5)
p = rng.dirichlet(np.ones(8), e.S)
v = rng.uniform(-1, 1, e.S)
old = e.Search(p.tolist(), v.tolist())
new = Search(game, TableEvaluator(p, v, game.index), c_puct=1.5)
checked = 0
for st in rng.choice(np.arange(1, e.S), 600, replace=False):
    for budget in (1, 5, 12):
        prior = None if budget != 5 else rng.dirichlet(np.ones(8)).tolist()
        a, hist = old(int(st), prior, budget)
        r = new.run(states[st], simulations=budget, prior=prior)
        assert (a, tuple(hist)) == (r.action, r.visits), (st, budget)
        checked += 1
assert (old.evals, old.sims, old.calls) == (new.evaluations, new.simulations, new.calls)
print("ok", moves, checked, old.evals)
"""


@pytest.mark.skipif(not ENGINE.is_dir(), reason="needs the source checkout")
def test_ring_search_reproduces_the_archived_engine():
    out = subprocess.run([sys.executable, "-c", REGRESSION, str(ENGINE)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    tag, moves, checked, evals = out.stdout.split()
    assert tag == "ok" and int(checked) == 1800 and int(moves) > 30000 and int(evals) > 1800


def exact_evaluator(game):
    value, table = solve(game)

    def evaluate(state):
        legal = np.flatnonzero(game.legal(state))
        after = np.array([-table[game.key(game.play(state, int(a)))] for a in legal])
        prior = np.zeros(game.actions)
        prior[legal[after == after.max()]] = 1 / (after == after.max()).sum()
        return prior, float(table[game.key(state)])

    return evaluate, table, value


def test_games_have_exact_values_and_checked_moves():
    ttt = MNK()
    value, table = solve(ttt)
    assert value == 0 and len(table) == 5478
    assert solve(MNK(3, 3, 2))[0] == 1 and solve(MNK(2, 2, 2))[0] == 1 and solve(MNK(1, 2, 2))[0] == 0
    wide = MNK(3, 4, 3)
    assert wide.actions == 12 and wide.encode(wide.initial()).shape == (3, 3, 4) == wide.shape
    s = ttt.play(ttt.initial(), 4)
    assert ttt.mover(s) == 2 and ttt.encode(s)[1, 1, 1] == 1 and ttt.encode(s)[2].sum() == 8
    assert ttt.key(s) != ttt.key(ttt.play(ttt.initial(), 0)) and not ttt.legal(s)[4]
    for bad in (4, 9, -1):
        with pytest.raises(ContractError):
            ttt.play(s, bad)
    won = (1, 1, 1, 2, 2, 0, 0, 0, 0)
    assert ttt.outcome(won) == -1 and ttt.outcome((1, 2, 1, 1, 2, 2, 2, 1, 1)) == 0
    with pytest.raises(ContractError):
        ttt.play(won, 5)
    ring = Ring(5, start=(1, 0, 2, 1, 0))
    assert ring.play(ring.initial(), 0) == (0, 0, 2, 1, 0) and ring.outcome((0,) * 5) == -1
    assert Ring(5).play((2, 2, 2, 2, 2), 0) == (1, 1, 2, 2, 2)  # two tokens: the next site also loses one
    assert Ring(5).play((1, 2, 2, 2, 2), 0) == (0, 2, 2, 2, 1)  # one token: the previous site does
    for bad in (dict(sites=2), dict(sites=4, start=(3, 0, 0, 0)), dict(sites=4, start=(1, 1))):
        with pytest.raises(ContractError):
            Ring(**bad)
    with pytest.raises(ContractError):
        play_game(ttt, lambda s: 0, lambda s: 0)  # the second player repeats an occupied cell


def test_search_with_an_exact_evaluator_never_gives_up_value():
    for game in (MNK(), Ring(5), MNK(3, 4, 3)):
        evaluate, table, value = exact_evaluator(game)
        searcher = Search(game, evaluate)
        best = lambda s: int(np.argmax(evaluate(s)[0]))
        assert play_game(game, searcher.player(40), best)[0] == value
        assert play_game(game, best, searcher.player(40))[0] == value
        rng = np.random.default_rng(3)
        chaos = lambda s: int(rng.choice(np.flatnonzero(game.legal(s))))
        for _ in range(20):  # against any opponent the result is at least the game value
            assert play_game(game, searcher.player(40), chaos)[0] >= value
            assert play_game(game, chaos, searcher.player(40))[0] <= value  # the first player gets at most the value


def test_search_without_knowledge_finds_one_move_tactics():
    game = MNK()
    blind = Search(game, lambda s: (game.legal(s) / game.legal(s).sum(), 0.0))
    win = (1, 1, 0, 2, 2, 0, 0, 0, 0)  # first player completes the top row
    block = (1, 1, 0, 0, 2, 0, 0, 0, 0)  # second player must take cell 2
    assert blind.run(win, simulations=200).action == 2
    assert blind.run(block, simulations=2000).action == 2
    with pytest.raises(ContractError):
        blind.run((1, 1, 1, 2, 2, 0, 0, 0, 0), simulations=5)
    with pytest.raises(ContractError):
        blind.run(win)
    with pytest.raises(ContractError):
        blind.run(win, simulations=5, seconds=1.0)
    timed = blind.run(win, seconds=0.02)
    assert timed.simulations >= 1 and sum(timed.visits) == timed.simulations
    ticks = iter(range(100))  # a clock that advances one unit per reading: the budget is in its units
    counted = Search(game, blind.evaluator, clock=lambda: next(ticks)).run(win, seconds=5)
    assert counted.simulations == 4  # the root costs one tick under the same deadline


def network(game, seed=0):
    torch.manual_seed(seed)
    c, h, w = game.shape
    return RelationalBoard(BoardConfig(c, h, w, game.actions + 1, hidden=16))


def test_memo_gives_the_same_search_for_fewer_network_calls():
    game = MNK()
    net = network(game)
    plain = NetEvaluator(game, net, "w1")
    cached = NetEvaluator(game, net, "w1", memo=ExactMemo(capacity=100000))
    a, b = Search(game, plain), Search(game, cached)
    state, moves = game.initial(), 0
    while game.outcome(state) is None:
        ra, rb = a.run(state, simulations=96), b.run(state, simulations=96)
        assert ra == rb and game.legal(state)[ra.action]
        state, moves = game.play(state, ra.action), moves + 1
    assert plain.requests == cached.requests == plain.forwards > cached.forwards > 0
    assert cached.memo.stats["hits"] == cached.requests - cached.forwards
    # other weights never read these entries, and a new game can
    other = NetEvaluator(game, network(game, 1), "w2", memo=cached.memo)
    before = len(cached.memo)
    Search(game, other).run(game.initial(), simulations=8)
    assert other.forwards == other.requests > 0 and len(cached.memo) == before + other.forwards
    again = NetEvaluator(game, net, "w1", memo=cached.memo)
    Search(game, again).run(game.initial(), simulations=96)
    assert again.forwards == 0 and again.requests > 0


def test_same_position_by_another_move_order_is_one_evaluation():
    game = MNK()
    memo = ExactMemo()
    evaluator = NetEvaluator(game, network(game), "w", memo=memo)
    one = game.play(game.play(game.play(game.initial(), 0), 4), 8)
    two = game.play(game.play(game.play(game.initial(), 8), 4), 0)
    assert one == two and game.key(one) == game.key(two)
    p1, v1 = evaluator(one)
    p2, v2 = evaluator(two)
    assert evaluator.forwards == 1 and np.array_equal(p1, p2) and v1 == v2
    # same stones, other side to move: a different key and a different evaluation
    mirror = tuple({0: 0, 1: 2, 2: 1}[c] for c in one)
    assert game.key(mirror) != game.key(one)
    assert p1[[0, 4, 8]].sum() == 0 and p1.sum() == pytest.approx(1.0) and -1 < v1 < 1


def test_a_faulty_network_falls_back_to_legal_uniform_play():
    game = MNK()

    class Broken(torch.nn.Module):
        def forward(self, x):
            return torch.full((1, 10), float("nan"))

    evaluator = NetEvaluator(game, Broken(), "bad")
    result, moves = play_game(game, Search(game, evaluator).player(30), greedy(evaluator))
    assert evaluator.fallbacks == evaluator.forwards > 0 and len(moves) >= 5 and result in (-1, 0, 1)
    prior, value = evaluator(game.initial())
    assert np.allclose(prior, 1 / 9) and value == 0.0
    net = network(game)
    with torch.no_grad():
        net.base[-1].bias[0] = float("inf")  # the direct path itself fails
    poisoned = NetEvaluator(game, net, "inf")
    assert np.allclose(poisoned(game.initial())[0], 1 / 9) and poisoned.fallbacks == 1

    class Short(torch.nn.Module):
        def forward(self, x):
            return torch.zeros(1, 9)

    with pytest.raises(ContractError):
        NetEvaluator(game, Short(), "short")(game.initial())


def test_net_evaluator_default_device_follows_network():
    import inspect

    game = MNK()
    sig = inspect.signature(NetEvaluator.__init__)
    assert sig.parameters["device"].default is None

    class Empty(torch.nn.Module):
        def forward(self, x):
            return torch.zeros(1, 10)

    assert NetEvaluator(game, Empty(), "empty").device == torch.device("cpu")
    assert NetEvaluator(game, lambda x: torch.zeros(1, 10), "fn").device == torch.device("cpu")

    class MetaNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1, device="meta"))

        def forward(self, x):
            return torch.zeros(1, 10)

    assert NetEvaluator(game, MetaNet(), "meta").device == torch.device("meta")
    assert NetEvaluator(game, MetaNet(), "meta", device="cpu").device == torch.device("cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_net_evaluator_default_device_cuda():
    game = MNK()
    net = network(game).cuda()
    ev = NetEvaluator(game, net, "w_cuda")
    assert ev.device.type == "cuda"
    prior, value = ev(game.initial())
    assert prior.shape == (game.actions,) and np.isfinite(value)
