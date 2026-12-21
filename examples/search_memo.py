"""A search that pays for each distinct position once.

    python examples/search_memo.py
"""

import torch

from clipr_net.board import BoardConfig, RelationalBoard
from clipr_net.cache import ExactMemo
from clipr_net.games import MNK, play_game
from clipr_net.search import NetEvaluator, Search

torch.manual_seed(0)
torch.set_num_threads(1)

game = MNK(3, 3, 3)  # tic-tac-toe; MNK(3, 4, 3) and other boards use the same interface
# Nine policy outputs and one value output. The weights are untrained: the example is about the bookkeeping.
net = RelationalBoard(BoardConfig(3, 3, 3, game.actions + 1, hidden=16)).eval().requires_grad_(False)


def match(memo):
    evaluator = NetEvaluator(game, net, version="untrained-0", memo=memo)
    search = Search(game, evaluator)
    result, moves = play_game(game, search.player(48), search.player(48))
    return moves, result, evaluator.requests, evaluator.forwards


plain = match(None)
cached = match(ExactMemo())
print(f"without memo: moves {plain[0]}, {plain[3]} network evaluations")
print(f"with memo:    moves {cached[0]}, {cached[3]} network evaluations for {cached[2]} requests")
assert plain[:2] == cached[:2] and cached[3] < plain[3]  # same game, fewer evaluations
print("ok")
