"""Quick checks of an installed copy. They need no file of the source checkout.

``clipr check`` runs them and exits with status 1 if one fails. Each check
states one property the release relies on and tests it on a small instance. A
check that cannot run here, such as the QUARTZ client without a server binary,
is reported with ``ok`` set to ``None``.
"""

from __future__ import annotations

import os
import tempfile
import time

import numpy as np

__all__ = ["run"]


def _estimator():
    from . import estimate

    x = np.tile(np.arange(64), (4, 1))
    y = (x % 2).astype(int)
    d = np.zeros(64, dtype=int)
    assert estimate(d, d, x, y) == (0.0, 0.0)
    return "equal policies have zero estimated difference"


def _default_stream():
    from . import reuse, stream

    out = stream.run(8701, "mixed", blocks=2)
    old = reuse.trial(8701, "mixed", "mlp", "direct", steps=12)["rows"][:2]
    assert out["tables"] == [r["table"] for r in old] and out["block_hits"] == [r["hits"] for r in old]
    assert not out["research"] and not out["fallbacks"]
    return f"the default stream equals the archived direct trial ({out['hits']} hits in 2 blocks)"


def _research_gate():
    from . import stream
    from .contract import ContractError
    from .policies import DEFAULT, RESEARCH

    for policy in RESEARCH:
        try:
            stream.run(8701, "mixed", policy=policy, blocks=1)
        except ContractError as error:
            assert "research feature" in str(error)
        else:
            raise AssertionError(f"{policy} ran without research=True")
    return f"{len(RESEARCH)} policies besides {DEFAULT!r} refuse to run without research=True"


def _safe_path():
    from . import stream

    class Broken:
        def table(self, scores, x, y, t):
            raise RuntimeError("optional feature failed")

    plain = stream.run(8701, "mixed", blocks=3)
    out = stream.run(8701, "mixed", blocks=3, chooser=Broken(), research=True)
    assert out["tables"] == plain["tables"] and [f["block"] for f in out["fallbacks"]] == [1, 2]
    return "a failing policy leaves the direct table and is recorded"


def _leak():
    from . import sixbit, stream
    from .contract import leak_check
    from .world import T

    def controller():
        return sixbit.BlockTableController(stream.learner(seed=8701)[0], sixbit.environment(8701, "mixed", 2)[1])

    report = leak_check(lambda: sixbit.environment(8701, "mixed", 2)[0], controller, 2 * T, (5, T + 9, 2 * T - 1))
    return f"decisions survive {sum(report.values())} hidden perturbations at 3 checkpoints"


def _ledger():
    from .ledger import Ledger

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "journal")
        ledger = Ledger("check", lifetime=5, journal=path)
        a, b, c = (ledger.issue(t, 1, delay=1) for t in range(3))
        assert ledger.resolve(a, 1, 2)[0] == "applied" and ledger.resolve(a, 1, 2)[0] != "applied"
        assert ledger.resolve(b, 0, 1)[0] == "early" and ledger.resolve(c, 1, 99)[0] == "late"
        ledger.check()
        live = ledger.digest()
        ledger.close()
        assert Ledger.recover(path).digest() == live
    return "one application per issue, early and late answers refused, journal recovered to the same state"


def _board():
    import torch

    from .board import BoardConfig, RelationalBoard

    torch.manual_seed(0)
    net = RelationalBoard(BoardConfig(3, 3, 3, 10, hidden=8, bound=0.5)).eval()
    x = torch.randn(12, 3, 3, 3)
    fired = []
    hooks = [m.register_forward_hook(lambda *a: fired.append(1)) for m in net.paid().values()]
    with torch.no_grad():
        direct = net(x, torch.empty(0, dtype=torch.long))
        assert not fired, "the relational branch ran for an empty selection"
        dense = net(x)
        assert fired and torch.equal(net(x, torch.arange(12)), dense)
        lazy = net(x, "strict")
    for h in hooks:
        h.remove()
    assert torch.equal(lazy.argmax(1), dense.argmax(1)) and (dense - direct).abs().max() <= 0.5 + 1e-6
    return "empty selection skips the branch, full selection equals the dense pass, strict selection agrees on this fixture"


def _memo():
    from .cache import ExactMemo, state_key

    memo, calls = ExactMemo(), []
    keys = [state_key("position", np.arange(3)), state_key("position", np.arange(4))]
    for _ in range(2):
        memo.evaluate("v1", keys, lambda rows: [calls.append(r) or r for r in rows])
    assert len(calls) == 2 and memo.stats["hits"] == 2
    return "a repeated key is answered from the memo"


def _search():
    from .games import MNK, play_game, solve
    from .search import Search

    game = MNK()
    value, table = solve(game)

    def exact(state):
        legal = np.flatnonzero(game.legal(state))
        after = np.array([-table[game.key(game.play(state, int(a)))] for a in legal])
        prior = np.zeros(game.actions)
        prior[legal[after == after.max()]] = 1 / (after == after.max()).sum()
        return prior, table[game.key(state)]

    player = Search(game, exact).player(24)
    assert play_game(game, player, player)[0] == value == 0.0
    return "search with an exact evaluator keeps the value of tic-tac-toe"


def _quartz():
    from .quartz import QuartzServer, TicTacToe

    binary = os.environ.get("QUARTZ_BIN")
    if not binary:
        return None
    ttt = TicTacToe()
    with tempfile.TemporaryDirectory() as scratch, QuartzServer(binary, cwd=scratch) as q:
        out = q.move("tictactoe", iters=16, seed=7, **ttt.position(ttt.game.initial()))
        safe = q.move("tictactoe", way="gpu", fallback=True, iters=16, seed=7, **ttt.position(ttt.game.initial()))
        assert ttt.game.legal(ttt.game.initial())[out["move"]] and safe["clipr_way"] in ("gpu", "direct")
        return f"server {q.info.get('version')} answers; a request for the GPU way was served as {safe['clipr_way']}"


CHECKS = (
    ("estimator", _estimator), ("default stream", _default_stream), ("research gate", _research_gate),
    ("safe path", _safe_path), ("information boundary", _leak), ("ledger", _ledger), ("board", _board),
    ("memo", _memo), ("search", _search), ("quartz client", _quartz),
)


def run(names=None):
    """Run the checks. Returns one ``dict(name, ok, detail, seconds)`` per check."""
    import torch

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    out = []
    try:
        for name, check in CHECKS:
            if names and name not in names:
                continue
            start = time.perf_counter()
            try:
                detail = check()
                ok = None if detail is None else True
                detail = "not run: set QUARTZ_BIN to a server binary" if detail is None else detail
            except Exception as error:  # a failed check is a result, not a crash of the command
                ok, detail = False, f"{type(error).__name__}: {error}"
            out.append(dict(name=name, ok=ok, detail=detail, seconds=round(time.perf_counter() - start, 3)))
    finally:
        torch.set_num_threads(threads)
    return out
