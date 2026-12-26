"""Regression probes for search input identity, negamax and bounded time."""

import warnings
from decimal import Decimal

import numpy as np
import pytest

from clipr_net.cache import ExactMemo
from clipr_net.contract import ContractError
from clipr_net.games import MNK
from clipr_net.ledger import Ledger, LedgerCorrupt
from clipr_net.search import NetEvaluator, Search


@pytest.mark.parametrize("reverse", [False, True])
def test_memo_isolates_shape_and_rule_but_hits_identical_inputs(reverse):
    torch = pytest.importorskip("torch")

    def height_net(x):
        y = x.new_zeros((1, 7))
        y[0, x.shape[-2]] = 1
        return y

    memo = ExactMemo()
    games = [MNK(2, 3, 3), MNK(3, 2, 3), MNK(3, 2, 2)]
    if reverse:
        games.reverse()
    for game in games + games:
        state = game.initial()
        prior, v = NetEvaluator(game, height_net, "fixed", memo)(state)
        expected, value = NetEvaluator(game, height_net, "fixed")(state)
        assert np.array_equal(prior, expected) and v == value
        assert prior.argmax() == game.rows
    assert memo.stats["computed"] == 3 and memo.stats["hits"] == 3


def test_memo_sees_different_encodings_of_identical_state_bytes():
    torch = pytest.importorskip("torch")

    class Encoder(MNK):
        def __init__(self, tag):
            super().__init__()
            self.tag = tag

        def encode(self, state):
            x = super().encode(state)
            x[0, 0, 0] = self.tag
            return x

    def net(x):
        return torch.cat([x[:, 0].flatten(1), x[:, 0, 0, :1]], dim=1)

    memo = ExactMemo()
    for sign in (-1, 1):
        g = Encoder(sign)
        _, v = NetEvaluator(g, net, "fixed", memo)(g.initial())
        assert sign * v > 0
    assert memo.stats["computed"] == 2


@pytest.mark.parametrize("dtype", [np.uint8, np.uint64, np.int8, np.float32])
def test_negamax_uses_signed_values_at_every_depth(dtype):
    game = MNK()

    def run(v, n):
        def evaluator(s):
            w = game.legal(s) * np.array([1.] * 8 + [2.])
            return w / w.sum(), v

        return Search(game, evaluator).run(game.initial(), simulations=n)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for n in (2, 16, 64):
            got = run(dtype(1), n)
            assert got == run(1., n)
            assert -1 <= got.value <= 1
            if n == 2:
                assert (got.action, got.value) == (0, -1.)


@pytest.mark.parametrize("bad", [None, True, 1.1, -1.1, np.complex64(1), np.nan])
def test_reject_bad_leaf_even_when_prior_provided(bad):
    g = MNK()
    search = Search(g, lambda s: (g.legal(s), bad))
    with pytest.raises(ContractError, match="finite value"):
        search.run(g.initial(), simulations=1, prior=g.legal(g.initial()))
    assert search.calls == search.simulations == 0


def test_unsigned_terminal_outcome_and_invalid_outcome():
    class Tiny(MNK):
        def outcome(self, state):
            return None if state == self.initial() else self.result

    g = Tiny()
    search = Search(g, lambda s: (g.legal(s), 0.))
    g.result = np.uint8(1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert search.run(g.initial(), simulations=1).value == -1
    g.result = 2.
    with pytest.raises(ContractError):
        search.run(g.initial(), simulations=1)


MAX = 2**63 - 1


def test_clock_and_propensity_refusals_are_atomic_and_recoverable(tmp_path):
    path = tmp_path / "events"
    ledger = Ledger("test", lifetime=3, capacity=1, journal=path)
    before = ledger.state(), path.read_bytes()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for invalid in (np.complex64(.75 + .75j), np.complex128(.5), 1j):
            with pytest.raises(ContractError, match="propensity"):
                ledger.issue(0, 0, invalid)
        for tick, delay in [(MAX, 1), (MAX - 1, 2), (1, MAX)]:
            with pytest.raises(ContractError, match="due tick"):
                ledger.issue(tick, 0, delay=delay)
    assert before == (ledger.state(), path.read_bytes())
    r = ledger.issue(MAX - 1, 0, Decimal(".75"), delay=1)
    assert ledger.open[r.issue][1:3] == (MAX, MAX)
    ledger.compact()
    ledger.close()
    recovered = Ledger.recover(path)
    assert ledger.state() == recovered.state()
    assert recovered.resolve(r, 1, MAX)[0] == "applied"
    assert recovered.check()
    recovered.close()


def test_recover_refuses_unreachable_due_before_truncation(tmp_path):
    path = tmp_path / "events"
    ledger = Ledger("test", lifetime=1, journal=path)
    # Recreate a syntactically intact issue from the former unbounded sum.
    ledger._write('{"action":0,"due":9223372036854775808,"key":null,"model":"",'
                  '"op":"issue","p":1.0,"pop":"deploy","tick":9223372036854775807}')
    ledger.close()
    with path.open("ab") as f:
        f.write(b"torn")
    original = path.read_bytes()
    with pytest.raises(LedgerCorrupt, match="due tick"):
        Ledger.recover(path)
    assert path.read_bytes() == original
