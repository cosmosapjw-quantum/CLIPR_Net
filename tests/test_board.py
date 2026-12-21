"""P3. Dense equivalence, physical skipping, independent switches and certified selection."""

from itertools import product

import pytest
import torch
from torch.nn import functional as F

from clipr_net.board import LEGACY, BoardConfig, NumericalError, RelationalBoard, decide, sfl_loss
from clipr_net.contract import ContractError
from clipr_net.model import CliprBoard

torch.set_num_threads(1)
SWITCHES = dict(residual=False, wiring="chain", votes=False, binding=False, alin=False,
                neighbors="uniform", hr=False, crs=False, lc=False)


def objective(out, aux, x):
    loss = out.square().mean() + aux["base"].mean()
    if "prediction" in aux:
        loss = loss + F.mse_loss(aux["prediction"], x.flatten(2).transpose(1, 2))
    return loss


@pytest.mark.parametrize("style", sorted(LEGACY))
@pytest.mark.parametrize("shape", [(1, 2, 3, 4), (2, 3, 3, 5), (1, 1, 7, 3)])
def test_same_seed_gives_the_research_model_exactly(style, shape):
    torch.manual_seed(31)
    old = CliprBoard(*shape, style)
    torch.manual_seed(31)
    new = RelationalBoard(BoardConfig.legacy(*shape, style))
    a, b = old.state_dict(), new.state_dict()
    assert list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a)
    x = torch.randn(9, *shape[:3])
    y0, aux0 = old(x, details=True)
    y1, aux1 = new(x, details=True)
    torch.testing.assert_close(y1, y0, rtol=0, atol=0)
    objective(y0, aux0, x).backward()
    objective(y1, aux1, x).backward()
    for (name, p), q in zip(old.named_parameters(), new.parameters(), strict=True):
        assert (p.grad is None) == (q.grad is None), name
        if p.grad is not None:
            torch.testing.assert_close(q.grad, p.grad, rtol=0, atol=0)


def test_selecting_every_row_equals_the_dense_pass():
    torch.manual_seed(4)
    net = RelationalBoard(BoardConfig(2, 3, 3, 5))
    x = torch.randn(11, 2, 3, 3)
    dense, aux = net(x, details=True)
    objective(dense, aux, x).backward()
    want = [p.grad.clone() for p in net.parameters()]
    net.zero_grad(set_to_none=True)
    # every row in order: the same arithmetic, so outputs and gradients are identical
    for select in (torch.arange(11), torch.ones(11, dtype=torch.bool)):
        out, aux = net(x, select, details=True)
        torch.testing.assert_close(out, dense, rtol=0, atol=0)
        objective(out, aux, x).backward()
        for p, g in zip(net.parameters(), want, strict=True):
            torch.testing.assert_close(p.grad, g, rtol=0, atol=0)
        net.zero_grad(set_to_none=True)
    # every row through the gather path: equal up to the order of floating-point sums
    out, aux = net(x, torch.arange(10, -1, -1), details=True)
    torch.testing.assert_close(out, dense, rtol=1e-5, atol=1e-6)
    order = aux["rows"]
    loss = out.square().mean() + aux["base"].mean()
    loss = loss + F.mse_loss(aux["prediction"], x.flatten(2).transpose(1, 2)[order])
    loss.backward()
    for p, g in zip(net.parameters(), want, strict=True):
        torch.testing.assert_close(p.grad, g, rtol=1e-4, atol=1e-7)


def watch(net):
    events = []
    hooks = [m.register_forward_pre_hook(lambda mod, a, k=k: events.append((k, tuple(a[0].shape))))
             for k, m in net.paid().items() if k != "wire"]
    hooks.append(net.wire[0].register_forward_pre_hook(
        lambda mod, a: events.append(("wire", tuple(a[0].shape)))))
    return events, hooks


def test_an_empty_selection_runs_no_relational_kernel():
    torch.manual_seed(5)
    net = RelationalBoard(BoardConfig(1, 2, 3, 4))
    x = torch.randn(64, 1, 2, 3)
    events, _ = watch(net)
    for select in ([], torch.zeros(64, dtype=torch.bool)):
        out, aux = net(x, select, details=True)
        assert events == [] and torch.equal(out, aux["base"]) and aux["rows"].numel() == 0
    out.square().mean().backward()
    paid = {id(p) for m in net.paid().values() for p in m.parameters()} | {id(net.edge_logits)}
    for name, p in net.named_parameters():
        assert (p.grad is None) == (id(p) in paid), name


def test_a_partial_selection_pays_only_for_its_rows():
    torch.manual_seed(6)
    net = RelationalBoard(BoardConfig(1, 2, 3, 4))
    x = torch.randn(64, 1, 2, 3)
    dense = net(x)
    rows = torch.tensor([3, 60, 17, 5, 41])
    events, _ = watch(net)
    out, aux = net(x, rows, details=True)
    sizes = dict(events)
    assert set(sizes) == set(net.paid())
    assert all(shape[0] == 5 for shape in sizes.values())
    assert sizes["msg"] == (5, 4, 2, 24) and sizes["cap"] == (5, 6, 12)
    assert sizes["correction"] == (5, 72) and sizes["hr"] == (5, 6, 1)
    rest = torch.ones(64, dtype=torch.bool)
    rest[rows] = False
    assert torch.equal(out[rest], aux["base"][rest])
    torch.testing.assert_close(out[rows], dense[rows], rtol=1e-5, atol=1e-6)
    assert aux["prediction"].shape[0] == 5 and torch.equal(aux["rows"], rows)
    for bad in ([64], [-1], [1, 1], torch.ones(63, dtype=torch.bool), "margin"):
        with pytest.raises(ContractError):
            net(x, bad)


def test_every_combination_of_switches_builds_and_trains():
    x = torch.randn(4, 2, 2, 3)
    full = BoardConfig(2, 2, 3, 3)
    count = 0
    for values in product(*[(None, v) for v in SWITCHES.values()]):
        change = {k: v for k, v in zip(SWITCHES, values) if v is not None}
        net = RelationalBoard(full.with_(**change))
        out, aux = net(x, details=True)
        assert out.shape == (4, 3) and torch.isfinite(out).all()
        sfl_loss(out, aux, torch.zeros(3, 2, dtype=torch.long), torch.ones(3, 2), x).backward()
        assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
        names = set(net.paid())
        assert ("vote" in names) == ("votes" not in change)
        assert ("att" in names) == ("msg" in names) == ("alin" not in change)
        assert ("hr" in names) == ("prediction" in aux) == ("hr" not in change)
        assert ("direction" in names) == ("crs" in aux) == ("crs" not in change)
        assert ("lc" in names) == ("gate" in aux) == ("crs" not in change and "lc" not in change)
        if "alin" not in change and "neighbors" in change:
            assert (aux["weight"] == 0.25).all() and aux["weight"].shape == (4, 4, 4)
        if "binding" in change:
            assert (aux["field"] == aux["field"][:, :1]).all()
        if "wiring" in change:
            assert net.edge_logits.grad is None
        count += 1
    assert count == 512


def test_one_switch_changes_the_function_and_nothing_else_is_required():
    x = torch.randn(6, 1, 2, 3)
    torch.manual_seed(9)
    full = RelationalBoard(BoardConfig(1, 2, 3, 4))
    reference = full(x)
    for key, value in SWITCHES.items():
        net = RelationalBoard(BoardConfig(1, 2, 3, 4, **{key: value}))
        shared = {k: v for k, v in full.state_dict().items() if k in net.state_dict()}
        net.load_state_dict(shared, strict=False)
        assert not torch.allclose(net(x), reference), key


def test_bad_inputs_are_refused_and_numerical_faults_fall_back():
    net = RelationalBoard(BoardConfig(1, 2, 3, 4))
    good = torch.zeros(2, 1, 2, 3)
    for x in (torch.zeros(2, 1, 3, 2), torch.zeros(1, 2, 3), torch.zeros(2, 1, 2, 3, dtype=torch.long),
              good + float("nan"), good + float("inf"), [[0.0]]):
        with pytest.raises(ContractError):
            net(x)
    for bad in (dict(outputs=0), dict(hidden=1), dict(trunk="mlp"), dict(bound=0.0),
                dict(bound=float("inf")), dict(wiring="ring"), dict(neighbors="top3")):
        with pytest.raises(ContractError):
            BoardConfig(**{**dict(in_channels=1, height=2, width=3, outputs=4), **bad})
    with torch.no_grad():
        net.correction.bias[1] = float("nan")
    out, aux = net(good, details=True)
    assert torch.equal(out, aux["base"]) and net.fallbacks == 2
    with torch.no_grad():
        net.base[-1].bias[0] = float("inf")
    with pytest.raises(NumericalError):
        net(good)


@pytest.mark.parametrize("eps", [0.05, 0.3, 1.0])
def test_certified_selection_keeps_every_decision(eps):
    skipped = total = 0
    for seed in range(8):
        torch.manual_seed(100 + seed)
        net = RelationalBoard(BoardConfig(2, 3, 3, 9, bound=eps))
        with torch.no_grad():
            net.correction.weight.mul_(40)  # drive the update to both ends of its range
            net.base[-1].weight.mul_(60 * eps)  # direct margins on the scale of the bound
            net.base[-1].bias.mul_(60 * eps)
        x = torch.randn(200, 2, 3, 3)
        legal = torch.rand(200, 9) < 0.7
        legal[torch.arange(200), torch.randint(9, (200,))] = True
        for mask, default in ((None, None), (legal, None), (legal, 0.1), (None, -0.2)):
            dense = net(x)
            lazy, aux = net(x, "certified", legal=mask, default_logit=default, details=True)
            assert torch.equal(decide(dense, mask, default), decide(lazy, mask, default))
            slack = eps + 1e-5 * (1 + float(dense.detach().abs().max()))  # (base + update) - base is rounded once more
            assert (dense - lazy).abs().max() <= slack
            assert (dense - aux["base"]).abs().max() <= slack
            rows = aux["rows"]
            # on skipped rows the guarantee is exact in floating point
            keep = torch.ones(200, dtype=torch.bool)
            keep[rows] = False
            assert torch.equal(lazy[keep], aux["base"][keep])
            torch.testing.assert_close(lazy[rows], dense[rows], rtol=1e-5, atol=1e-6)
            skipped += 200 - rows.numel()
            total += 200
            if mask is not None:
                assert mask[torch.arange(200), decide(lazy, mask)].all()
    assert 0 < skipped < total
    with pytest.raises(ContractError):
        RelationalBoard(BoardConfig(2, 3, 3, 9))(x, "certified")
    with pytest.raises(ContractError):
        net(x, "certified", legal=torch.zeros(200, 9, dtype=torch.bool))


@pytest.mark.parametrize("style", ["full", "cnn", "mlp"])
def test_training_through_the_general_board_reproduces_the_research_fit(style):
    import numpy as np

    from clipr_net import locked
    from clipr_net.world import X, block, world

    p, cuts = world(8301, "mixed")
    x, y, _ = block(8301, 0, np.zeros(64, dtype=int), p, cuts)
    grid = torch.from_numpy(X.reshape(64, 1, 2, 3))
    scores, _, steps = locked.fit(x, y, grid, style, 77, 6, 0)
    torch.manual_seed(77)
    net = RelationalBoard(BoardConfig.legacy(1, 2, 3, 4, style))
    opt = torch.optim.Adam(net.parameters(), lr=0.012, foreach=True)
    index, label = torch.from_numpy(x.copy()), torch.from_numpy(y.astype("float32"))
    for _ in range(steps):
        logits, d = net(grid, details=True)
        loss = sfl_loss(logits, d, index, label, grid)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        assert np.array_equal(net(grid).sigmoid().T.numpy(), scores)


def test_shared_fit_loss_is_the_research_objective():
    torch.manual_seed(12)
    net = RelationalBoard(BoardConfig(1, 2, 3, 4))
    grid = torch.randn(64, 1, 2, 3)
    index = torch.randint(64, (4, 128))
    label = torch.randint(2, (4, 128)).float()
    logits, d = net(grid, details=True)
    want = F.binary_cross_entropy_with_logits(logits.T.gather(1, index), label)
    want = want + 0.25 * F.binary_cross_entropy_with_logits(d["base"].T.gather(1, index), label)
    want = want + 0.10 * F.mse_loss(d["prediction"], grid.flatten(2).transpose(1, 2))
    torch.testing.assert_close(sfl_loss(logits, d, index, label, grid), want, rtol=0, atol=0)
    plain = RelationalBoard(BoardConfig.legacy(1, 2, 3, 4, "mlp"))
    out, d = plain(grid, details=True)
    torch.testing.assert_close(
        sfl_loss(out, d, index, label, grid),
        F.binary_cross_entropy_with_logits(out.T.gather(1, index), label),
    )
