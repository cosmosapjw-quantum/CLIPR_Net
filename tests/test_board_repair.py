"""Regression witnesses for row alignment and finite-precision selection."""

import pytest
import torch

from clipr_net.board import BoardConfig, RelationalBoard, decide, sfl_loss
from clipr_net.contract import ContractError
from clipr_net.cost import Meter


def _zero_board(bound=0.1):
    model = RelationalBoard(BoardConfig(1, 1, 2, 2, bound=bound))
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    return model


@pytest.mark.parametrize("k", [1, 2, 3])
def test_dense_above_uses_all_executed_hr_rows_in_loss_and_backward(k):
    m = _zero_board()
    x = torch.arange(6, dtype=torch.float32).reshape(3, 1, 1, 2)
    legal = torch.tensor([[1, 1]] * k + [[1, 0]] * (3 - k), dtype=torch.bool)
    idx = torch.tensor([[0, 1], [2, 0]])
    label = torch.zeros_like(idx, dtype=torch.float32)
    dense, d = m(x, details=True)
    expected = sfl_loss(dense, d, idx, label, x)
    expected.backward()
    want = {key: p.grad.clone() for key, p in m.named_parameters() if p.grad is not None}
    m.zero_grad(set_to_none=True)
    out, aux = m(x, "certified", legal=legal, dense_above=0.2, details=True)
    assert aux["rows"].tolist() == list(range(k))
    assert aux["executed_rows"] is aux["hr_rows"] is None and aux["prediction"].shape[0] == len(x)
    loss = sfl_loss(out, aux, idx, label, x)
    torch.testing.assert_close(loss, expected, rtol=0, atol=0)
    loss.backward()
    for key, p in m.named_parameters():
        if key in want:
            torch.testing.assert_close(p.grad, want[key], rtol=0, atol=0)
    with pytest.raises(ContractError, match="align"):
        sfl_loss(out, dict(aux, hr_rows=aux["rows"][:1]), idx, label, x)


def test_no_uncertain_rows_use_only_the_direct_loss_and_gradient():
    m = _zero_board()
    x = torch.arange(6, dtype=torch.float32).reshape(3, 1, 1, 2)
    legal = torch.tensor([[True, False]] * len(x))
    idx = torch.zeros(2, 1, dtype=torch.long)
    label = torch.zeros(2, 1)
    out, aux = m(x, "certified", legal=legal, dense_above=0.0, details=True)
    assert aux["rows"].numel() == aux["executed_rows"].numel() == 0
    assert "prediction" not in aux and "hr_rows" not in aux
    loss = sfl_loss(out, aux, idx, label, x)
    torch.testing.assert_close(loss, torch.tensor(2.0).log())
    loss.backward()
    torch.testing.assert_close(m.base[-1].bias.grad, torch.full((2,), 0.25))
    assert m.hr.bias.grad is None and m.correction.bias.grad is None


def test_partial_hr_keeps_selection_order_and_does_not_broadcast():
    m = _zero_board()
    x = torch.arange(6, dtype=torch.float32).reshape(3, 1, 1, 2)
    out, aux = m(x, [2, 0], details=True)
    assert aux["executed_rows"].tolist() == [2, 0]
    assert torch.equal(aux["hr_rows"], aux["executed_rows"])
    idx = torch.zeros(2, 1, dtype=torch.long)
    label = torch.zeros(2, 1)
    delta = sfl_loss(out, aux, idx, label, x) - sfl_loss(out, aux, idx, label)
    torch.testing.assert_close(delta, 0.10 * x[[2, 0]].square().mean())


@torch.no_grad()
def test_audit_tie_retries_and_strict_uses_dense_arithmetic():
    # On the audit CPU, seed 2 gave equal dense logits but distinct gathered
    # logits. Force the dense tie using its own first raw correction.
    torch.manual_seed(2)
    m = RelationalBoard(BoardConfig(1, 2, 3, 2, bound=1.0))
    x = torch.randn(64, 1, 2, 3)
    legal = torch.zeros(64, 2, dtype=torch.bool)
    legal[:, 0] = True
    legal[0, 1] = True
    m.base[-1].weight.zero_()
    m.base[-1].bias.zero_()
    m.correction.weight[1].zero_()
    m.correction.bias[1] = m.relate(x, m.trunk(x)[0])[0][0, 0].atanh()
    dense = m(x)
    meter = Meter()
    fast, aux = m(x, "certified", legal=legal, details=True, meter=meter)
    assert aux["rows"].tolist() == [0] and aux["dense_retry"]
    assert aux["executed_rows"] is None and aux["prediction"].shape[0] == len(x)
    assert meter.calls["relate"] == 2 and meter.rows["relate"] == 65
    assert torch.equal(fast[0], dense[0]) and torch.equal(fast[1:], aux["base"][1:])
    assert torch.equal(decide(fast, legal), decide(dense, legal))
    meter.reset()
    strict, aux = m(x, "strict", legal=legal, details=True, meter=meter)
    assert torch.equal(strict, dense) and aux["executed_rows"] is None
    assert "gather" not in meter.rows and meter.rows["relate"] == len(x)
    legal[0, 1] = False
    meter.reset()
    skip, aux = m(x, "strict", legal=legal, details=True, meter=meter)
    assert aux["executed_rows"].numel() == 0 and "relate" not in meter.rows
    assert torch.equal(skip, aux["base"])
    assert torch.equal(decide(skip, legal), decide(dense, legal))


@torch.no_grad()
def test_rounded_logit_interval_and_overflow_fallback():
    m = _zero_board(0.75)
    x = torch.zeros(2, 1, 1, 2)
    m.base[-1].bias.fill_(2 ** 23)
    m.correction.bias[1] = 100
    h, base = m.trunk(x)
    assert m.relate(x, h)[0].abs().max() == 0.75
    dense = m(x)
    assert (dense - base).abs().max() == 1.0  # rounded addition at this exponent
    assert (dense <= base + 0.75).all() and (dense >= base - 0.75).all()
    assert torch.equal(m(x, "strict"), dense)
    huge = torch.finfo(x.dtype).max
    m = _zero_board(huge)
    m.base[-1].bias[0] = huge
    m.correction.bias.fill_(100)
    out, aux = m(x, details=True)
    assert torch.equal(out, aux["base"]) and m.fallbacks == len(x)


def test_selection_contract_rejects_unrepresentable_inputs():
    x = torch.zeros(3, 1, 1, 2)
    for bound in (1e-80, 1e80):
        m = _zero_board(bound)
        with pytest.raises(ContractError, match="bound"):
            m(x, "strict")
    m = _zero_board()
    for bad in (float("nan"), float("inf"), 1e80):
        with pytest.raises(ContractError, match="default"):
            m(x, "certified", default_logit=bad)
    with pytest.raises(ContractError):
        m(x, [1.25])
    with pytest.raises(ContractError):
        m(x, "certified", dense_above=-0.1)
