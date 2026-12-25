"""Regression witnesses for row alignment and finite-precision selection."""

import pytest
import torch

from clipr_net.board import BoardConfig, NumericalError, RelationalBoard, decide, sfl_loss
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


def _hot_board(bound=None, hr=True):
    """Board whose direct logits stay finite while row scale can overflow relate."""
    torch.manual_seed(7)
    m = RelationalBoard(BoardConfig(1, 2, 2, 2, bound=bound, hr=hr))
    with torch.no_grad():
        m.base[-1].weight.zero_()
        m.base[-1].bias.copy_(torch.tensor([0.2, -0.1]))
    return m


def _wrap_relate(model, log):
    orig = model.relate

    def wrapped(x, h):
        log.append(x.shape[0])
        return orig(x, h)

    return wrapped


def test_isolated_fallback_full_gathered_and_retry(monkeypatch):
    # Full pass with HR enabled: row 1 overflows relate while row 0 stays finite.
    m = _hot_board(bound=None, hr=True)
    m_clean = _hot_board(bound=None, hr=True)
    x = torch.randn(2, 1, 2, 2)
    x[1].fill_(1e20)
    idx = torch.tensor([[0, 1], [1, 0]])
    label = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    idx_clean = torch.zeros_like(idx)
    label_clean = label[:1].expand_as(idx_clean)

    relate_log = []
    monkeypatch.setattr(m, "relate", _wrap_relate(m, relate_log))
    meter = Meter()
    out, aux = m(x, details=True, meter=meter)
    assert torch.equal(out[1], aux["base"][1])
    assert aux["executed_rows"].tolist() == [0]
    assert aux["hr_rows"].tolist() == [0]
    assert aux["prediction"].shape[0] == 1 and aux["role"].shape[0] == 1
    assert m.fallbacks == 1
    assert meter.calls["relate"] == len(relate_log) == 2
    assert meter.rows["relate"] == sum(relate_log) == 4
    loss = sfl_loss(out, aux, idx, label, x)
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is None or torch.isfinite(p.grad).all(), f"non-finite grad on {name}"

    # Verify gradients match clean batch [row 0] when loss reads only row 0.
    m.zero_grad(set_to_none=True)
    out2, aux2 = m(x, details=True)
    loss_hot = sfl_loss(out2, aux2, idx_clean, label_clean, x)
    loss_hot.backward()
    out_c, aux_c = m_clean(x[:1], details=True)
    loss_c = sfl_loss(out_c, aux_c, idx_clean, label_clean, x[:1])
    loss_c.backward()
    for (n1, p1), (_, p2) in zip(m.named_parameters(), m_clean.named_parameters()):
        if p2.grad is None:
            assert p1.grad is None
        else:
            torch.testing.assert_close(p1.grad, p2.grad, rtol=1e-5, atol=1e-6)

    # Eval mode matches train logits and meter charges.
    m.eval()
    relate_log.clear()
    meter.reset()
    with torch.no_grad():
        out_eval, aux_eval = m(x, details=True, meter=meter)
    torch.testing.assert_close(out_eval, out.detach(), rtol=0, atol=0)
    assert aux_eval["executed_rows"].tolist() == [0]
    assert meter.calls["relate"] == len(relate_log) == 2
    assert meter.rows["relate"] == sum(relate_log) == 4

    # Gathered pass with hot selected row, clean selected row, and unselected row.
    m_g = _hot_board(bound=None, hr=True)
    xg = torch.randn(3, 1, 2, 2)
    xg[1].fill_(1e20)
    g_log = []
    monkeypatch.setattr(m_g, "relate", _wrap_relate(m_g, g_log))
    meter.reset()
    out_g, aux_g = m_g(xg, [2, 1], details=True, meter=meter)
    assert torch.equal(out_g[1], aux_g["base"][1])
    assert torch.equal(out_g[0], aux_g["base"][0])
    assert aux_g["executed_rows"].tolist() == [2]
    assert aux_g["hr_rows"].tolist() == [2]
    assert m_g.fallbacks == 1
    assert meter.calls["relate"] == len(g_log) == 2
    assert meter.rows["relate"] == sum(g_log) == 4
    sfl_loss(out_g, aux_g, torch.zeros(2, 1, dtype=torch.long), torch.zeros(2, 1), xg).backward()
    for name, p in m_g.named_parameters():
        assert p.grad is None or torch.isfinite(p.grad).all(), f"non-finite grad on {name}"

    # Dense retry with an unselected hot row: counter ignores unselected row, grads finite.
    torch.manual_seed(2)
    m_r = RelationalBoard(BoardConfig(1, 2, 3, 2, bound=1.0))
    xr = torch.randn(4, 1, 2, 3)
    legal = torch.tensor([[True, True], [True, False], [True, False], [True, False]])
    with torch.no_grad():
        m_r.base[-1].weight.zero_()
        m_r.base[-1].bias.zero_()
        m_r.correction.weight[1].zero_()
        m_r.correction.bias[1] = m_r.relate(xr, m_r.trunk(xr)[0])[0][0, 0].atanh()
    orig_relate = m_r.relate
    r_log = []
    dense_calls = [0]

    def relate_unselected_nan(xi, hi):
        u, more = orig_relate(xi, hi)
        r_log.append(xi.shape[0])
        if xi.shape[0] == 4:
            dense_calls[0] += 1
            if dense_calls[0] == 1:
                u = u.clone()
                u[1] = float("nan")
        return u, more

    monkeypatch.setattr(m_r, "relate", relate_unselected_nan)
    meter.reset()
    out_r, aux_r = m_r(xr, "certified", legal=legal, details=True, meter=meter)
    assert aux_r["dense_retry"] is True
    assert m_r.fallbacks == 0
    assert aux_r["executed_rows"].tolist() == [0, 2, 3]
    assert meter.calls["relate"] == len(r_log) == 3
    assert meter.rows["relate"] == sum(r_log) == 9
    sfl_loss(out_r, aux_r, torch.zeros(2, 1, dtype=torch.long), torch.zeros(2, 1), xr).backward()
    for name, p in m_r.named_parameters():
        assert p.grad is None or torch.isfinite(p.grad).all(), f"non-finite grad on {name}"


def test_isolated_fallback_second_pass_numerical_error_and_zeroed_overflow(monkeypatch):
    # (a) Non-finite u2 on zeroed row raises NumericalError.
    m = _hot_board(bound=None, hr=False)
    x = torch.randn(2, 1, 2, 2)
    orig = m.relate
    calls = [0]

    def bad_u2_zeroed(xi, hi):
        calls[0] += 1
        u, more = orig(xi, hi)
        u = u.clone()
        u[1] = float("nan")
        return u, more

    monkeypatch.setattr(m, "relate", bad_u2_zeroed)
    with pytest.raises(NumericalError, match="zeroed"):
        m(x)

    # (b) Non-finite c2 on kept row raises NumericalError.
    calls[0] = 0

    def bad_c2_kept(xi, hi):
        calls[0] += 1
        u, more = orig(xi, hi)
        u = u.clone()
        if calls[0] == 1:
            u[1] = float("nan")
        else:
            u[0] = float("inf")
        return u, more

    monkeypatch.setattr(m, "relate", bad_c2_kept)
    with pytest.raises(NumericalError, match="zeroed"):
        m(x)

    # (c) base + u2 overflowing on a zeroed row (while u2 is finite) is discarded, not an error.
    m_ov = _zero_board(bound=None)
    huge = torch.finfo(x.dtype).max
    with torch.no_grad():
        m_ov.base[-1].bias[0] = 0.0
    orig_ov = m_ov.relate
    ov_calls = [0]

    def overflow_zeroed_only(xi, hi):
        ov_calls[0] += 1
        u, more = orig_ov(xi, hi)
        u = u.clone()
        if ov_calls[0] == 1:
            u[1] = float("nan")
        else:
            u[1] = huge  # base[1] + u2[1] overflows if base[1] > 0
            u[0, 0] = 0.25
            u[0, 1] = 0.0
        return u, more

    with torch.no_grad():
        m_ov.base[-1].bias.zero_()
    xo = torch.zeros(2, 1, 1, 2)
    monkeypatch.setattr(m_ov, "relate", overflow_zeroed_only)
    # Inject large positive base only on row 1 via trunk monkeypatch.
    orig_trunk = m_ov.trunk

    def trunk_big_row1(xi):
        h, b = orig_trunk(xi)
        b = b.clone()
        b[1, 0] = huge
        return h, b

    monkeypatch.setattr(m_ov, "trunk", trunk_big_row1)
    out_ov, aux_ov = m_ov(xo, details=True)
    assert torch.equal(out_ov[1], aux_ov["base"][1])
    assert torch.equal(out_ov[0], torch.tensor([0.25, 0.0]))
    assert aux_ov["executed_rows"].tolist() == [0]
    assert m_ov.fallbacks == 1


def test_details_logits_never_alias_base():
    x = torch.zeros(2, 1, 1, 2)
    cases = []
    # Empty explicit selection.
    cases.append((_zero_board(), x, dict(select=[], details=True)))
    # Certified mode with no uncertain row.
    legal = torch.tensor([[True, False], [True, False]])
    cases.append((_zero_board(), x, dict(select="certified", legal=legal, details=True)))
    # Full pass where every row falls back.
    m_fb = _zero_board(bound=None)
    with torch.no_grad():
        m_fb.correction.bias.fill_(float("nan"))
    cases.append((m_fb, x, dict(details=True)))
    # Non-relational model.
    m_nr = RelationalBoard(BoardConfig(1, 1, 2, 2, relational=False))
    cases.append((m_nr, x, dict(details=True)))

    for model, inp, kw in cases:
        out, aux = model(inp, **kw)
        assert out is not aux["base"]
        assert out.untyped_storage().data_ptr() != aux["base"].untyped_storage().data_ptr()
        before = aux["base"].clone()
        with torch.no_grad():
            out.add_(1.0)
        assert torch.equal(aux["base"], before)


def test_non_relational_validation_and_2d_indices():
    x = torch.zeros(3, 1, 1, 2)
    m_rel = _zero_board()
    m_nr = RelationalBoard(BoardConfig(1, 1, 2, 2, relational=False))
    for model in (m_rel, m_nr):
        for bad_idx in ([[0, 1]], torch.empty(0, 2, dtype=torch.long)):
            with pytest.raises(ContractError):
                model(x, bad_idx)
        out_0d, aux_0d = model(x, torch.tensor(1), details=True)
        assert aux_0d["rows"].tolist() == [1]
        assert out_0d.shape == (3, 2)

    for bad_kw in (
        dict(select="bogus"),
        dict(select="certified", dense_above=1.5),
        dict(select="certified", legal=torch.ones(3, 3, dtype=torch.bool)),
        dict(select="certified", default_logit=float("inf")),
        dict(select=[0, 0]),
        dict(select=[5]),
        dict(select=[0.5]),
    ):
        with pytest.raises(ContractError):
            m_nr(x, **bad_kw)

    meter = Meter()
    out, aux = m_nr(x, "certified", details=True, meter=meter)
    assert aux["rows"].numel() == 0
    assert aux["executed_rows"].numel() == 0
    assert aux["dense_retry"] is False
    assert "select" not in meter.rows and "relate" not in meter.rows
    assert torch.equal(out, aux["base"])


def test_check_rejects_device_and_dtype_mismatch_and_doc_qualifies_cuda():
    import clipr_net.board as board_mod

    assert "use_deterministic_algorithms" in board_mod.__doc__
    assert "cudnn.deterministic" in board_mod.__doc__

    m = _zero_board()
    for bad in (
        torch.full((2, 1, 1, 2), float("nan"), dtype=torch.float64),
        torch.zeros((2, 1, 1, 2), dtype=torch.bfloat16),
        torch.zeros((2, 1, 1, 2), device="meta"),
    ):
        with pytest.raises(ContractError):
            m(bad)

    m_bf16 = _zero_board().to(torch.bfloat16)
    out = m_bf16(torch.zeros((2, 1, 1, 2), dtype=torch.bfloat16))
    assert out.dtype == torch.bfloat16


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_check_rejects_cuda_cpu_device_mismatch():
    m_cpu = _zero_board()
    m_cuda = _zero_board().cuda()
    with pytest.raises(ContractError, match="device"):
        m_cpu(torch.zeros((2, 1, 1, 2), device="cuda"))
    with pytest.raises(ContractError, match="device"):
        m_cuda(torch.zeros((2, 1, 1, 2), device="cpu"))


def test_squash_backward_finite_at_large_finite_norm_and_exact():
    from clipr_net.model import squash

    # Minimal float32 repro: n2 = 2e38 < float32 max, upstream grad * x overflows rsqrt backward.
    x = torch.tensor([1e19, 1e19], dtype=torch.float32, requires_grad=True)
    y = squash(x)
    assert torch.isfinite(y).all()
    (y * 3.7e19).sum().backward()
    assert torch.isfinite(x.grad).all(), x.grad

    # Compare against float64 reference for parallel, orthogonal, mixed, and zero inputs.
    for x0, g0 in (
        (torch.zeros(2, 4, dtype=torch.float32), torch.ones(2, 4, dtype=torch.float32)),
        (torch.tensor([[1e19, 1e19]], dtype=torch.float32), torch.tensor([[3.7e19, 3.7e19]], dtype=torch.float32)),
        (torch.tensor([[1e19, 1e19]], dtype=torch.float32), torch.tensor([[3.7e19, -3.7e19]], dtype=torch.float32)),
        (torch.tensor([[1e19, -5e18, 2e18]], dtype=torch.float32), torch.tensor([[3e19, 4e19, -1e19]], dtype=torch.float32)),
        (torch.tensor([[1.3e19, -1.3e19]], dtype=torch.float32), torch.tensor([[3e38, -2e38]], dtype=torch.float32)),
        (torch.tensor([[0.6, -0.8, 0.2]], dtype=torch.float32), torch.tensor([[1.0, 2.0, -3.0]], dtype=torch.float32)),
    ):
        xn = x0.clone().requires_grad_(True)
        yn = squash(xn)
        n2 = x0.square().sum(-1, keepdim=True)
        y_ref = x0 * (n2 / (1 + n2)) * torch.rsqrt(n2 + 1e-8)
        assert torch.equal(yn.detach(), y_ref)
        yn.backward(g0)
        assert torch.isfinite(xn.grad).all(), xn.grad
        xf = x0.double().requires_grad_(True)
        n2f = xf.square().sum(-1, keepdim=True)
        yf = xf * (n2f / (1 + n2f)) * torch.rsqrt(n2f + 1e-8)
        yf.backward(g0.double())
        torch.testing.assert_close(xn.grad.double(), xf.grad, rtol=1e-5, atol=1e-6)

    # Double backward stays exact (recomputes from x inside backward).
    xd = torch.tensor([0.5, -0.3, 0.2], dtype=torch.float64, requires_grad=True)
    n2d = xd.square().sum(-1, keepdim=True)
    g1 = torch.autograd.grad(squash(xd).sum(), xd, create_graph=True)[0]
    g1_ref = torch.autograd.grad((xd * (n2d / (1 + n2d)) * torch.rsqrt(n2d + 1e-8)).sum(), xd, create_graph=True)[0]
    torch.testing.assert_close(
        torch.autograd.grad(g1.square().sum(), xd)[0],
        torch.autograd.grad(g1_ref.square().sum(), xd)[0],
    )

    # RelationalBoard case matching T-B12 family (H=1e20, finite forward, out.sum().backward()).
    kw = dict(hr=True, crs=True, lc=False, alin=True, votes=False, binding=False, neighbors="top2", bound=None)
    torch.manual_seed(16)
    net = RelationalBoard(BoardConfig(1, 2, 2, 2, hidden=8, **kw))
    xh = torch.randn(3, 1, 2, 2)
    xh[1] = xh[1] * 1e20
    out, aux = net(xh, details=True)
    assert net.fallbacks == 0 and torch.isfinite(out).all()
    assert all(torch.isfinite(v).all() for v in aux.values() if isinstance(v, torch.Tensor))
    out.sum().backward()
    for name, p in net.named_parameters():
        assert p.grad is None or torch.isfinite(p.grad).all(), f"non-finite grad on {name}"

    # Overflowing n2 still produces non-finite forward so board fallback triggers.
    x_ovf = torch.tensor([1e20, 1e20], dtype=torch.float32)
    assert not torch.isfinite(squash(x_ovf)).any()
