"""Run from the study directory with the parent package installed."""

import torch
from torch.nn import functional as F

from clipr_net.world import X
from train import LIMIT, Routed


def test_dense_equivalence():
    torch.manual_seed(602)
    grid = torch.from_numpy(X.reshape(64, 1, 2, 3))
    m = Routed(1, 2, 3, 4, "full")
    z, aux = m(grid, details=True)
    loss = (
        z.square().mean()
        + aux["base"].mean()
        + F.mse_loss(aux["prediction"], grid.flatten(2).transpose(1, 2))
    )
    loss.backward()
    expected = [p.grad.clone() for p in m.parameters()]
    m.zero_grad(set_to_none=True)
    out, y, r, ix = m.run(grid, "full", None, None)
    torch.testing.assert_close(z, out, rtol=0, atol=0)
    torch.testing.assert_close(aux["base"], y, rtol=0, atol=0)
    assert ix.tolist() == list(range(64))
    (out.square().mean() + y.mean() + r).backward()
    for p, q in zip(m.parameters(), expected, strict=True):
        torch.testing.assert_close(p.grad, q, rtol=0, atol=0)


def test_physical_dispatch():
    torch.manual_seed(614)
    grid = torch.from_numpy(X.reshape(64, 1, 2, 3))
    m = Routed(1, 2, 3, 4, "full")
    sketch = torch.rand(64, 5)
    gen = torch.Generator().manual_seed(1)
    for mode in ("margin", "random", "proxy", "base"):
        m.zero_grad(set_to_none=True)
        events = []
        hooks = [
            module.register_forward_pre_hook(
                lambda mod, a: events.append((mod, a[0].shape))
            )
            for module in (m.wire[0], m.cap, m.msg, m.hr)
        ]
        for training in (True, False):
            with torch.set_grad_enabled(training):
                out, d, hr, sel = m.run(grid, mode, sketch, gen)
                if training:
                    (out.square().mean() + hr).backward()
            if mode == "base":
                assert not events and not len(sel) and m.msg.weight.grad is None
            else:
                assert len(sel.unique()) == LIMIT
                assert [e[1][0] for e in events] == [LIMIT] * 4
                assert events[2][1] == (LIMIT, 4, 2, 24)
                assert m.msg.weight.grad is not None
            events.clear()
            with torch.no_grad():
                mask = torch.ones(64, dtype=torch.bool)
                mask[sel] = False
                assert torch.equal(out[mask], d[mask])
        for h in hooks:
            h.remove()
        if mode != "base":
            with torch.no_grad():
                torch.testing.assert_close(out[sel], m(grid)[sel])
