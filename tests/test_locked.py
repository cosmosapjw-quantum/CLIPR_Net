"""Architectural invariants, crossed fits, and the delayed decision boundary."""

from itertools import product
from math import log

import numpy as np
import pytest
import torch

from clipr_net import locked
from clipr_net.model import CliprBoard, squash

torch.set_num_threads(1)


def test_role_binding_and_selected_messages():
    torch.manual_seed(508)
    net = CliprBoard(1, 2, 3, 4, "full")
    x = torch.from_numpy(locked.X.reshape(64, 1, 2, 3))
    calls = []
    # Inspect actual work at the nonlinear pair transform, not a masked output.
    net.msg.register_forward_pre_hook(lambda _, args: calls.append(args[0].shape))
    captures = []
    net.cap.register_forward_hook(lambda _, args, out: captures.append(out))
    out, aux = net(x, details=True)
    assert calls == [(64, 4, 2, 2 * net.dim)]
    assert all(parent < j + 1 for j, parent in enumerate(net.parents))
    assert not (aux["index"][..., 0] == aux["index"][..., 1]).any()
    for name in ("role", "weight"):
        mass = aux[name].sum(-1)
        torch.testing.assert_close(mass, torch.ones_like(mass))
    q, role, amp = captures[0].split((net.dim, net.dim, 1), -1)
    q = torch.nn.functional.silu(q)
    votes = net.vote(q)
    initial = net.role(role)
    v = squash(torch.einsum("bnr,bnd->brd", amp.sigmoid() * initial.softmax(-1), votes))
    w = (initial + torch.einsum("bnd,brd->bnr", votes, v)).softmax(-1)
    expected = torch.einsum("bnr,bnd->brd", amp.sigmoid() * w, q)
    torch.testing.assert_close(w, aux["role"])
    torch.testing.assert_close(expected, aux["field"])
    query, key, _ = net.att(squash(expected)).chunk(3, -1)
    scores = query @ key.transpose(1, 2) / net.dim**0.5
    # The support may collapse even with non-constant weights. Verify exact
    # recomputation and that retained edges receive their own score.
    selected = scores.gather(-1, aux["index"])
    torch.testing.assert_close(selected, scores.topk(2).values)
    torch.testing.assert_close(selected.softmax(-1), aux["weight"])
    out.square().mean().backward()
    for name, param in net.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name
        assert param.grad.abs().max() > 0, name


def test_hr_excludes_target_but_residual_includes_it():
    net = CliprBoard(2, 2, 3, 4, "full")
    with torch.no_grad():
        net.hr.weight.copy_(torch.eye(2))
        net.hr.bias.zero_()
        net.direction.weight.fill_(1)
    x = torch.arange(12.0).reshape(1, 2, 2, 3).requires_grad_()
    _, aux = net(x, details=True)
    # The held-out predictor, unlike the score head, may not see the target halo.
    grad = torch.autograd.grad(aux["prediction"][0, 2].sum(), x)[0].flatten(2)
    expected = torch.full_like(grad, 0.2)
    expected[:, :, 2] = 0
    torch.testing.assert_close(grad, expected)
    changed = x.detach().clone()
    changed[:, :, 0, 2] += 1
    _, altered = net(changed, details=True)
    for key, delta in (("prediction", 0), ("crs", 2)):
        torch.testing.assert_close(altered[key][:, 2], aux[key][:, 2] + delta)


def test_controls_and_zero_vote():
    x = torch.zeros(2, 1, 1, 7)
    for style in ("mlp", "plain", "cnn", "chain", "flat", "unbound", "nohr"):
        net = CliprBoard(1, 1, 7, 3, style)
        logits, aux = net(x, details=True)
        assert logits.shape == (2, 3)
        assert torch.isfinite(logits).all()
        if style in ("mlp", "plain", "cnn"):
            assert set(aux) == {"base"}
        if style == "flat":
            assert aux["weight"].shape == (2, 4, 4)
            assert (aux["weight"] == 0.25).all()
        if style == "unbound":
            assert (aux["field"] == aux["field"][:, :1]).all()
        if style == "nohr":
            assert "prediction" not in aux
    z = torch.zeros(2, 4, requires_grad=True)
    assert (squash(z) == 0).all()
    assert torch.isfinite(torch.autograd.grad(squash(z).sum(), z)[0]).all()


def test_cross_fits_refit_all_and_selected_optimism(monkeypatch):
    # Four equiprobable outcomes of two independent fair probes, replicated
    # inside each half. The fitted policy picks arm 1 only on success.
    monkeypatch.setattr(locked, "B", 2)
    zero = np.zeros(64, dtype=int)
    x = np.tile(np.arange(64).repeat(2), (4, 1))
    calls = []

    def fitted(x_fit, y_fit, *args):
        calls.append((x_fit.copy(), y_fit.copy()))
        return zero, zero + int(y_fit[0, 0]), zero, 1

    monkeypatch.setattr(locked, "pair", fitted)
    observed, truth = [], []
    for left, right in product((0, 1), repeat=2):
        calls.clear()
        y = np.tile([left, right], (4, 64))
        monkeypatch.setattr(locked, "block", lambda *args, y=y: (x, y, 0))
        rows = locked.run_trial(51, "mixed", "mlp", "cv", steps=1)["rows"]
        assert len(calls) == 3
        for call, sl in zip(calls, (slice(0, None, 2), slice(1, None, 2), slice(None))):
            np.testing.assert_array_equal(call[0], x[:, sl])
            np.testing.assert_array_equal(call[1], y[:, sl])
        observed.append(rows[1]["raw"])
        truth.append(-0.05 * (left + right))
        assert rows[1]["take"] == bool(left and right)
    assert observed == pytest.approx([0, -0.3, -0.3, 0.4])
    assert np.mean(observed) == pytest.approx(np.mean(truth))
    assert observed[-1] - truth[-1] == pytest.approx(0.5)


def test_locked_forecasts_precede_feedback_and_ignore_deployment_hits(monkeypatch):
    monkeypatch.setattr(locked, "B", 5)
    original = locked.block
    rows = locked.run_trial(39, "mux", "full", "adjust", steps=2)["rows"]
    selections = []

    def changed(seed, b, table, p, cuts):
        selections.append(table.copy())
        x, y, hits = original(seed, b, table, p, cuts)
        return x, (1 - y if b == 2 else y), hits + 1

    monkeypatch.setattr(locked, "block", changed)
    alt = locked.run_trial(39, "mux", "full", "adjust", steps=2)["rows"]
    corr = 0.0
    for i, row in enumerate(alt):
        if i <= 2:
            for key in ("f", "raw", "take", "tables"):
                assert row[key] == rows[i][key]
        tables = np.frombuffer(bytes.fromhex(row["tables"]), dtype=np.uint8).reshape(
            3, 64
        )
        np.testing.assert_array_equal(selections[i], tables[int(row["take"])])
        assert row["f"] == pytest.approx(row["raw"] + corr)
        if row["take"]:
            corr += locked.ETA * (row["g"] - row["f"])
    assert alt[3]["tables"] != rows[3]["tables"]


def test_direct_skips_cross_fits_and_recovery(monkeypatch):
    def forbidden(*args):
        pytest.fail("direct estimator ran extra fit or projection")

    monkeypatch.setattr(locked, "pair", forbidden)
    monkeypatch.setattr(locked, "recover", forbidden)
    rows = locked.run_trial(7, "mixed", "cnn", "direct", steps=2)["rows"]
    assert all(not row["take"] and row["m"] == row["g"] == 0 for row in rows)
    assert [r["updates"] for r in rows] == [[2]] * (locked.B - 1) + [[]]


def test_two_sided_predictable_variance_radius():
    assert locked.boundary(0) == 0
    variance = 15 * 2 / (4 * 128)
    assert locked.boundary(30) == pytest.approx(
        log(40) / 16 + 16 * variance / (2 * (1 - 16 / (3 * 128)))
    )
    for bad in ({"m": 0}, {"lam": 384}, {"alpha": 1}):
        with pytest.raises(ValueError):
            locked.boundary(2, **bad)
