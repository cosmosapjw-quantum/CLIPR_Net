"""The role pilot exposes only content/context and one delayed selected bit."""
import pytest
import torch

from studies.arch.autonomous_roles import Direct, Roles, _axes, evaluate, released, trial, update


def test_delayed_single_read_including_final_drain():
    a = list(released(7, .7, 5, 16, 3))
    b = list(released(7, .7, 5, 16, 1))
    assert [row[:2] for row in a] == [(i + 3, i) for i in range(5)]
    for (_, _, x, c, choice, bit), other in zip(a, b):
        assert x.shape == (16, 4, 2) and c.shape == choice.shape == bit.shape == (16,)
        assert all(torch.equal(u, v) for u, v in zip((x, c, choice, bit), other[2:]))
        assert ((bit == 0) | (bit == 1)).all()
    with pytest.raises(ValueError):
        list(released(7, .7, 1, 16, 0))


def test_channel_symmetry_and_response_form():
    _, _, x, c, _, _ = next(released(12, .5, 1, 32, 1))
    model = Roles()
    z = x - x.mean(1, keepdim=True)
    expected = ((z @ model.response_form()[c]) * z).sum((1, 2)) / 3
    logits = model(x, c)
    actual = logits[:, 1] - logits[:, 0] - (model.out.bias[1] - model.out.bias[0])
    torch.testing.assert_close(actual, expected)
    with torch.no_grad():
        # Reparameterization of latent channels, with a compensating readout.
        scale = torch.tensor([-1., .5, 2., -2.])
        model.axes.mul_(scale[None, :, None])
        model.out.weight.div_(scale[model.ij[0]] * scale[model.ij[1]])
    torch.testing.assert_close(model(x, c), logits)
    torch.testing.assert_close(model(x.flip(1), c), logits)
    torch.testing.assert_close(model(x + 1., c), logits)


@pytest.mark.parametrize("kind", [Direct, Roles])
def test_only_selected_logit_receives_a_target(kind):
    model = kind()
    _, _, x, c, action, bit = next(released(5, .5, 1, 32, 2))
    opt = torch.optim.SGD(model.parameters(), lr=.2)
    update(model, opt, x, c, torch.zeros_like(action), bit)
    assert torch.count_nonzero(model.out.weight.grad[1]) == 0
    assert model.out.bias.grad[1] == 0


def test_overlap_null_and_trial_accounting():
    for rho in [0., .7, 1.]:
        axes, _ = _axes(1, rho)
        torch.testing.assert_close((axes[:, :, 0]*axes[:, :, 1]).sum(1), torch.full((2,), rho))
    for name in ("roles", "direct"):
        r = trial(name, 9, 1., rounds=3, batch=7, delay=5, n_test=48)
        assert r["params"] == 38 and r["train_reads"] == 21 and r["updates"] == 3
        assert 0 <= r["hits"] <= r["test_reads"] == 48
        assert r["noiseless_form_cosine"] is None and r["total_ms"] > 0
    # A hidden independently sampled sign makes both actions fair on average.
    null = evaluate(Roles(), 24, .2, 8192, True)
    assert null["noiseless_form_cosine"] is None and abs(null["accuracy"] - .5) < .04
