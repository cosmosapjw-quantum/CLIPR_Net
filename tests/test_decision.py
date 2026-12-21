import numpy as np
import pytest
import torch
from clipr_net import estimate, proposal, action, radius, recover
from clipr_net import experiment as exp
from clipr_net.world import block, world, schedule, T, D

torch.set_num_threads(1)


def test_exact_control_variate():
    # Every arm sees the Cartesian product of all contexts and 20 equiprobable coins.
    x = np.tile(np.repeat(np.arange(64), 20), (4, 1))
    u = np.tile(np.arange(20), 64)
    p = np.full((5, 64), 0.60)
    p[1:] = np.where(np.arange(4)[:, None] == np.arange(64) % 4, 0.85, 0.15)
    candidate = 1 + np.arange(64) % 4
    direct = np.zeros(64, dtype=int)
    for flip, expected in [(False, 0.25), (True, -0.45)]:
        rates = 1 - p[1:] if flip else p[1:]
        y = u < 20 * rates[:, x[0]] - 1e-9
        assert estimate(direct, candidate, x, y) == pytest.approx((expected, 1))
        assert estimate(candidate, direct, x, y) == pytest.approx((-expected, 1))
        assert estimate(direct, direct, x, y) == (0.0, 0.0)


def test_generic_estimator_against_direct_sum():
    rng = np.random.default_rng(19)
    x = np.tile(np.arange(64), (4, 1))
    y = rng.integers(2, size=x.shape)
    p = np.vstack([np.full(64, 0.60), y])
    for _ in range(100):
        d, r = rng.integers(5, size=(2, 64))
        wanted = (p[r, x[0]] - p[d, x[0]]).mean()
        assert estimate(d, r, x, y)[0] == pytest.approx(wanted)


def test_projection_is_conditional_mean():
    a = np.random.default_rng(9).random((4, 64))
    masks = np.array([0, 63, 3, 5])
    p = recover(a, masks)
    assert np.allclose(p[0], a[0].mean())
    assert np.array_equal(p[1], a[1])
    assert np.allclose(recover(p, masks), p)
    assert np.allclose((p * (a - p)).sum(1), 0.0)
    assert np.allclose(p.mean(1), a.mean(1))


def test_mask_discovery_and_no_oracle():
    x = np.tile(np.arange(64), (4, 1))
    y = ((x >> 1) ^ (x >> 4)) & 1
    z, idx = proposal(x, y)
    assert np.array_equal(z, y)
    assert (idx == 18).all()
    assert not action(np.full((4, 64), 0.6)).any()


def test_no_dormant_call(monkeypatch):
    monkeypatch.setattr(exp, "fit", lambda *a: (np.full((4, 64), 0.5), 1))

    def forbidden(*args):
        pytest.fail("sleeping path executed")

    monkeypatch.setattr(exp, "recover", forbidden)
    x = np.tile(np.arange(64), (4, 2))
    y = np.zeros_like(x)
    y[:, 1::2] = 1
    y[:, 96:] = 1 - y[:, 96:]
    for name in ("Value", "Bound", "Direct", "Cheap"):
        _, meta = exp.select(name, 2, x, y, 0, steps=1)
        assert meta[2] == 0


def test_probe_delay_and_chosen_only():
    p, cuts = world(43, "mixed")
    _, _, slots = schedule(43, 128, 3)
    assert slots.max() + D < T and len(np.unique(slots)) == 512
    trace = [block(43, 3, np.full(64, k), p, cuts) for k in (0, 4)]
    assert np.array_equal(trace[0][1], trace[1][1])


def test_invalid_logs():
    a = np.ones(64, dtype=int)
    for x in (np.zeros((4, 0), int), np.full((4, 3), -1), np.ones((4, 1), float)):
        with pytest.raises(ValueError):
            estimate(a, a, x, x)
    assert radius(0, 32) == 0
    assert radius(1, 32) > radius(1, 128)
    with pytest.raises(ValueError):
        radius(1, 0)


def test_reproducible_fixed_steps():
    a, _ = exp.run(31, "mixed", "Value", 0, 3)
    b, _ = exp.run(31, "mixed", "Value", 0, 3)
    assert a["updates"] == 45
    assert (a["correct"], a["recovered"]) == (b["correct"], b["recovered"])
