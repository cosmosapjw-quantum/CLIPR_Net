import json
from pathlib import Path

import numpy as np
import pytest

import validity as v


def test_all_half_cubes_orientations():
    rng = np.random.default_rng(803)
    mu = rng.uniform(size=v.N)
    beta = v.SIGNS @ (mu - 0.5) / v.N
    for polarity in [-1, 1]:
        values = (v.SIGNS[1:] == polarity) @ (mu - 0.6) / v.N
        np.testing.assert_allclose(
            values, (0.5) * (beta[0] + polarity * beta[1:] - 0.1), atol=1e-14
        )


def test_pairwise_identity():
    rng = np.random.default_rng(804)
    mu = rng.uniform(size=(v.K, v.N))
    d, r = rng.integers(v.K + 1, size=(2, v.N))
    weights = (r == np.arange(1, v.K + 1)[:, None]).astype(int) - (
        d == np.arange(1, v.K + 1)[:, None]
    )
    beta = (mu - 0.5) @ v.SIGNS.T / v.N
    hat = weights @ v.SIGNS.T / v.N
    val = np.sum(hat * beta) - 0.1 * weights.mean(1).sum()
    truth = np.vstack([np.full(v.N, 0.6), mu])
    assert val == pytest.approx(
        (truth[r, np.arange(v.N)] - truth[d, np.arange(v.N)]).mean()
    )


def test_delay_contains_completion():
    obs, early, pending, _, _, _ = v.generate(8201)
    _, _, scores, rad = v.windows(obs, np.zeros_like(pending))
    _, _, low, erad = v.windows(early, pending)
    assert np.max(np.abs(scores - low) + rad[:, :, None] - erad[:, :, None]) < 1e-14
    assert (
        v.choose(early, pending, v.RATE, v.FEE).lifetime
        <= v.choose(obs, np.zeros_like(pending), v.RATE, v.FEE).lifetime
    )
    assert v.choose(obs, np.zeros_like(pending), 0, 1.0).lifetime == 0
    with pytest.raises(ValueError):
        v.choose(obs, pending, -0.1, 0)
    with pytest.raises(ValueError):
        v.windows(obs, np.full((16, 4), 129))


def test_support_and_coverage():
    out = v.run()
    assert out == json.loads(Path(__file__).with_name("summary.json").read_text())
    assert out["unsupported"]["randomized_regret"] == "589/5000"
    assert out["invalid_smooth"] == out["family_failures"] == 0
    assert out["invalid_shock"] == out["certified_future_blocks"] == 1098
