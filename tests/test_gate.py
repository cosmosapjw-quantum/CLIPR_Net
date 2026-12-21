"""P4. Exact pre-call identities, command order, support, limits and the reuse licence."""

import math
import subprocess
import sys
from fractions import Fraction as Fr
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from clipr_net import gate
from clipr_net.contract import ContractError

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "studies"
needs_studies = pytest.mark.skipif(not STUDIES.is_dir(), reason="needs the source checkout")


# --------------------------------------------------------------- before the call
def test_cheap_rule_regret_has_three_equal_exact_forms():
    rng = np.random.default_rng(1)
    strict = 0
    for _ in range(300):
        n = int(rng.integers(2, 12))
        delta = [Fr(int(v), 20) for v in rng.integers(-9, 10, n)]
        z = rng.integers(0, 4, n).tolist()
        weight = [Fr(int(v)) for v in rng.integers(1, 7, n)]
        r = gate.pregate(delta, z, weight)
        assert r["regret"] == r["half"] == r["mixed"] >= 0
        both = any(
            any(delta[i] > 0 for i in rows) and any(delta[i] < 0 for i in rows)
            for rows in ([i for i in range(n) if z[i] == k] for k in set(z))
        )
        assert (r["regret"] > 0) == both
        strict += both
    assert 50 < strict < 300
    # a record with zero gain is compatible with either decision
    assert gate.pregate([Fr(0), Fr(1, 2)], [0, 0])["regret"] == 0
    assert gate.pregate([Fr(1, 10), Fr(-3, 10)], [0, 0])["regret"] == Fr(1, 20)
    assert gate.pregate([0.1, -0.3], [0, 1])["regret"] == 0


def test_information_value_is_bounded_by_total_variation_and_information():
    rng = np.random.default_rng(2)
    assert gate.information_value([Fr(1, 10), Fr(3, 10)], [0, 0], [0, 1]) == 0  # informative, useless
    # a signal that splits opposite signs recovers exactly the regret of the cheap rule
    assert gate.information_value([Fr(1, 10), Fr(-3, 10)], [0, 0], [0, 1]) == Fr(1, 20)
    assert gate.pregate([Fr(1, 10), Fr(-3, 10)], [0, 0])["regret"] == Fr(1, 20)
    for _ in range(200):
        values = np.array([-0.6, -0.2, 0.1, 0.5])
        joint = rng.dirichlet(np.ones(4 * 3 * 2) * 0.5).reshape(4, 3, 2)  # delta, z, w
        delta = np.repeat(values, 6).tolist()
        z = np.tile(np.repeat(np.arange(3), 2), 4).tolist()
        w = np.tile(np.arange(2), 12).tolist()
        v = gate.information_value(delta, z, w, joint.ravel().tolist())
        pz, pzw = joint.sum((0, 2)), joint.sum(0)
        tv = sum(pzw[k, j] * 0.5 * np.abs(joint[:, k, j] / pzw[k, j] - joint.sum(2)[:, k] / pz[k]).sum()
                 for k in range(3) for j in range(2))
        info = sum(joint[d, k, j] * math.log(joint[d, k, j] * pz[k] / (joint.sum(2)[d, k] * pzw[k, j]))
                   for d in range(4) for k in range(3) for j in range(2))
        span = values.max() - values.min()
        assert -1e-12 <= v <= span / 2 * tv + 1e-12 <= span / 2 * math.sqrt(info / 2) + 2e-12


def test_plans_are_separated_only_by_strict_dominance():
    choice, regret = gate.plan(dict(direct=(0.60, 0.60), stored=(0.71, 0.80), paid=(0.55, 0.70)))
    assert choice == "stored" and regret["stored"] == 0 and regret["direct"] == pytest.approx(0.20)
    choice, regret = gate.plan(dict(direct=(0.60, 0.60), stored=(0.55, 0.80)))
    assert choice is None and regret == dict(direct=pytest.approx(0.20), stored=pytest.approx(0.05))
    assert gate.plan(dict(a=(0.5, 0.5), b=(0.5, 0.5)))[0] is None  # a tie is not dominance
    with pytest.raises(ContractError):
        gate.plan(dict(a=(1, 0), b=(0, 1)))


def test_unobserved_half_cube_has_no_certificate():
    # choosing an arm on a half-cube where it was never read: mean in [0, 1], default 0.6
    low, high, fee = Fr(1, 2) * (0 - Fr(3, 5)), Fr(1, 2) * (1 - Fr(3, 5)), Fr(1, 100)
    assert (low, high) == (Fr(-3, 10), Fr(1, 5))
    choice, regret = gate.plan(dict(direct=(Fr(0), Fr(0)), new=(low - fee, high - fee)))
    assert choice is None and regret == dict(direct=Fr(19, 100), new=Fr(31, 100))
    q = Fr(19, 50)  # randomized call that equalizes the two worst cases
    assert Fr(31, 100) * q == Fr(19, 100) * (1 - q) == Fr(589, 5000)
    worst = lambda p: max(Fr(31, 100) * p, Fr(19, 100) * (1 - p))
    assert all(worst(Fr(k, 100)) >= Fr(589, 5000) for k in range(101)) and worst(Fr(0)) == Fr(19, 100)


def test_call_rule_limits_in_temperature_and_price():
    p = gate.call_probability
    assert [p(0.2, 0.1, 0), p(0.1, 0.1, 0), p(0.0, 0.1, 0)] == [1.0, 0.0, 0.0]
    assert p(5.0, 0.1, math.inf) == p(-5.0, 0.1, math.inf) == 0.5
    assert p(0.2, math.inf, 3.0) == 0.0 and p(0.2, -math.inf, 3.0) == 1.0
    assert p(0.3, 0.1, 0.5) + p(-0.1, 0.1, 0.5) == pytest.approx(1.0)
    grid = [p(g / 10, 0.1, 0.25) for g in range(-20, 21)]
    assert grid == sorted(grid) and 0 < grid[0] < grid[-1] < 1
    for t in (1e-3, 1e-6, 1e-12):  # cooling converges to the hard rule away from the tie
        assert p(0.2, 0.1, t) > 1 - 1e-9 and p(0.0, 0.1, t) < 1e-9 and p(0.1, 0.1, t) == 0.5
    assert p(1e308, 0.0, 1e-300) == 1.0 and p(-1e308, 0.0, 1e-300) == 0.0
    for bad in ((math.nan, 0, 1), (0, 0, -1), (math.inf, math.inf, 1)):
        with pytest.raises(ContractError):
            p(*bad)


# ------------------------------------------------------- order of the commands
A2 = np.array([[0, 2, 0], [1, 0, 1], [1, 0, 1]], dtype=object)  # 2 A
B2 = A2.T.copy()  # 2 B, B = A transposed


def test_same_age_and_same_commands_but_ab_and_ba_differ():
    assert all(sum(row) == 2 for m in (A2, B2) for row in m.tolist() + m.T.tolist())
    start = np.array([1, 0, 0], dtype=object)
    ab, ba = start @ A2 @ B2, start @ B2 @ A2
    assert ab.tolist() == [4, 0, 0] and ba.tolist() == [2, 0, 2]
    for c in (Fr(0), Fr(1, 10), Fr(39, 100)):
        assert Fr(ab[0], 4) - Fr(3, 5) - c == Fr(2, 5) - c > 0
        assert Fr(ba[0], 4) - Fr(3, 5) - c == Fr(-1, 10) - c < 0


def test_one_bit_rule_is_optimal_on_all_8190_command_orders():
    positive = 0
    for h in range(1, 13):
        for labels in product((1, 0), repeat=h):  # label 1 is A, label 0 is B
            p = np.array([1, 0, 0], dtype=object)
            last, repeats, bit = 0, 0, 1
            for t, label in enumerate(labels, start=1):
                p = p @ (A2 if label else B2)
                repeats += label == last
                bit = bit and label == t % 2
                last = label
            p0 = Fr(int(p[0]), 2**h)
            assert p0 == Fr(1, 3) + Fr(2, 3) * Fr(-1, 2) ** (repeats + last)
            reuse = bool(bit) and h % 2 == 0
            for c in (Fr(0), Fr(1, 5), Fr(39, 100)):
                assert (p0 - Fr(3, 5) - c > 0) == reuse
            assert reuse or p0 <= Fr(1, 2)
            positive += reuse
    assert positive == 6


def test_reference_gain_is_within_the_transport_radius_of_the_truth():
    rng = np.random.default_rng(3)
    for _ in range(300):
        s, h = int(rng.integers(2, 6)), int(rng.integers(1, 7))
        ref = [rng.dirichlet(np.ones(s), s) for _ in range(h)]
        eps = rng.uniform(0, 0.3, h + 1)
        true = [(1 - e) * k + e * rng.dirichlet(np.ones(s), s) for e, k in zip(eps[1:], ref)]
        p_ref = rng.dirichlet(np.ones(s))
        p_true = (1 - eps[0]) * p_ref + eps[0] * rng.dirichlet(np.ones(s))
        payoff, cost = rng.uniform(-1, 1, s), rng.uniform(0, 0.2)
        values = gate.backward([k.tolist() for k in ref], payoff.tolist())
        assert len(values) == h + 1
        g_ref = float(p_ref @ np.array(values[0])) - cost
        g_true = p_true.copy()
        for k in true:
            g_true = g_true @ k
        g_true = float(g_true @ payoff) - cost
        radius = gate.transport_radius(eps.tolist(), values)
        assert abs(g_true - g_ref) <= radius + 1e-12
        verdict = gate.transport_verdict(g_ref, radius)
        assert verdict != "reuse" or g_true > -1e-12
        assert verdict != "direct" or g_true <= 1e-12
    assert gate.transport_verdict(0.3, 0.1) == "reuse" and gate.transport_verdict(-0.3, 0.1) == "direct"
    assert gate.transport_verdict(0.05, 0.1) == gate.transport_verdict(-0.05, 0.1) == "undetermined"
    with pytest.raises(ContractError):
        gate.transport_radius([0.1], [[0, 1], [0, 1]])


def test_alternating_commands_keep_their_guarantee_until_the_error_budget_is_spent():
    A, B = (A2 / 2).astype(float), (B2 / 2).astype(float)
    worst = np.zeros((3, 3))
    worst[:, 2] = 1  # every deviation goes to a state where the stored relation fails
    for eps, c in product((0.0, 0.01, 0.05, 0.1), (0.0, 0.1, 0.3)):
        p = np.array([1.0, 0.0, 0.0])
        for h in range(1, 13):
            p = p @ ((1 - eps) * (A if h % 2 else B) + eps * worst)
            if h % 2 == 0:
                assert p[0] >= (1 - eps) ** h - 1e-12
                if (1 - eps) ** h > 0.6 + c:
                    assert p[0] - 0.6 - c > 0


# ------------------------------------------------ measurement support and horizon
@needs_studies
def test_simultaneous_radius_and_horizon_agree_with_the_certification_study():
    sys.path.insert(0, str(STUDIES / "certify"))
    try:
        import validity as v
    finally:
        sys.path.pop(0)
    sums, early, pending, *_ = v.generate(8201)
    lo, hi, _, radius = v.windows(early, pending)
    lengths, missing = v.M * (hi - lo + 1), np.array([pending[a : b + 1].sum(0) for a, b in zip(lo, hi)])
    for k in (0, 17, 135):
        for arm in range(v.K):
            want = gate.hoeffding_radius(int(lengths[k]), v.K * v.N * v.W, v.ALPHA, int(missing[k, arm]))
            assert radius[k, arm] == pytest.approx(want, rel=0, abs=1e-15)
    for obs, miss in ((early, pending), (sums, np.zeros_like(pending))):
        chosen = v.choose(obs, miss, v.RATE, v.FEE)
        assert gate.safe_horizon(chosen.now, v.RATE, 0.5, v.H) == chosen.lifetime > 0
    assert gate.safe_horizon(0.05, 0.0, 0.5, 64) == 64 and gate.safe_horizon(-0.01, 0.004, 0.5) == 0
    # a sign reversal after the log keeps the same record and voids the horizon
    row = v.validate(8201)
    assert row[5] == 1 and row[7] == 0 and row[8] == row[3] > 0


@needs_studies
@pytest.mark.parametrize("script,record", [("seven.py", "exact.json"), ("sensor.py", "sensor.json")])
def test_exact_priced_observation_checks_replay_byte_for_byte(script, record):
    folder = STUDIES / "memorycheck"
    out = subprocess.run([sys.executable, script], cwd=folder, capture_output=True, check=True)
    assert out.stdout == (folder / record).read_bytes()


def test_priced_signal_formula_at_its_price_limits():
    value = lambda e, c: Fr(1, 16) + max(Fr(0), (1 - 3 * e) / 128 - Fr(5, 8) * c)
    assert value(Fr(0), Fr(0)) == Fr(9, 128) and value(Fr(1, 3), Fr(0)) == Fr(1, 16)
    assert value(Fr(1, 2), Fr(0)) == value(Fr(0), Fr(1, 80)) == Fr(1, 16)
    assert value(Fr(1, 4), Fr(1, 400)) == Fr(161, 2560) > Fr(160, 2560)
    # buying for every symbol breaks even at (1 - 3e)/128, buying after one bit at (1 - 3e)/80
    e = Fr(1, 4)
    assert (1 - 3 * e) / 128 < Fr(1, 400) < (1 - 3 * e) / 80
    assert all(value(e, Fr(k, 1000)) >= value(e, Fr(k + 1, 1000)) for k in range(50))


# ----------------------------------------------------------------- the licence
def test_licence_needs_enough_agreeing_audits_and_is_withdrawn_at_once():
    m = gate.MismatchMonitor(0.10)
    assert m.state == "probation" and m.upper() == 1.0 and m.lam == pytest.approx(0.4) and m.alarm == 7
    first = None
    for n in range(1, 201):
        if m.add(False) == "licensed" and first is None:
            first = n
    assert first == math.ceil(math.log(20) / (0.4 * 0.05)) == 150
    # a young licence is lost through the bound itself: three mismatches after 200 audits
    states = [m.add(True) for _ in range(3)]
    assert states == ["licensed", "licensed", "withdrawn"] and m.upper() > 0.10
    for _ in range(500):
        assert m.add(False) == "withdrawn"
    m.reset()
    assert (m.state, m.n, m.epoch) == ("probation", 0, 1)
    # an old licence has slack in the bound; a burst inside the window still withdraws it
    for _ in range(2000):
        m.add(False)
    states = [m.add(True) for _ in range(7)]
    assert states == ["licensed"] * 6 + ["withdrawn"] and m.upper() < 0.10 and not m.licensed
    for bad in (dict(tolerance=0), dict(tolerance=0.1, alpha=1), dict(tolerance=0.1, lam=9)):
        with pytest.raises(ContractError):
            gate.MismatchMonitor(**bad)


def test_licence_error_rate_and_the_selected_population():
    rng = np.random.default_rng(7)
    # mismatch rate above the tolerance: a licence is a false grant
    grants = 0
    for _ in range(400):
        m = gate.MismatchMonitor(0.10, window=10**9, alarm=10**9)  # bound only, no alarm
        grants += any(m.add(x) == "licensed" for x in rng.random(1500) < 0.105)
    assert grants / 400 <= 0.05
    # reuse acts on hits only: 10 % of traffic, where a quarter of stored decisions are wrong
    selected = rng.random(4000) < 0.25
    everyone = np.where(rng.random(4000) < 0.1, rng.random(4000) < 0.25, rng.random(4000) < 0.02)
    on_selected, on_everyone = gate.MismatchMonitor(0.10), gate.MismatchMonitor(0.10)
    assert not any(on_selected.add(x) == "licensed" for x in selected)
    assert on_selected.state == "withdrawn"
    assert any(on_everyone.add(x) == "licensed" for x in everyone)
    assert everyone.mean() < 0.10 < selected.mean()
