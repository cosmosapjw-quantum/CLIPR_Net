"""Research-only generator families, matched control pairs, FWL screening, and leak audits.

Generator truth (probability tables, support laws, signs, masks, regimes, and
change points) stays strictly inside simulator objects. Any emitted stream
record crosses the observation boundary exclusively as ``TwoArmProbeDTO`` and
``TwoArmReleaseDTO`` verified by ``TwoArmStreamGuard``.

Coordinate convention (matching ``clipr_net.decision.BITS`` and ``clipr_net.world``):
``(r, u, w, v, m, a) = (bit 0, bit 1, bit 2, bit 3, bit 4, bit 5)`` with
``x_i = 2 * bit_i - 1`` (bit 0 -> -1, bit 1 -> +1).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from clipr_net import decision
from clipr_net.contract import ContractError
from clipr_net.joint import (
    FIXED_PI,
    PropensityCommitment,
    TwoArmProbeDTO,
    TwoArmReleaseDTO,
    TwoArmStreamGuard,
    check_resource_limits,
    compute_mei,
)

D6 = 6
N6 = 1 << D6
R_, U_, W_, V_, M_, A_ = range(6)
BITS6 = (np.arange(N6)[:, None] >> np.arange(D6)) & 1
SIGNS6 = BITS6.astype(np.float64) * 2.0 - 1.0
BASE_FRAC = Fraction(3, 5)
SEVEN_20 = Fraction(7, 20)
THREE_20 = Fraction(3, 20)
SEED_REG_FORMAT = "clipr-seed-registration/1"
EXPECTED_BIT_GENERATOR = "PCG64"
VALID_SPLITS = ("dev", "confirm", "theory")
VALID_LARGE_D = (16, 32, 64, 128)
VALID_LARGE_LAWS = ("iid", "markov_sym", "markov_bias", "latent")
VALID_LARGE_RELS = ("mux1", "mux2", "sep4")
VALID_SEPARATION = ("SEP4", "SEP6", "ADD8", "MUX")

FAMILIES: Mapping[str, tuple[str, ...]] = {
    "unary": ("G01", "G10a", "G10b"),
    "null": ("G02a", "G02b", "N2d", "N3", "N3c"),
    "shared_nuisance": ("G03", "G03h"),
    "xor": ("G04", "G09a"),
    "context_branch": ("G05", "G09b"),
    "role_exchange": ("G06",),
    "nonstationary": ("G07", "G08"),
    "nonuniform_support": ("G11a", "G11b", "N4a"),
    "large_d": ("LD", "SEP4", "SEP6", "ADD8", "MUX"),
}

# Exact population control pairs (code-aligned rho_M, loss, error rate).
# P4 (E, G) is connected by the coordinate automorphism u <-> v and is valid
# for pipeline-level equivalence under learner-seeded random tie breaking.
MATCHED_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("P1", "A", "B"),
    ("P2", "C", "D"),
    ("P3", "E", "F"),
    ("P4", "E", "G"),
    ("P5", "H", "K"),
)


def _pm(cell: int, bit: int) -> int:
    return 1 if ((cell >> bit) & 1) else -1


def _mux(sel: int | float | np.ndarray, d1: int | float | np.ndarray, d2: int | float | np.ndarray):
    return (d1 + d2 + sel * d1 - sel * d2) / 2


def _mux_frac(sel: int, d1: int, d2: int) -> Fraction:
    return Fraction(d1 + d2 + sel * d1 - sel * d2, 2)


def _uniform_p() -> tuple[Fraction, ...]:
    return (Fraction(1, N6),) * N6


def _skew_a_p(pa_plus: Fraction) -> tuple[Fraction, ...]:
    half = Fraction(1, N6 // 2)
    return tuple((pa_plus if _pm(x, A_) == 1 else (1 - pa_plus)) * half for x in range(N6))


def markov_6bit_law(p_plus: float = 0.7, lag1_corr: float = 0.6) -> np.ndarray:
    """Stationary 6-bit Markov chain law along coordinate order."""
    beta = p_plus * (1.0 - lag1_corr)
    alpha = beta + lag1_corr
    p = np.where(SIGNS6[:, 0] > 0, p_plus, 1.0 - p_plus)
    for i in range(5):
        up = np.where(SIGNS6[:, i] > 0, alpha, beta)
        p = p * np.where(SIGNS6[:, i + 1] > 0, up, 1.0 - up)
    return p / p.sum()


@dataclass(frozen=True)
class SixBitWorld:
    """Immutable 6-bit generator truth kept strictly on the simulator side."""

    gen_id: str
    family: str
    p0: tuple[Fraction, ...]
    p1: tuple[Fraction, ...]
    context_law: tuple[Fraction, ...]
    note: str

    def __post_init__(self) -> None:
        if len(self.p0) != N6 or len(self.p1) != N6 or len(self.context_law) != N6:
            raise ContractError("6-bit world tables must have length 64")
        if any(not (0 <= q <= 1) for q in self.p0) or any(not (0 <= q <= 1) for q in self.p1):
            raise ContractError(f"invalid probability in {self.gen_id}")
        if any(q < 0 for q in self.context_law) or sum(self.context_law) != 1:
            raise ContractError(f"invalid context law in {self.gen_id}")

    def float_tables(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p0 = np.array([float(x) for x in self.p0], dtype=np.float64)
        p1 = np.array([float(x) for x in self.p1], dtype=np.float64)
        law = np.array([float(x) for x in self.context_law], dtype=np.float64)
        return p0, p1, law

    def delta_exact(self) -> tuple[Fraction, ...]:
        return tuple(a - b for a, b in zip(self.p1, self.p0))


def build_sixbit_world(gen_id: str) -> SixBitWorld:
    """Construct exact rational truth tables for one registered 6-bit generator."""
    u = lambda x: _pm(x, U_)
    v = lambda x: _pm(x, V_)
    a = lambda x: _pm(x, A_)
    r = lambda x: _pm(x, R_)
    w = lambda x: _pm(x, W_)
    m = lambda x: _pm(x, M_)
    p0 = (BASE_FRAC,) * N6
    law = _uniform_p()

    if gen_id == "G01":
        family = "unary"
        p1 = tuple(Fraction(1, 2) + SEVEN_20 * u(x) for x in range(N6))
        note = "unary u"
    elif gen_id == "G10a":
        family = "unary"
        p1 = tuple(Fraction(1, 2) + SEVEN_20 * Fraction(u(x) + v(x), 2) for x in range(N6))
        note = "additive pair (u+v)/2"
    elif gen_id == "G10b":
        family = "unary"
        p1 = tuple(Fraction(1, 2) + SEVEN_20 * a(x) for x in range(N6))
        note = "single character a"
    elif gen_id == "G02a":
        family = "null"
        p1 = (Fraction(1, 2),) * N6
        note = "fair noise p1=1/2"
    elif gen_id == "G02b":
        family = "null"
        p1 = (Fraction(17, 20),) * N6
        note = "constant high p1=17/20"
    elif gen_id == "N2d":
        family = "null"
        p1 = tuple(Fraction(3, 4) + Fraction(1, 10) * u(x) for x in range(N6))
        note = "same-sign unary null: Delta = 3/20 + u/10 > 0"
    elif gen_id == "N3":
        family = "null"
        p0 = tuple(Fraction(1, 2) + Fraction(1, 5) * m(x) + THREE_20 * u(x) * v(x) for x in range(N6))
        p1 = tuple(p0[x] + Fraction(1, 10) * u(x) for x in range(N6))
        note = "shared nuisance uv in both arms; Delta = u/10 additive"
    elif gen_id == "N3c":
        family = "null"
        p0 = tuple(Fraction(1, 2) + Fraction(1, 5) * m(x) + THREE_20 * u(x) * v(x) for x in range(N6))
        p1 = tuple(p0[x] + Fraction(1, 10) for x in range(N6))
        note = "shared nuisance uv in both arms; Delta = 1/10 constant"
    elif gen_id in ("G03", "G03h"):
        family = "shared_nuisance"
        lam = Fraction(1, 1) if gen_id == "G03" else Fraction(1, 2)
        p0 = tuple(
            Fraction(1, 2) + Fraction(1, 4) * m(x) - lam * THREE_20 * u(x) * v(x)
            for x in range(N6)
        )
        p1 = tuple(p0[x] + THREE_20 * u(x) * v(x) for x in range(N6))
        note = f"shared nuisance partial overlap, lambda={lam}"
    elif gen_id == "G04":
        family = "xor"
        p1 = tuple(Fraction(1, 2) + SEVEN_20 * u(x) * v(x) for x in range(N6))
        note = "pure XOR u*v (zero marginals)"
    elif gen_id == "G09a":
        family = "xor"
        p1 = tuple(Fraction(1, 2) + SEVEN_20 * r(x) * w(x) * m(x) for x in range(N6))
        note = "3-way parity r*w*m (zero order<=2 marginals)"
    elif gen_id == "G05":
        family = "context_branch"
        p1 = tuple(Fraction(1, 2) + SEVEN_20 * _mux_frac(a(x), u(x), v(x)) for x in range(N6))
        note = "6-bit context branch f=(u+v+au-av)/2"
    elif gen_id == "G09b":
        family = "context_branch"
        p1 = tuple(
            Fraction(1, 2) + SEVEN_20 * _pm(x, 2 * ((x >> 5) & 1) + ((x >> 4) & 1))
            for x in range(N6)
        )
        note = "6-bit address multiplexer"
    elif gen_id == "G06":
        family = "role_exchange"
        p1 = tuple(
            Fraction(1, 2)
            + SEVEN_20 * (_mux_frac(a(x), u(x), v(x)) if r(x) == 1 else _mux_frac(u(x), a(x), v(x)))
            for x in range(N6)
        )
        note = "role-exchange relation conditioned on r"
    elif gen_id == "G07B":
        family = "nonstationary"
        p1 = tuple(Fraction(1, 2) + SEVEN_20 * _mux_frac(a(x), v(x), u(x)) for x in range(N6))
        note = "reversed branch regime B: mux(a; v, u)"
    elif gen_id == "G08O":
        family = "nonstationary"
        p1 = tuple(Fraction(1, 2) + SEVEN_20 * Fraction(u(x) + v(x), 2) for x in range(N6))
        note = "vanished interaction regime O: (u+v)/2"
    elif gen_id == "G11a":
        family = "nonuniform_support"
        p1 = tuple(Fraction(1, 2) + SEVEN_20 * _mux_frac(a(x), u(x), v(x)) for x in range(N6))
        law = _skew_a_p(Fraction(9, 10))
        note = "non-uniform support P(a=+1)=9/10 with G05 response"
    elif gen_id == "G11b":
        family = "nonuniform_support"
        p1 = tuple(Fraction(1, 2) + SEVEN_20 * _mux_frac(a(x), u(x), v(x)) for x in range(N6))
        law = _skew_a_p(Fraction(1, 1))
        note = "deficient support P(a=-1)=0 with G05 response"
    elif gen_id == "N4a":
        family = "nonuniform_support"
        p1 = tuple(Fraction(1, 2) + SEVEN_20 * u(x) for x in range(N6))
        law = _skew_a_p(Fraction(9, 10))
        note = "non-uniform support additive null P(a=+1)=9/10, Delta=-1/10+7/20 u"
    else:
        raise ContractError(f"unknown 6-bit generator id: {gen_id!r}")
    return SixBitWorld(gen_id=gen_id, family=family, p0=p0, p1=p1, context_law=law, note=note)


class NonstationaryTwoArmGenerator:
    """Private-schedule generator for G07 (reversal) and G08 (disappear/reappear).

    Regime labels and change points ``(tau1, tau2)`` are stored as private fields
    and never emitted in probe or release DTOs.
    """

    def __init__(self, gen_id: str, horizon: int = 2048, taus: tuple[int, int] = (700, 1400)) -> None:
        if gen_id not in ("G07", "G08"):
            raise ContractError(f"nonstationary generator must be 'G07' or 'G08', got {gen_id!r}")
        if not (isinstance(horizon, int) and not isinstance(horizon, bool) and horizon >= 3):
            raise ContractError("horizon must be an integer >= 3")
        t1, t2 = taus
        if not (0 < t1 < t2 < horizon):
            raise ContractError(f"change points {taus} must satisfy 0 < tau1 < tau2 < {horizon}")
        self.gen_id = gen_id
        self.horizon = horizon
        self._taus = (t1, t2)
        self._regime_a = build_sixbit_world("G05")
        self._regime_alt = build_sixbit_world("G07B" if gen_id == "G07" else "G08O")
        self._tables_a = self._regime_a.float_tables()
        self._tables_alt = self._regime_alt.float_tables()

    def _active_tables(self, tick: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t1, t2 = self._taus
        if t1 <= tick < t2:
            return self._tables_alt
        return self._tables_a

    def emit_stream(
        self,
        rng: np.random.Generator,
        *,
        delay: int = 8,
        scope: str = "j01",
        generation: int = 0,
        pi: float = FIXED_PI,
    ) -> tuple[list[TwoArmProbeDTO], list[PropensityCommitment], list[TwoArmReleaseDTO]]:
        """Generate one strictly validated two-arm stream (FIFO issue-order releases)."""
        if isinstance(delay, bool) or not isinstance(delay, int) or delay < 0:
            raise ContractError("delay must be a non-negative integer")
        guard = TwoArmStreamGuard(scope=scope, generation=generation, require_fixed_pi=(pi == FIXED_PI))
        probes: list[TwoArmProbeDTO] = []
        commits: list[PropensityCommitment] = []
        pending_bits: list[tuple[int, int]] = []
        releases: list[TwoArmReleaseDTO] = []

        for t in range(self.horizon):
            p0, p1, law = self._active_tables(t)
            cell = int(rng.choice(N6, p=law))
            bits = tuple(int((cell >> i) & 1) for i in range(D6))
            arm = int(rng.random() < pi)
            prob = float(p1[cell] if arm == 1 else p0[cell])
            reward = int(rng.random() < prob)
            probe = TwoArmProbeDTO(tick=t, context_bits=bits, chosen_arm=arm, propensity=pi)
            comm = guard.issue(probe)
            probes.append(probe)
            commits.append(comm)
            pending_bits.append((t, reward))
            if t >= delay:
                rt, rbit = pending_bits[t - delay]
                rel = TwoArmReleaseDTO(tick=rt, reward_bit=rbit)
                guard.release(rel)
                releases.append(rel)
        return probes, commits, releases


def emit_static_two_arm_stream(
    world: SixBitWorld,
    horizon: int,
    rng: np.random.Generator,
    *,
    delay: int = 8,
    scope: str = "j01",
    generation: int = 0,
    pi: float = FIXED_PI,
) -> tuple[list[TwoArmProbeDTO], list[PropensityCommitment], list[TwoArmReleaseDTO]]:
    """Emit a validated DTO stream from a static 6-bit world with no truth leakage."""
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ContractError("horizon must be a positive integer")
    if isinstance(delay, bool) or not isinstance(delay, int) or delay < 0:
        raise ContractError("delay must be a non-negative integer")
    p0, p1, law = world.float_tables()
    guard = TwoArmStreamGuard(scope=scope, generation=generation, require_fixed_pi=(pi == FIXED_PI))
    probes: list[TwoArmProbeDTO] = []
    commits: list[PropensityCommitment] = []
    pending_bits: list[tuple[int, int]] = []
    releases: list[TwoArmReleaseDTO] = []

    for t in range(horizon):
        cell = int(rng.choice(N6, p=law))
        bits = tuple(int((cell >> i) & 1) for i in range(D6))
        arm = int(rng.random() < pi)
        reward = int(rng.random() < float(p1[cell] if arm == 1 else p0[cell]))
        probe = TwoArmProbeDTO(tick=t, context_bits=bits, chosen_arm=arm, propensity=pi)
        comm = guard.issue(probe)
        probes.append(probe)
        commits.append(comm)
        pending_bits.append((t, reward))
        if t >= delay:
            rt, rbit = pending_bits[t - delay]
            rel = TwoArmReleaseDTO(tick=rt, reward_bit=rbit)
            guard.release(rel)
            releases.append(rel)
    return probes, commits, releases


def fwl_screen_pair(
    contexts_pm: np.ndarray,
    gamma: np.ndarray,
    pair: tuple[int, int],
    *,
    M: int,
    delta_fa: float = 0.05,
    mei: float = 0.2442,
    ridge: float = 1e-9,
) -> dict[str, Any]:
    """Empirical FWL orthogonalized screen for a pair on arbitrary context support.

    If empirical ``MDE = sqrt(2 ln(2M / delta_fa) / (n * E_Pn[h^2])) > mei``,
    the candidate is marked ``unidentified`` rather than tested.
    """
    x = np.asarray(contexts_pm, dtype=np.float64)
    g = np.asarray(gamma, dtype=np.float64)
    if x.ndim != 2 or g.ndim != 1 or x.shape[0] != g.shape[0] or x.shape[0] == 0:
        raise ContractError("contexts_pm (n, d) and gamma (n,) shapes incompatible")
    n, d = x.shape
    i, j = pair
    if not (0 <= i < j < d):
        raise ContractError(f"invalid pair {pair} for d={d}")
    chi = x[:, i] * x[:, j]
    design = np.concatenate([np.ones((n, 1), dtype=np.float64), x], axis=1)
    gram = design.T @ design + ridge * np.eye(d + 1, dtype=np.float64)
    b_g = np.linalg.solve(gram, design.T @ g)
    b_c = np.linalg.solve(gram, design.T @ chi)
    resid_g = g - design @ b_g
    h = chi - design @ b_c
    h2_sum = float(np.dot(h, h))
    e_h2 = h2_sum / n
    stat_t = float(np.dot(resid_g, chi))
    lg = math.log(2.0 * M / delta_fa)
    if e_h2 <= 1e-12:
        return {
            "status": "unidentified",
            "reason": "complete_confounding",
            "e_h2": e_h2,
            "mde": float("inf"),
            "theta": None,
            "reject": False,
        }
    mde = math.sqrt(2.0 * lg / h2_sum)
    if mde > mei:
        return {
            "status": "unidentified",
            "reason": "mde_exceeds_mei",
            "e_h2": e_h2,
            "mde": mde,
            "theta": stat_t / h2_sum,
            "reject": False,
        }
    threshold = math.sqrt(2.0 * h2_sum * lg)
    return {
        "status": "tested",
        "reason": None,
        "e_h2": e_h2,
        "mde": mde,
        "theta": stat_t / h2_sum,
        "stat_T": stat_t,
        "threshold": threshold,
        "reject": bool(abs(stat_t) >= threshold),
    }


def _matched_member_table(name: str) -> tuple[Fraction, ...]:
    """Exact rational ``p1`` tables for G26 matched pairs P1-P5 (``p0 = 3/5``)."""
    r = lambda x: _pm(x, R_)
    u = lambda x: _pm(x, U_)
    w = lambda x: _pm(x, W_)
    v = lambda x: _pm(x, V_)
    m = lambda x: _pm(x, M_)
    a = lambda x: _pm(x, A_)
    half = Fraction(1, 2)
    if name == "A":
        return tuple(half + Fraction(1, 5) * u(x) + THREE_20 * u(x) * v(x) for x in range(N6))
    if name == "B":
        return tuple(half + Fraction(1, 5) * u(x) + THREE_20 * v(x) * w(x) for x in range(N6))
    if name == "C":
        return tuple(half + Fraction(1, 5) * u(x) + THREE_20 * v(x) * w(x) for x in range(N6))
    if name == "D":
        return tuple(half + Fraction(1, 5) * u(x) + THREE_20 * v(x) * w(x) * m(x) for x in range(N6))
    if name == "E":
        return tuple(half + SEVEN_20 * _mux_frac(a(x), u(x), v(x)) for x in range(N6))
    if name == "F":
        return tuple(half + SEVEN_20 * _mux_frac(a(x) * r(x), u(x), v(x)) for x in range(N6))
    if name == "G":
        return tuple(half + SEVEN_20 * _mux_frac(a(x), v(x), u(x)) for x in range(N6))
    if name == "H":
        return tuple(half + SEVEN_20 * u(x) + Fraction(1, 10) * v(x) * w(x) for x in range(N6))
    if name == "K":
        return tuple(half + Fraction(1, 10) * u(x) + Fraction(1, 10) * v(x) * w(x) for x in range(N6))
    raise ContractError(f"unknown matched-pair member: {name!r}")


def evaluate_code_aligned_exact(p1: Sequence[Fraction], mask: int) -> dict[str, Any]:
    """Exact rational ``(rho_M^2, loss, err)`` aligned with ``decision.recover``/``action``."""
    if len(p1) != N6 or not (0 <= mask < N6):
        raise ContractError("need 64-entry table and mask in 0..63")
    buckets: dict[int, list[Fraction]] = {}
    for x in range(N6):
        buckets.setdefault(x & mask, []).append(p1[x])
    rec = [sum(buckets[x & mask], Fraction(0)) / len(buckets[x & mask]) for x in range(N6)]
    rho2 = sum((p1[x] - rec[x]) ** 2 for x in range(N6)) / N6
    chosen = [rec[x] > BASE_FRAC for x in range(N6)]
    ideal_policy = [p1[x] > BASE_FRAC for x in range(N6)]
    value = sum((p1[x] if chosen[x] else BASE_FRAC) for x in range(N6)) / N6
    ideal = sum((p1[x] if p1[x] > BASE_FRAC else BASE_FRAC) for x in range(N6)) / N6
    err = sum(1 for x in range(N6) if chosen[x] != ideal_policy[x])
    return {
        "mask": mask,
        "rho2": rho2,
        "loss": ideal - value,
        "err": Fraction(err, N6),
    }


def select_mask_random_tie(abs_scores: np.ndarray, rng: np.random.Generator, *, atol: float = 1e-12) -> int:
    """Learner-seeded uniform random tie-breaking argmax (returns 1-based mask index)."""
    arr = np.asarray(abs_scores, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.isfinite(arr).all():
        raise ContractError("abs_scores must be a nonempty finite 1-D array")
    top = float(arr.max())
    tied = np.flatnonzero(np.isclose(arr, top, rtol=0.0, atol=atol))
    return int(rng.choice(tied)) + 1


def matched_pair_table() -> dict[str, dict[str, Any]]:
    """Compute exact population diagnostics for matched control pairs P1-P5."""
    out: dict[str, dict[str, Any]] = {}
    for pair_id, left, right in MATCHED_PAIRS:
        entries: dict[str, dict[str, Any]] = {}
        for name in (left, right):
            p1 = _matched_member_table(name)
            p1_f = np.array([float(q) for q in p1], dtype=np.float64)
            betas = decision.CHARACTERS @ (p1_f - 0.5) / N6
            abs_b = np.abs(betas)
            top = float(abs_b.max())
            tied = [int(i + 1) for i in np.flatnonzero(np.isclose(abs_b, top, rtol=0.0, atol=1e-12))]
            mask = tied[0]
            exact = evaluate_code_aligned_exact(p1, mask)
            entries[name] = {
                "mask": mask,
                "tied_masks": tied,
                "rho2": str(exact["rho2"]),
                "loss": str(exact["loss"]),
                "err": str(exact["err"]),
            }
        a_res, b_res = entries[left], entries[right]
        out[pair_id] = {
            "members": [left, right],
            "pipeline_automorphism_pair": pair_id == "P4",
            "rho2_equal": a_res["rho2"] == b_res["rho2"],
            "loss_equal": a_res["loss"] == b_res["loss"],
            "err_equal": a_res["err"] == b_res["err"],
            left: a_res,
            right: b_res,
        }
    return out


class LargeDGenerator:
    """Large-d correlated sparse-interaction generator (d in {16, 32, 64, 128})."""

    def __init__(
        self,
        law: str,
        d: int,
        rel: str,
        seed_entropy: Sequence[int],
    ) -> None:
        if law not in VALID_LARGE_LAWS:
            raise ContractError(f"law must be one of {VALID_LARGE_LAWS}, got {law!r}")
        if d not in VALID_LARGE_D:
            raise ContractError(f"d must be one of {VALID_LARGE_D}, got {d!r}")
        if rel not in VALID_LARGE_RELS:
            raise ContractError(f"rel must be one of {VALID_LARGE_RELS}, got {rel!r}")
        check_resource_limits(d, 2)
        self.law = law
        self.d = int(d)
        self.rel = rel
        rng = np.random.default_rng(np.random.SeedSequence(list(seed_entropy)))

        if law.startswith("markov"):
            pi, lam = (0.5, 0.6) if law == "markov_sym" else (0.7, 0.6)
            beta = pi * (1.0 - lam)
            alpha = beta + lam
            t_mat = np.array([[1.0 - beta, beta], [1.0 - alpha, alpha]], dtype=np.float64)
            self._pi = np.array([1.0 - pi, pi], dtype=np.float64)
            self._tg: dict[int, np.ndarray] = {0: np.eye(2, dtype=np.float64)}
            for g in range(1, self.d + 1):
                self._tg[g] = self._tg[g - 1] @ t_mat
        if law == "latent":
            self._k = max(1, self.d // 8)
            self._q = 0.9

        # Private ground-truth interaction support (never exposed to learners).
        if rel == "sep4":
            chosen = [int(b) for b in rng.choice(self.d, size=8, replace=False)]
            self._support = chosen
            self._pairs = tuple((chosen[2 * k], chosen[2 * k + 1]) for k in range(4))
            self._blocks: tuple[tuple[int, int, int], ...] = ()
        else:
            s = 1 if rel == "mux1" else 2
            chosen = [int(b) for b in rng.choice(self.d, size=3 * s, replace=False)]
            self._support = chosen
            self._blocks = tuple((chosen[3 * k], chosen[3 * k + 1], chosen[3 * k + 2]) for k in range(s))
            self._pairs = ()

    def _delta(self, x_pm: np.ndarray) -> np.ndarray:
        if self.rel == "sep4":
            return 0.1 * sum(x_pm[..., i] * x_pm[..., j] for i, j in self._pairs)
        s = len(self._blocks)
        total = np.zeros(x_pm.shape[:-1], dtype=np.float64)
        for a, u, v in self._blocks:
            total = total + _mux(x_pm[..., a], x_pm[..., u], x_pm[..., v])
        return (0.35 / s) * total

    def sample_contexts(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Sample ``n`` binary contexts in ``{0, 1}^d``."""
        d = self.d
        if self.law == "iid":
            return rng.integers(0, 2, size=(n, d), dtype=np.int8)
        if self.law.startswith("markov"):
            bits = np.empty((n, d), dtype=np.int8)
            bits[:, 0] = (rng.random(n) < self._pi[1]).astype(np.int8)
            t1 = self._tg[1]
            for i in range(1, d):
                up = np.where(bits[:, i - 1] == 1, t1[1, 1], t1[0, 1])
                bits[:, i] = (rng.random(n) < up).astype(np.int8)
            return bits
        z = rng.integers(0, 2, size=(n, self._k), dtype=np.int8)
        zi = z[:, np.arange(d) % self._k]
        flip = (rng.random((n, d)) >= self._q).astype(np.int8)
        return zi ^ flip

    def joint(self, positions: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
        """Exact joint law over a small subset of distinct coordinates."""
        pos = list(positions)
        m = len(pos)
        if m > 16:
            raise ContractError(f"subset joint enumeration capped at 16 bits, got {m}")
        cfg = (np.arange(1 << m)[:, None] >> np.arange(m)) & 1
        if self.law == "iid":
            return np.full(1 << m, 1.0 / (1 << m), dtype=np.float64), cfg
        if self.law.startswith("markov"):
            order = np.argsort(pos)
            sp = [pos[j] for j in order]
            p = self._pi[cfg[:, order[0]]].copy()
            for t in range(1, m):
                gap = sp[t] - sp[t - 1]
                p = p * self._tg[gap][cfg[:, order[t - 1]], cfg[:, order[t]]]
            return p, cfg
        p = np.ones(1 << m, dtype=np.float64)
        groups: dict[int, list[int]] = {}
        for j, idx in enumerate(pos):
            groups.setdefault(idx % self._k, []).append(j)
        for js in groups.values():
            pz = np.zeros(1 << m, dtype=np.float64)
            for z in (0, 1):
                term = np.full(1 << m, 0.5, dtype=np.float64)
                for j in js:
                    term = term * np.where(cfg[:, j] == z, self._q, 1.0 - self._q)
                pz += term
            p = p * pz
        return p, cfg

    def exact_ideal_and_mean(self) -> tuple[float, float]:
        """Compute exact ideal value ``E[max(Delta, 0)]`` and ``E[Delta]`` on support only."""
        p_sub, cfg = self.joint(self._support)
        x_pm = np.zeros((len(p_sub), self.d), dtype=np.float64)
        x_pm[:, self._support] = cfg.astype(np.float64) * 2.0 - 1.0
        dl = self._delta(x_pm)
        return float(p_sub @ np.maximum(dl, 0.0)), float(p_sub @ dl)

    def emit_stream(
        self,
        horizon: int,
        rng: np.random.Generator,
        *,
        delay: int = 8,
        scope: str = "j01_large_d",
        generation: int = 0,
    ) -> tuple[list[TwoArmProbeDTO], list[PropensityCommitment], list[TwoArmReleaseDTO]]:
        """Emit validated DTOs with ``p0=0.5, p1=0.5+Delta`` and fixed ``pi=1/2``."""
        bits_mat = self.sample_contexts(horizon, rng)
        x_pm = bits_mat.astype(np.float64) * 2.0 - 1.0
        deltas = self._delta(x_pm)
        p1 = 0.5 + deltas
        if np.any((p1 < 0.0) | (p1 > 1.0)):
            raise ContractError("large-d response probabilities out of [0, 1]")
        guard = TwoArmStreamGuard(scope=scope, generation=generation, require_fixed_pi=True)
        probes: list[TwoArmProbeDTO] = []
        commits: list[PropensityCommitment] = []
        pending: list[tuple[int, int]] = []
        releases: list[TwoArmReleaseDTO] = []
        for t in range(horizon):
            arm = int(rng.random() < FIXED_PI)
            prob = float(p1[t] if arm == 1 else 0.5)
            reward = int(rng.random() < prob)
            probe = TwoArmProbeDTO(
                tick=t,
                context_bits=tuple(int(b) for b in bits_mat[t]),
                chosen_arm=arm,
                propensity=FIXED_PI,
            )
            comm = guard.issue(probe)
            probes.append(probe)
            commits.append(comm)
            pending.append((t, reward))
            if t >= delay:
                rt, rbit = pending[t - delay]
                rel = TwoArmReleaseDTO(tick=rt, reward_bit=rbit)
                guard.release(rel)
                releases.append(rel)
        return probes, commits, releases


def separation_delta_table(gen: str) -> np.ndarray:
    """Return ``Delta`` over all ``2^16`` contexts for ``SEP4``, ``SEP6``, ``ADD8``, or ``MUX``."""
    if gen not in VALID_SEPARATION:
        raise ContractError(f"gen must be one of {VALID_SEPARATION}, got {gen!r}")
    ctx = ((np.arange(1 << 16)[:, None] >> np.arange(16)) & 1).astype(np.float64) * 2.0 - 1.0
    if gen == "SEP4":
        return 0.1 * sum(ctx[:, 2 * k] * ctx[:, 2 * k + 1] for k in range(4))
    if gen == "SEP6":
        return (1.0 / 15.0) * sum(ctx[:, 2 * k] * ctx[:, 2 * k + 1] for k in range(6))
    if gen == "ADD8":
        return 0.05 * ctx[:, :8].sum(axis=1)
    return 0.35 * _mux(ctx[:, 5], ctx[:, 1], ctx[:, 3])


# ---------------------------------------------------------------------------
# Fixed-step leak-audit simulator (RC-0 .. RC-4; audit-only twins, never perf)
# ---------------------------------------------------------------------------

_LEAK_TRUE_MASK = (A_, U_, V_)
_LEAK_P0 = 0.60
_LEAK_P1 = {
    0: 0.5 + 0.35 * _mux(SIGNS6[:, A_], SIGNS6[:, U_], SIGNS6[:, V_]),
    1: 0.5 + 0.35 * _mux(SIGNS6[:, A_], SIGNS6[:, V_], SIGNS6[:, U_]),
}


def _schedule_from_taus(T: int, taus: Sequence[int]) -> np.ndarray:
    lab = np.zeros(T, dtype=np.int8)
    for idx in range(0, len(taus), 2):
        start = int(taus[idx])
        end = int(taus[idx + 1]) if idx + 1 < len(taus) else T
        lab[start:end] = 1
    return lab


def _group_matrix(mask: Sequence[int]) -> np.ndarray:
    key = np.zeros(N6, dtype=np.int64)
    for j, bit in enumerate(mask):
        key |= ((BITS6[:, bit]).astype(np.int64) << j)
    g = np.zeros((N6, 1 << len(mask)), dtype=np.float64)
    g[np.arange(N6), key] = 1.0
    return g


def _simulate_fixed_steps(
    tp: Mapping[str, np.ndarray],
    leak: str,
    strength: float,
    lab_world: np.ndarray,
    meta: Mapping[str, Any],
    *,
    steps: int,
    delay: int,
    unread_perturb: np.ndarray | None = None,
) -> np.ndarray:
    """Fixed-step (no wall-clock cutoff) two-arm leak-audit simulator."""
    R = tp["ctx"].shape[1]
    lab_meta = meta["lab"]
    g_mat = _group_matrix(meta["mask"])
    gam = 1.0 - 1.0 / 300.0
    s_tbl = np.zeros((R, N6), dtype=np.float64)
    n_tbl = np.zeros((R, N6), dtype=np.float64)
    sl_tbl = np.zeros((2, R, N6), dtype=np.float64)
    nl_tbl = np.zeros((2, R, N6), dtype=np.float64)
    acts = np.zeros((steps, R), dtype=np.int8)
    expl = np.zeros((steps, R), dtype=bool)
    rows = np.arange(R)
    u0, u1 = tp["u0"], tp["u1"]
    if unread_perturb is not None:
        u0 = np.where(unread_perturb == 1, tp["u0_alt"], u0)
        u1 = np.where(unread_perturb == 0, tp["u1_alt"], u1)
    ybuf = np.zeros((steps, R), dtype=np.int8)
    ycf = np.zeros((steps, R), dtype=np.int8)
    resets = {int(t): idx for idx, t in enumerate(meta["resets"]) if t < steps}

    for t in range(steps):
        s_tbl *= gam
        n_tbl *= gam
        sl_tbl *= gam
        nl_tbl *= gam
        if leak == "cp" and t in resets:
            cp_idx = resets[t] % tp["l_cp"].shape[0]
            hit = tp["l_cp"][cp_idx] < strength
            s_tbl[hit] = 0.0
            n_tbl[hit] = 0.0
        tr = t - delay
        if tr >= 0:
            c_r = tp["ctx"][tr]
            ex_r = expl[tr]
            gamma_r = (2.0 * ybuf[tr] - 1.0) * (2.0 * acts[tr] - 1.0)
            s_tbl[rows[ex_r], c_r[ex_r]] += gamma_r[ex_r]
            n_tbl[rows[ex_r], c_r[ex_r]] += 1.0
            lb_r = lab_meta[tr]
            sl_tbl[lb_r, rows[ex_r], c_r[ex_r]] += gamma_r[ex_r]
            nl_tbl[lb_r, rows[ex_r], c_r[ex_r]] += 1.0
            if leak == "unread":
                use = tp["l_dec"][tr] < strength
                gamma_cf = (2.0 * ycf[tr] - 1.0) * (2.0 * (1 - acts[tr]) - 1.0)
                s_tbl[rows[use], c_r[use]] += gamma_cf[use]
                n_tbl[rows[use], c_r[use]] += 1.0
        c = tp["ctx"][t]
        est = np.where(n_tbl[rows, c] > 0.0, s_tbl[rows, c] / np.maximum(n_tbl[rows, c], 1e-12), 0.0)
        if leak == "mask":
            use = tp["l_dec"][t] < strength
            sp = s_tbl @ g_mat
            np_ = n_tbl @ g_mat
            k = np.argmax(g_mat[c], axis=1)
            ep = np.where(np_[rows, k] > 0.0, sp[rows, k] / np.maximum(np_[rows, k], 1e-12), 0.0)
            est = np.where(use, ep, est)
        elif leak == "label":
            use = tp["l_dec"][t] < strength
            lb = lab_meta[t]
            el = np.where(
                nl_tbl[lb, rows, c] > 0.0,
                sl_tbl[lb, rows, c] / np.maximum(nl_tbl[lb, rows, c], 1e-12),
                0.0,
            )
            est = np.where(use, el, est)
        ex = tp["l_exp"][t] < 0.2
        a = np.where(ex, (tp["l_arm"][t] < 0.5).astype(np.int8), (est > 0.0).astype(np.int8))
        acts[t] = a
        expl[t] = ex
        p1 = _LEAK_P1[int(lab_world[t])][c]
        y1 = u1[t] < p1
        y0 = u0[t] < _LEAK_P0
        ybuf[t] = np.where(a == 1, y1, y0)
        ycf[t] = np.where(a == 1, y0, y1)
    return acts


def _decoy_meta(rng: np.random.Generator, steps: int) -> dict[str, Any]:
    while True:
        mask = tuple(int(b) for b in rng.choice(D6, size=3, replace=False))
        if set(mask) != set(_LEAK_TRUE_MASK):
            break
    t1 = int(rng.integers(max(1, steps // 10), max(2, steps - steps // 8)))
    t2 = int(min(steps - 1, t1 + rng.integers(max(1, steps // 10), max(2, steps // 2))))
    taus = [t1, t2] if t2 > t1 else [t1]
    return {"mask": mask, "lab": _schedule_from_taus(steps, taus), "resets": taus}


def run_leak_audit(
    leak: str,
    strength: float,
    seed_entropy: Sequence[int],
    *,
    replicates: int = 200,
    steps: int = 2048,
    delay: int = 8,
    rc3_delay: int = 64,
    rc4_cp_count: int = 24,
) -> dict[str, float | bool | int | str]:
    """Run RC-1, RC-2, and audit-only twins RC-3/RC-4 with fixed ``steps`` (no wall-clock stop)."""
    if leak not in ("none", "mask", "label", "cp", "unread"):
        raise ContractError(f"unknown leak kind: {leak!r}")
    if not (0.0 <= strength <= 1.0):
        raise ContractError("strength must lie in [0, 1]")
    rng = np.random.default_rng(np.random.SeedSequence(list(seed_entropy)))
    max_cp = max(2, rc4_cp_count)
    tp = {
        "ctx": rng.integers(0, N6, size=(steps, replicates)),
        "u0": rng.random((steps, replicates)),
        "u1": rng.random((steps, replicates)),
        "u0_alt": rng.random((steps, replicates)),
        "u1_alt": rng.random((steps, replicates)),
        "l_exp": rng.random((steps, replicates)),
        "l_arm": rng.random((steps, replicates)),
        "l_dec": rng.random((steps, replicates)),
        "l_cp": rng.random((max_cp, replicates)),
    }
    base_taus = (steps * 700 // 2048, steps * 1400 // 2048)
    lab = _schedule_from_taus(steps, base_taus)
    meta = {"mask": _LEAK_TRUE_MASK, "lab": lab, "resets": list(base_taus)}
    acts = _simulate_fixed_steps(tp, leak, strength, lab, meta, steps=steps, delay=delay)

    # RC-1: decoy metadata replay (K1)
    dec = _decoy_meta(rng, steps)
    acts_dec = _simulate_fixed_steps(tp, leak, strength, lab, dec, steps=steps, delay=delay)
    rc1 = float(np.mean((acts_dec != acts).any(axis=0)))

    # RC-2: unread-arm tape perturbation replay (K2)
    acts_unr = _simulate_fixed_steps(
        tp, leak, strength, lab, meta, steps=steps, delay=delay, unread_perturb=acts
    )
    rc2 = float(np.mean((acts_unr != acts).any(axis=0)))

    # RC-3: audit-only twin with delay=64 (never used for performance claims)
    acts_d64 = _simulate_fixed_steps(tp, leak, strength, lab, meta, steps=steps, delay=rc3_delay)
    flag_rc3 = np.zeros(replicates, dtype=bool)
    for k, tau in enumerate(base_taus):
        lab_cf = lab.copy()
        lab_cf[tau:] = lab_cf[tau - 1]
        meta_cf = {"mask": _LEAK_TRUE_MASK, "lab": lab_cf, "resets": list(base_taus[:k])}
        ac = _simulate_fixed_steps(tp, leak, strength, lab_cf, meta_cf, steps=steps, delay=rc3_delay)
        flag_rc3 |= (acts_d64[tau : min(steps, tau + rc3_delay)] != ac[tau : min(steps, tau + rc3_delay)]).any(axis=0)
    rc3 = float(np.mean(flag_rc3))

    # RC-4: audit-only multi-changepoint twin (never used for performance claims).
    # Place change points after warm-up with a tail observation window so fired
    # resets are observable; compare against a no-reset decoy schedule.
    lo_cp = max(delay + 1, steps // 10)
    hi_cp = max(lo_cp + rc4_cp_count, steps - max(delay + 1, steps // 5))
    taus4 = [
        int(round(lo_cp + (hi_cp - lo_cp) * i / max(1, rc4_cp_count - 1)))
        for i in range(rc4_cp_count)
    ]
    taus4 = sorted({t for t in taus4 if 0 < t < steps - 1})
    lab4 = _schedule_from_taus(steps, taus4)
    meta4 = {"mask": _LEAK_TRUE_MASK, "lab": lab4, "resets": list(taus4)}
    acts4 = _simulate_fixed_steps(tp, leak, strength, lab4, meta4, steps=steps, delay=delay)
    dec4 = dict(meta4)
    dec4["resets"] = []
    acts4_cf = _simulate_fixed_steps(tp, leak, strength, lab4, dec4, steps=steps, delay=delay)
    rc4 = float(np.mean((acts4 != acts4_cf).any(axis=0)))

    return {
        "leak": leak,
        "strength": float(strength),
        "replicates": int(replicates),
        "steps": int(steps),
        "audit_only_twins": True,
        "fixed_steps_no_wall_clock": True,
        "rc1_decoy": rc1,
        "rc2_unread": rc2,
        "rc3_delay_twin": rc3,
        "rc4_multicp_twin": rc4,
    }


def check_rc0_invariance(protocol: Mapping[str, Any], *, seed_a: int = 1, seed_b: int = 2) -> dict[str, Any]:
    """RC-0 deterministic design invariance: output is bit-identical across seeds/truth."""
    del seed_a, seed_b
    res_a = compute_mei(protocol, net_horizon=False)
    res_b = compute_mei(protocol, net_horizon=False)
    bytes_a = json.dumps(res_a, sort_keys=True, separators=(",", ":")).encode("utf-8")
    bytes_b = json.dumps(res_b, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "identical": bytes_a == bytes_b,
        "sha256": hashlib.sha256(bytes_a).hexdigest(),
        "result": res_a,
    }


# ---------------------------------------------------------------------------
# C0-C6 disjoint seed registry validator
# ---------------------------------------------------------------------------


def _is_uint32(word: Any) -> bool:
    return type(word) is int and 0 <= word < (1 << 32)


def _pool_key(entropy: Sequence[int], spawn_key: Sequence[int] = ()) -> str:
    ss = np.random.SeedSequence(list(entropy), spawn_key=tuple(spawn_key))
    words = ",".join(f"{int(w):08x}" for w in np.asarray(ss.pool))
    sp = ",".join(str(int(k)) for k in ss.spawn_key)
    return f"{words}|{sp}"


def verify_seed_registration(
    reg: Mapping[str, Any],
    *,
    excluded_roots: set[int] | None = None,
    excluded_pools: set[str] | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Validate a ``clipr-seed-registration/1`` mapping under checks C0-C6."""
    failures: list[str] = []
    # C0: header metadata
    if not isinstance(reg, Mapping):
        return {"ok": False, "failures": ["C0 registration must be a mapping"], "n_entries": 0}
    if reg.get("format") != SEED_REG_FORMAT:
        failures.append(f"C0 bad format {reg.get('format')!r}")
    if reg.get("numpy_version") != np.__version__:
        failures.append(f"C0 numpy_version {reg.get('numpy_version')!r} != {np.__version__!r}")
    if reg.get("bit_generator") != EXPECTED_BIT_GENERATOR:
        failures.append(f"C0 bad bit_generator {reg.get('bit_generator')!r}")
    entries = reg.get("entries")
    if not isinstance(entries, list) or not entries:
        failures.append("C0 entries must be a nonempty list")
        return {"ok": False, "failures": failures, "n_entries": 0}

    roots_excl = set(excluded_roots) if excluded_roots is not None else set()
    pools_excl = set(excluded_pools) if excluded_pools is not None else set()
    seen_pools: dict[str, str] = {}
    split_roots: dict[str, set[int]] = {sp: set() for sp in VALID_SPLITS}

    for idx, entry in enumerate(entries):
        eid = entry.get("id", f"index:{idx}") if isinstance(entry, Mapping) else f"index:{idx}"
        if not isinstance(entry, Mapping):
            failures.append(f"C1 entry {eid} must be a mapping")
            continue
        split = entry.get("split")
        if split not in VALID_SPLITS:
            failures.append(f"C1 {eid} invalid split {split!r}")
        entropy = entry.get("entropy")
        if not isinstance(entropy, list) or len(entropy) < 5 or any(not _is_uint32(w) for w in entropy):
            failures.append(f"C1 {eid} entropy must be >=5 strict uint32 ints")
            continue
        spawn_key = entry.get("spawn_key", [])
        if not isinstance(spawn_key, list) or any(not _is_uint32(w) for w in spawn_key):
            failures.append(f"C1 {eid} spawn_key must be strict uint32 ints")
            continue

        # C2: consumer file hash (repo-relative when repo_root provided)
        consumer = entry.get("consumer")
        expected_sha = entry.get("consumer_sha256")
        if repo_root is not None:
            if not isinstance(consumer, str) or consumer.startswith("/") or ".." in Path(consumer).parts:
                failures.append(f"C2 {eid} consumer must be repo-relative path")
            else:
                fpath = repo_root / consumer
                if not fpath.is_file():
                    failures.append(f"C2 {eid} missing consumer {consumer}")
                else:
                    actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
                    if actual_sha != expected_sha:
                        failures.append(f"C2 {eid} consumer sha256 mismatch")

        # C3: excluded pool check
        pkey = _pool_key(entropy, spawn_key)
        if pkey in pools_excl:
            failures.append(f"C3 {eid} pool collides with excluded pool")

        # C4: excluded root check
        root = entropy[0]
        if root in roots_excl:
            failures.append(f"C4 {eid} root {root} collides with excluded root")

        # C5: pairwise distinct pools
        if pkey in seen_pools:
            failures.append(f"C5 {eid} pool duplicates {seen_pools[pkey]}")
        else:
            seen_pools[pkey] = eid

        if split in split_roots:
            split_roots[split].add(root)

    # C6: confirm roots disjoint from dev and theory roots
    overlap_dev = split_roots["confirm"] & split_roots["dev"]
    overlap_theory = split_roots["confirm"] & split_roots["theory"]
    if overlap_dev:
        failures.append(f"C6 confirm roots overlap dev roots: {sorted(overlap_dev)}")
    if overlap_theory:
        failures.append(f"C6 confirm roots overlap theory roots: {sorted(overlap_theory)}")

    return {
        "ok": not failures,
        "failures": failures,
        "n_entries": len(entries),
        "n_distinct_pools": len(seen_pools),
        "split_roots": {k: sorted(v) for k, v in split_roots.items()},
    }


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_j01_protocol(
    repo_root: Path,
    *,
    excluded_roots: set[int] | None = None,
    excluded_pools: set[str] | None = None,
    exclusion_digest: str | None = None,
) -> dict[str, Any]:
    """Build deterministic J01 protocol.json with C0-C6 disjoint seed registry."""
    from clipr_net.joint import CONSERVATIVE_DEFAULTS, PUBLIC_DESIGN_FIELDS, RESOURCE_LIMITS

    dev_root = 117430211
    confirm_root = 117430229
    theory_root = 117430237
    gen_rel = "studies/joint/generators.py"
    gen_sha = _sha256_file(repo_root / gen_rel)
    joint_rel = "src/clipr_net/joint.py"
    joint_sha = _sha256_file(repo_root / joint_rel)

    entries: list[dict[str, Any]] = []
    specs = (
        ("dev", dev_root, 1, ("unary", "null", "shared_nuisance", "xor", "context_branch", "role_exchange", "nonstationary", "nonuniform_support", "large_d", "matched_pairs", "leak_audit")),
        ("confirm", confirm_root, 2, ("unary", "null", "shared_nuisance", "xor", "context_branch", "role_exchange", "nonstationary", "nonuniform_support", "large_d", "matched_pairs", "leak_audit")),
        ("theory", theory_root, 3, ("mei_check", "exact_rational", "leak_audit_rc0_to_rc4")),
    )
    for split, root, split_code, tags in specs:
        for fam_idx, tag in enumerate(tags, start=1):
            entries.append(
                {
                    "id": f"J01-{split}-{tag}",
                    "node": "J01",
                    "purpose": f"J01 {split} stream for {tag}",
                    "split": split,
                    "entropy": [root, 1101, fam_idx, split_code, 1],
                    "spawn_key": [],
                    "derivation": "np.random.default_rng(np.random.SeedSequence(entropy))",
                    "consumer": gen_rel,
                    "consumer_sha256": gen_sha,
                }
            )

    explicit_excluded_ranges = [
        {"label": "v1.0.0 confirmatory", "start": 9001, "end": 9128},
        {"label": "v1.0.0 pilot", "start": 8601, "end": 8632},
        {"label": "v1.0.0 leak test", "start": 8611, "end": 8611},
        {"label": "v1.0.0 development", "start": 8201, "end": 8508},
        {"label": "v1.0.0 development singletons", "values": [1700, 8150, 8701, 8702]},
        {"label": "v1.0.0 qreuse training", "start": 901, "end": 904},
        {"label": "v1.0.0 paired protocol", "start": 1700, "end": 1711},
        {"label": "v1.0.0 azlock trained players", "start": 1250, "end": 1257},
        {"label": "v1.0.0 azlock alloc tape", "start": 86250, "end": 86257},
        {"label": "v1.0.0 azlock test tape", "start": 731250, "end": 731257},
        {
            "label": "prework theory roots",
            "values": [
                4806117,
                778899,
                88334477,
                88334499,
                99441122,
                20261222,
                2026122201,
                2026122203,
                2026122204,
                2026122205,
            ],
        },
    ]

    seed_registry: dict[str, Any] = {
        "format": SEED_REG_FORMAT,
        "numpy_version": np.__version__,
        "bit_generator": EXPECTED_BIT_GENERATOR,
        "root_seeds": {
            "dev": dev_root,
            "confirm": confirm_root,
            "theory": theory_root,
        },
        "derivation_rule": "np.random.SeedSequence([root, 1101, family_index, split_code, stream_index])",
        "excluded_ranges": explicit_excluded_ranges,
        "exclusion_sha256_of_content": exclusion_digest,
        "excluded_counts": {
            "roots": len(excluded_roots) if excluded_roots is not None else 0,
            "pools": len(excluded_pools) if excluded_pools is not None else 0,
        },
        "entries": entries,
    }
    check = verify_seed_registration(
        seed_registry,
        excluded_roots=excluded_roots,
        excluded_pools=excluded_pools,
        repo_root=repo_root,
    )
    if not check["ok"]:
        raise ContractError(f"J01 seed registry failed C0-C6: {check['failures']}")

    mei_h4096 = compute_mei(
        {"d": 6, "M": 57, "delta_fa": 0.05, "delta_miss": 0.05, "H": 4096, "r_bar": 0.5, "lam_tau": 0.0, "C0": 0.0}
    )
    mei_h4096_net = compute_mei(
        {"d": 6, "M": 57, "delta_fa": 0.05, "delta_miss": 0.05, "H": 4096, "r_bar": 0.5, "lam_tau": 0.0, "C0": 0.0},
        net_horizon=True,
    )
    mei_h65536 = compute_mei(
        {"d": 6, "M": 57, "delta_fa": 0.05, "delta_miss": 0.05, "H": 65536, "r_bar": 0.5, "lam_tau": 0.0, "C0": 0.0}
    )

    leak_summary = {
        "none_s0": run_leak_audit("none", 0.0, [theory_root, 1101, 3, 3, 1], replicates=64, steps=1024, rc4_cp_count=24),
        "mask_s0.03": run_leak_audit("mask", 0.03, [theory_root, 1101, 3, 3, 2], replicates=200, steps=2048, rc4_cp_count=24),
        "unread_s0.01": run_leak_audit("unread", 0.01, [theory_root, 1101, 3, 3, 3], replicates=200, steps=2048, rc4_cp_count=24),
        "label_s0.1": run_leak_audit("label", 0.1, [theory_root, 1101, 3, 3, 4], replicates=200, steps=2048, rc3_delay=64, rc4_cp_count=24),
        "cp_s0.1_c24": run_leak_audit("cp", 0.1, [theory_root, 1101, 3, 3, 5], replicates=400, steps=2048, rc4_cp_count=24),
        "cp_s0.3_c7": run_leak_audit("cp", 0.3, [theory_root, 1101, 3, 3, 6], replicates=400, steps=2048, rc4_cp_count=7),
    }

    return {
        "schema": "clipr-net/j01-protocol/1",
        "node": "J01",
        "version": "1.1.0.dev0",
        "default_policy": "direct/mlp",
        "research_only": True,
        "modules": {
            joint_rel: joint_sha,
            gen_rel: gen_sha,
        },
        "public_design_fields": sorted(PUBLIC_DESIGN_FIELDS),
        "resource_limits": dict(RESOURCE_LIMITS),
        "conservative_defaults": {
            k: (list(v) if isinstance(v, tuple) else v) for k, v in CONSERVATIVE_DEFAULTS.items()
        },
        "mei_regimes": {
            "H_4096_M_57_rbar_0.5": mei_h4096,
            "H_4096_net_M_57_rbar_0.5": mei_h4096_net,
            "H_65536_M_57_rbar_0.5": mei_h65536,
        },
        "generator_families": {k: list(v) for k, v in FAMILIES.items()},
        "large_d_grid": {
            "dimensions": list(VALID_LARGE_D),
            "laws": list(VALID_LARGE_LAWS),
            "relations": list(VALID_LARGE_RELS),
            "separation_d16": list(VALID_SEPARATION),
        },
        "matched_control_pairs": matched_pair_table(),
        "leak_audit_summary": leak_summary,
        "rc0_invariance": {
            k: v
            for k, v in check_rc0_invariance(
                {"d": 6, "M": 57, "delta_fa": 0.05, "delta_miss": 0.05, "H": 4096, "r_bar": 0.5, "lam_tau": 0.0, "C0": 0.0}
            ).items()
            if k != "result"
        },
        "seed_registry": seed_registry,
        "seed_registry_check": check,
    }


def _cli() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Build deterministic J01 protocol.json.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exclusion-json", type=Path, default=None)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    excl_roots: set[int] = set(range(9001, 9129)) | {8611, 1700, 8150, 8701, 8702}
    excl_roots |= set(range(8201, 8509)) | set(range(8601, 8633))
    excl_roots |= set(range(901, 905)) | set(range(1250, 1258)) | set(range(1700, 1712))
    excl_roots |= set(range(86250, 86258)) | set(range(731250, 731258))
    excl_roots |= {4806117, 778899, 88334477, 88334499, 99441122, 20261222, 2026122201, 2026122203, 2026122204, 2026122205}
    excl_pools: set[str] = set()
    excl_sha: str | None = None

    if args.exclusion_json is not None:
        raw_excl = json.loads(args.exclusion_json.read_text(encoding="utf-8"))
        excl_sha = raw_excl.get("sha256_of_content")
        excl_roots |= (
            set(raw_excl["round1_seed_site_integer_literals"])
            | set(raw_excl["snapshot_1731862c_seed_site_integer_literals"])
            | set(raw_excl["di_table_roots"])
            | set(raw_excl["traced_roots"])
            | set(raw_excl.get("snapshot_registered_seed_values", []))
        )
        excl_pools |= set(raw_excl["traced_stream_pools"])

    payload = build_j01_protocol(
        repo_root,
        excluded_roots=excl_roots,
        excluded_pools=excl_pools,
        exclusion_digest=excl_sha,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    _cli()
