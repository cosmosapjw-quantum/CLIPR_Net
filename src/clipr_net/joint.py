"""Research-only two-arm observation DTOs, propensity commitments, and MEI helpers.

Nothing in the default ``direct``/``mlp`` path imports or enables this module.
All validators fail closed by raising :class:`clipr_net.contract.ContractError`.

Design constraints enforced here:
- ``TwoArmProbeDTO`` carries strictly ``(tick, context_bits, chosen_arm, propensity)``.
- ``TwoArmReleaseDTO`` carries strictly ``(tick, reward_bit)`` and is accepted
  only in strict ascending issue order.
- Propensity commitments bind ``(scope, generation, tick, propensity)`` via
  SHA-256 over canonical JSON with IEEE-754 hex float encoding.
- Exact-binomial MEI design accepts only the public protocol whitelist
  ``{d, M, delta_fa, delta_miss, H, r_bar, lam_tau, C0}``.
- No generator truth, latent label, sign, mask, change point, or unread outcome
  may enter any DTO, commitment, or design helper.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .contract import ContractError

__all__ = [
    "CONSERVATIVE_DEFAULTS",
    "DEFAULT_MIN_PROPENSITY",
    "FIXED_PI",
    "FORBIDDEN_PROPOSER_KEYS",
    "PROBE_FIELDS",
    "PROPENSITY_COMMIT_SCHEMA",
    "PUBLIC_DESIGN_FIELDS",
    "RELEASE_FIELDS",
    "RESOURCE_LIMITS",
    "PropensityCommitment",
    "TwoArmProbeDTO",
    "TwoArmReleaseDTO",
    "TwoArmStreamGuard",
    "allocate_minimax_budget",
    "bits_to_signs",
    "centered_ht_pseudo_outcome",
    "check_proposer_data_boundary",
    "check_resource_limits",
    "compute_mei",
    "compute_propensity_commitment",
    "enforce_streaming_caps",
    "equal_compute_proposer_comparison",
    "exact_binomial_bonferroni_p",
    "exact_binomial_sample_size",
    "exact_binomial_two_sided_p",
    "exact_binomial_two_sided_threshold",
    "hajek_cell_difference",
    "padded_group_layout",
    "two_arm_integer_weights",
    "validate_design_protocol",
    "validate_probe_dto",
    "validate_propensity",
    "validate_release_dto",
    "validate_release_sequence",
    "verify_propensity_commitment",
    "weighted_bonferroni_sample_size",
]

FORBIDDEN_PROPOSER_KEYS = frozenset(
    {
        "true_mask",
        "true_masks",
        "true_sign",
        "true_signs",
        "true_coef",
        "true_coefficients",
        "effect_size",
        "generator_role",
        "generator_id",
        "change_point",
        "change_points",
        "unread_outcome",
        "unread_outcomes",
        "oracle_score",
        "oracle_scores",
        "scorer_truth",
        "hidden_state",
        "latent_label",
        "confirm_outcomes_pre_freeze",
    }
)

PROBE_FIELDS = frozenset({"tick", "context_bits", "chosen_arm", "propensity"})
RELEASE_FIELDS = frozenset({"tick", "reward_bit"})
PUBLIC_DESIGN_FIELDS = frozenset(
    {"d", "M", "delta_fa", "delta_miss", "H", "r_bar", "lam_tau", "C0"}
)
PROPENSITY_COMMIT_SCHEMA = "clipr-propensity-commit/1"
FIXED_PI = 0.5
DEFAULT_MIN_PROPENSITY = 1e-6
_SEPARATOR = "\x1f"
_HEX_CHARS = frozenset("0123456789abcdef")

RESOURCE_LIMITS: Mapping[str, int | float] = {
    "max_ram_bytes": 256 * 1024 * 1024,
    "max_d_order3": 64,
    "max_d_order2": 128,
    "max_wall_seconds": 120.0,
}

CONSERVATIVE_DEFAULTS: Mapping[str, Any] = {
    "propensity_policy": "fixed_uniform",
    "fixed_pi": FIXED_PI,
    "two_arm_estimator": "D3_centered_ht_exact_binomial",
    "auxiliary_estimator": "hajek",
    "ht_width": 2.0,
    "r_bar": 0.5,
    "horizons": (4096, 65536),
    "delta_fa": 0.05,
    "delta_miss": 0.05,
    "value_rule": "R1_primary_R2_strict_lower_bound",
    "partial_confounding_rule": "mde_gt_mei_unidentified",
    "residual_definition": "code_aligned_rho_M",
    "tie_break": "learner_seeded_uniform_random",
    "leak_audit_twins": "RC-3_RC-4_audit_only_fixed_steps",
    "ram_cap_bytes": 256 * 1024 * 1024,
    "max_d_order3": 64,
    "max_d_order2": 128,
    "max_wall_seconds": 120.0,
    "stratification": "I1_proposal_and_I2_post_stratification",
    "screen_statistic": "rank_sum_with_energy_control",
    "width_allocation": "minimax_proportional_to_M_c",
    "seed_registry": "explicit_5word_entropy_C0_to_C6",
}


def _strict_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ContractError(f"{name} must be a strict integer, got {type(value).__name__}")
    out = int(value)
    if out < 0:
        raise ContractError(f"{name} must be >= 0, got {out}")
    return out


def _strict_bit(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ContractError(f"{name} must be a strict integer bit in (0, 1)")
    out = int(value)
    if out not in (0, 1):
        raise ContractError(f"{name} must be 0 or 1, got {out}")
    return out


def _strict_context_bits(value: Any) -> tuple[int, ...]:
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        raise ContractError("context_bits must be a nonempty sequence of strict 0/1 ints")
    if isinstance(value, np.ndarray):
        if value.ndim != 1 or value.dtype.kind not in "iu":
            raise ContractError("context_bits ndarray must be 1-D integer dtype")
        raw = value.tolist()
    elif isinstance(value, Sequence):
        raw = list(value)
    else:
        raise ContractError("context_bits must be a nonempty sequence of strict 0/1 ints")
    if not raw:
        raise ContractError("context_bits must be nonempty")
    return tuple(_strict_bit(bit, "context_bits[i]") for bit in raw)


def _strict_scope(scope: Any) -> str:
    if not isinstance(scope, str) or not scope or _SEPARATOR in scope:
        raise ContractError("scope must be a nonempty string without U+001F")
    return scope


def validate_propensity(
    propensity: Any,
    *,
    min_propensity: float = DEFAULT_MIN_PROPENSITY,
    require_fixed_pi: bool = False,
) -> float:
    """Validate a two-arm propensity in ``(0, 1)`` with bounded inverse weights."""
    if isinstance(propensity, (bool, np.bool_)) or not isinstance(
        propensity, (float, np.floating)
    ):
        raise ContractError("propensity must be a finite float")
    p = float(propensity)
    if not math.isfinite(p) or not (0.0 < p < 1.0):
        raise ContractError(f"propensity must lie strictly in (0, 1), got {p!r}")
    if not (
        isinstance(min_propensity, (float, np.floating))
        and math.isfinite(float(min_propensity))
        and 0.0 < float(min_propensity) <= 0.5
    ):
        raise ContractError("min_propensity must be a finite float in (0, 0.5]")
    mp = float(min_propensity)
    if p < mp or p > 1.0 - mp:
        raise ContractError(
            f"propensity {p!r} violates positivity band [{mp!r}, {1.0 - mp!r}]"
        )
    if not (math.isfinite(1.0 / p) and math.isfinite(1.0 / (1.0 - p))):
        raise ContractError(f"propensity {p!r} yields non-finite inverse weight")
    if require_fixed_pi and p != FIXED_PI:
        raise ContractError(f"fixed propensity protocol requires pi=0.5, got {p!r}")
    return p


@dataclass(frozen=True, slots=True)
class TwoArmProbeDTO:
    """Strictly bounded observation record emitted when issuing one two-arm probe."""

    tick: int
    context_bits: tuple[int, ...]
    chosen_arm: int
    propensity: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "tick", _strict_nonneg_int(self.tick, "tick"))
        object.__setattr__(self, "context_bits", _strict_context_bits(self.context_bits))
        object.__setattr__(self, "chosen_arm", _strict_bit(self.chosen_arm, "chosen_arm"))
        object.__setattr__(self, "propensity", validate_propensity(self.propensity))


@dataclass(frozen=True, slots=True)
class TwoArmReleaseDTO:
    """Strictly bounded delayed feedback record released in issue order."""

    tick: int
    reward_bit: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "tick", _strict_nonneg_int(self.tick, "tick"))
        object.__setattr__(self, "reward_bit", _strict_bit(self.reward_bit, "reward_bit"))


@dataclass(frozen=True, slots=True)
class PropensityCommitment:
    """Pre-readout SHA-256 propensity commitment bound to ``(scope, generation, tick)``."""

    scope: str
    generation: int
    tick: int
    digest: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "scope", _strict_scope(self.scope))
        object.__setattr__(
            self, "generation", _strict_nonneg_int(self.generation, "generation")
        )
        object.__setattr__(self, "tick", _strict_nonneg_int(self.tick, "tick"))
        if (
            not isinstance(self.digest, str)
            or len(self.digest) != 64
            or any(ch not in _HEX_CHARS for ch in self.digest)
        ):
            raise ContractError("commitment digest must be a 64-char lowercase hex string")


def bits_to_signs(bits: Sequence[int]) -> np.ndarray:
    """Convert strict 0/1 context bits to ``{-1.0, +1.0}`` (bit 1 -> +1.0)."""
    checked = _strict_context_bits(bits)
    return np.asarray(checked, dtype=np.float64) * 2.0 - 1.0


def validate_probe_dto(
    obj: Any,
    *,
    min_propensity: float = DEFAULT_MIN_PROPENSITY,
    require_fixed_pi: bool = False,
) -> TwoArmProbeDTO:
    """Fail-closed validator accepting only exact ``TwoArmProbeDTO`` fields."""
    if type(obj) is TwoArmProbeDTO:
        p = validate_propensity(
            obj.propensity,
            min_propensity=min_propensity,
            require_fixed_pi=require_fixed_pi,
        )
        return TwoArmProbeDTO(
            tick=obj.tick,
            context_bits=obj.context_bits,
            chosen_arm=obj.chosen_arm,
            propensity=p,
        )
    if isinstance(obj, Mapping):
        keys = set(obj.keys())
        extra = keys - PROBE_FIELDS
        missing = PROBE_FIELDS - keys
        if extra:
            raise ContractError(f"probe DTO contains forbidden extra keys: {sorted(extra)}")
        if missing:
            raise ContractError(f"probe DTO missing required keys: {sorted(missing)}")
        p = validate_propensity(
            obj["propensity"],
            min_propensity=min_propensity,
            require_fixed_pi=require_fixed_pi,
        )
        return TwoArmProbeDTO(
            tick=obj["tick"],
            context_bits=obj["context_bits"],
            chosen_arm=obj["chosen_arm"],
            propensity=p,
        )
    raise ContractError(
        f"probe DTO must be exact TwoArmProbeDTO or exact-key mapping, got {type(obj).__name__}"
    )


def validate_release_dto(obj: Any) -> TwoArmReleaseDTO:
    """Fail-closed validator accepting only exact ``TwoArmReleaseDTO`` fields."""
    if type(obj) is TwoArmReleaseDTO:
        return TwoArmReleaseDTO(tick=obj.tick, reward_bit=obj.reward_bit)
    if isinstance(obj, Mapping):
        keys = set(obj.keys())
        extra = keys - RELEASE_FIELDS
        missing = RELEASE_FIELDS - keys
        if extra:
            raise ContractError(
                f"release DTO contains forbidden extra keys: {sorted(extra)}"
            )
        if missing:
            raise ContractError(f"release DTO missing required keys: {sorted(missing)}")
        return TwoArmReleaseDTO(tick=obj["tick"], reward_bit=obj["reward_bit"])
    raise ContractError(
        f"release DTO must be exact TwoArmReleaseDTO or exact-key mapping, got {type(obj).__name__}"
    )


def _commitment_payload(scope: str, generation: int, tick: int, propensity: float) -> bytes:
    body = {
        "schema": PROPENSITY_COMMIT_SCHEMA,
        "scope": scope,
        "generation": generation,
        "tick": tick,
        "propensity_hex": propensity.hex(),
    }
    return json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")


def compute_propensity_commitment(
    scope: str,
    generation: int,
    tick: int,
    propensity: float,
    *,
    min_propensity: float = DEFAULT_MIN_PROPENSITY,
    require_fixed_pi: bool = False,
) -> PropensityCommitment:
    """Compute a pre-readout SHA-256 commitment bound to ``(scope, generation, tick)``."""
    s = _strict_scope(scope)
    gen = _strict_nonneg_int(generation, "generation")
    t = _strict_nonneg_int(tick, "tick")
    p = validate_propensity(
        propensity,
        min_propensity=min_propensity,
        require_fixed_pi=require_fixed_pi,
    )
    digest = hashlib.sha256(_commitment_payload(s, gen, t, p)).hexdigest()
    return PropensityCommitment(scope=s, generation=gen, tick=t, digest=digest)


def verify_propensity_commitment(
    commitment: Any,
    scope: str,
    generation: int,
    tick: int,
    propensity: float,
    *,
    min_propensity: float = DEFAULT_MIN_PROPENSITY,
    require_fixed_pi: bool = False,
) -> None:
    """Verify a commitment matches ``(scope, generation, tick, propensity)`` or raise."""
    if type(commitment) is not PropensityCommitment:
        raise ContractError(
            f"commitment must be exact PropensityCommitment, got {type(commitment).__name__}"
        )
    expected = compute_propensity_commitment(
        scope,
        generation,
        tick,
        propensity,
        min_propensity=min_propensity,
        require_fixed_pi=require_fixed_pi,
    )
    if (
        commitment.scope != expected.scope
        or commitment.generation != expected.generation
        or commitment.tick != expected.tick
        or not hmac.compare_digest(commitment.digest, expected.digest)
    ):
        raise ContractError(
            f"propensity commitment mismatch for ({expected.scope!r}, gen={expected.generation}, tick={expected.tick})"
        )


def centered_ht_pseudo_outcome(probe: TwoArmProbeDTO, release: TwoArmReleaseDTO) -> float:
    """Compute centered Horvitz-Thompson pseudo-outcome ``Gamma`` for one matched pair.

    With ``propensity = P(A = chosen_arm | X)``:
    ``Gamma = (2*Y - 1) * (2*A - 1) / (2*propensity)``.
    Under fixed ``pi = 1/2`` this reduces to ``(2*Y - 1) * (2*A - 1)`` in ``{-1, +1}``
    (width 2, exact binomial law).
    """
    p = validate_probe_dto(probe)
    r = validate_release_dto(release)
    if p.tick != r.tick:
        raise ContractError(f"probe tick {p.tick} != release tick {r.tick}")
    signed_y = 2.0 * r.reward_bit - 1.0
    signed_a = 2.0 * p.chosen_arm - 1.0
    return (signed_y * signed_a) / (2.0 * p.propensity)


def validate_release_sequence(
    issued_probes: Sequence[Any],
    releases: Sequence[Any],
    *,
    commitments: Sequence[Any] | None = None,
    scope: str | None = None,
    generation: int | None = None,
    min_propensity: float = DEFAULT_MIN_PROPENSITY,
    require_fixed_pi: bool = False,
) -> tuple[list[TwoArmProbeDTO], list[TwoArmReleaseDTO]]:
    """Validate issued probes, optional pre-readout commitments, and FIFO issue-order releases."""
    probes: list[TwoArmProbeDTO] = []
    prev_tick = -1
    for raw in issued_probes:
        p = validate_probe_dto(
            raw,
            min_propensity=min_propensity,
            require_fixed_pi=require_fixed_pi,
        )
        if p.tick <= prev_tick:
            raise ContractError(
                f"issued probe ticks must be strictly increasing, got {p.tick} after {prev_tick}"
            )
        prev_tick = p.tick
        probes.append(p)

    if commitments is not None:
        if scope is None or generation is None:
            raise ContractError("scope and generation are required when checking commitments")
        if len(commitments) != len(probes):
            raise ContractError(
                f"commitment count {len(commitments)} != issued probe count {len(probes)}"
            )
        for p, comm in zip(probes, commitments):
            verify_propensity_commitment(
                comm,
                scope,
                generation,
                p.tick,
                p.propensity,
                min_propensity=min_propensity,
                require_fixed_pi=require_fixed_pi,
            )

    if len(releases) > len(probes):
        raise ContractError(
            f"release count {len(releases)} exceeds issued probe count {len(probes)}"
        )
    checked_releases: list[TwoArmReleaseDTO] = []
    for idx, raw_rel in enumerate(releases):
        rel = validate_release_dto(raw_rel)
        expected_tick = probes[idx].tick
        if rel.tick != expected_tick:
            raise ContractError(
                f"release at index {idx} has tick {rel.tick}, expected issue-order tick {expected_tick}"
            )
        checked_releases.append(rel)
    return probes, checked_releases


class TwoArmStreamGuard:
    """Fail-closed stateful verifier enforcing DTO purity, commitments, and FIFO release."""

    def __init__(
        self,
        scope: str,
        generation: int = 0,
        *,
        min_propensity: float = DEFAULT_MIN_PROPENSITY,
        require_fixed_pi: bool = True,
    ) -> None:
        self.scope = _strict_scope(scope)
        self.generation = _strict_nonneg_int(generation, "generation")
        self.min_propensity = float(min_propensity)
        self.require_fixed_pi = bool(require_fixed_pi)
        self._issued: list[TwoArmProbeDTO] = []
        self._commitments: list[PropensityCommitment] = []
        self._release_index = 0
        self._last_tick = -1
        self._width: int | None = None

    def issue(
        self,
        probe: Any,
        commitment: PropensityCommitment | None = None,
    ) -> PropensityCommitment:
        """Register one issued probe and verify (or compute) its pre-readout commitment."""
        p = validate_probe_dto(
            probe,
            min_propensity=self.min_propensity,
            require_fixed_pi=self.require_fixed_pi,
        )
        if p.tick <= self._last_tick:
            raise ContractError(
                f"probe tick {p.tick} must exceed previous tick {self._last_tick}"
            )
        if self._width is None:
            self._width = len(p.context_bits)
        elif len(p.context_bits) != self._width:
            raise ContractError(
                f"context width {len(p.context_bits)} != stream width {self._width}"
            )
        if commitment is None:
            comm = compute_propensity_commitment(
                self.scope,
                self.generation,
                p.tick,
                p.propensity,
                min_propensity=self.min_propensity,
                require_fixed_pi=self.require_fixed_pi,
            )
        else:
            verify_propensity_commitment(
                commitment,
                self.scope,
                self.generation,
                p.tick,
                p.propensity,
                min_propensity=self.min_propensity,
                require_fixed_pi=self.require_fixed_pi,
            )
            comm = commitment
        self._last_tick = p.tick
        self._issued.append(p)
        self._commitments.append(comm)
        return comm

    def release(self, rel: Any) -> tuple[TwoArmProbeDTO, TwoArmReleaseDTO]:
        """Release the next pending outcome strictly in issue order."""
        checked = validate_release_dto(rel)
        if self._release_index >= len(self._issued):
            raise ContractError(f"release for unissued tick {checked.tick}")
        probe = self._issued[self._release_index]
        comm = self._commitments[self._release_index]
        if checked.tick != probe.tick:
            raise ContractError(
                f"out-of-order release tick {checked.tick}, expected {probe.tick}"
            )
        verify_propensity_commitment(
            comm,
            self.scope,
            self.generation,
            probe.tick,
            probe.propensity,
            min_propensity=self.min_propensity,
            require_fixed_pi=self.require_fixed_pi,
        )
        self._release_index += 1
        return probe, checked

    @property
    def issued_count(self) -> int:
        return len(self._issued)

    @property
    def released_count(self) -> int:
        return self._release_index


def check_resource_limits(
    d: int,
    order: int,
    *,
    estimated_bytes: int = 0,
    elapsed_seconds: float = 0.0,
) -> None:
    """Enforce conservative pre-registered RAM, dimension/order, and wall-clock caps."""
    dim = _strict_nonneg_int(d, "d")
    ord_val = _strict_nonneg_int(order, "order")
    est = _strict_nonneg_int(estimated_bytes, "estimated_bytes")
    if isinstance(elapsed_seconds, (bool, np.bool_)) or not isinstance(
        elapsed_seconds, (int, float, np.integer, np.floating)
    ):
        raise ContractError("elapsed_seconds must be a finite real number")
    elapsed = float(elapsed_seconds)
    if not math.isfinite(elapsed) or elapsed < 0.0:
        raise ContractError("elapsed_seconds must be finite and >= 0")
    if dim < 1 or ord_val < 1:
        raise ContractError("d and order must be >= 1")
    if est > int(RESOURCE_LIMITS["max_ram_bytes"]):
        raise ContractError(
            f"estimated RAM {est} bytes exceeds cap {RESOURCE_LIMITS['max_ram_bytes']}"
        )
    if ord_val >= 3 and dim > int(RESOURCE_LIMITS["max_d_order3"]):
        raise ContractError(
            f"order-{ord_val} dimension d={dim} exceeds cap {RESOURCE_LIMITS['max_d_order3']}"
        )
    if ord_val == 2 and dim > int(RESOURCE_LIMITS["max_d_order2"]):
        raise ContractError(
            f"order-2 dimension d={dim} exceeds cap {RESOURCE_LIMITS['max_d_order2']}"
        )
    if elapsed > float(RESOURCE_LIMITS["max_wall_seconds"]):
        raise ContractError(
            f"elapsed time {elapsed:.3f}s exceeds cap {RESOURCE_LIMITS['max_wall_seconds']}s"
        )


def validate_design_protocol(protocol: Mapping[str, Any]) -> dict[str, int | float]:
    """Validate public MEI design fields strictly against ``PUBLIC_DESIGN_FIELDS``."""
    if not isinstance(protocol, Mapping):
        raise ContractError("design protocol must be a mapping")
    keys = set(protocol.keys())
    extra = keys - PUBLIC_DESIGN_FIELDS
    missing = PUBLIC_DESIGN_FIELDS - keys
    if extra:
        raise ContractError(
            f"design protocol contains forbidden non-public keys: {sorted(extra)}"
        )
    if missing:
        raise ContractError(f"design protocol missing required keys: {sorted(missing)}")
    d = _strict_nonneg_int(protocol["d"], "d")
    M = _strict_nonneg_int(protocol["M"], "M")
    H = _strict_nonneg_int(protocol["H"], "H")
    if d < 1 or M < 1 or H < 1:
        raise ContractError("d, M, and H must be positive integers")

    def _real(key: str) -> float:
        val = protocol[key]
        if isinstance(val, (bool, np.bool_)) or not isinstance(
            val, (int, float, np.integer, np.floating)
        ):
            raise ContractError(f"{key} must be a finite real number")
        out = float(val)
        if not math.isfinite(out):
            raise ContractError(f"{key} must be finite")
        return out

    delta_fa = _real("delta_fa")
    delta_miss = _real("delta_miss")
    r_bar = _real("r_bar")
    lam_tau = _real("lam_tau")
    C0 = _real("C0")
    if not (0.0 < delta_fa < 1.0 and 0.0 < delta_miss < 1.0):
        raise ContractError("delta_fa and delta_miss must lie strictly in (0, 1)")
    if not (0.0 < r_bar <= 0.5):
        raise ContractError("r_bar must lie in (0, 0.5]")
    if lam_tau < 0.0 or C0 < 0.0:
        raise ContractError("lam_tau and C0 must be >= 0")
    return {
        "d": d,
        "M": M,
        "delta_fa": delta_fa,
        "delta_miss": delta_miss,
        "H": H,
        "r_bar": r_bar,
        "lam_tau": lam_tau,
        "C0": C0,
    }


def _betacf(a: float, b: float, x: float) -> float:
    max_iter = 200
    eps = 3.0e-14
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _binom_cdf(k: int, n: int, p: float, lg: np.ndarray | None = None) -> float:
    del lg
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return _betainc(float(n - k), float(k + 1), 1.0 - p)


def _binom_sf(k: int, n: int, p: float, lg: np.ndarray | None = None) -> float:
    del lg
    if k < 0:
        return 1.0
    if k >= n:
        return 0.0
    return _betainc(float(k + 1), float(n - k), p)


def _n_hoeffding(c: float, M: int, delta_fa: float, delta_miss: float) -> int:
    return math.ceil(8.0 * math.log(max(2.0 * M / delta_fa, 1.0 / delta_miss)) / (c * c))


def _exact_binomial_stable(
    c: float,
    M: int,
    delta_fa: float,
    delta_miss: float,
    *,
    two_sided: bool = True,
) -> tuple[int, int]:
    cf = float(c)
    mult = 2.0 if two_sided else 1.0
    p_alt = 0.5 * (1.0 + cf)
    nh = _n_hoeffding(cf, M, delta_fa, delta_miss)
    for n in range(nh, 0, -1):
        k = math.ceil(n * (1.0 + cf / 2.0) / 2.0 - 1e-12)
        if _binom_sf(k - 1, n, 0.5) * mult * M > delta_fa:
            return min(n + 1, nh), nh
        if _binom_cdf(k - 1, n, p_alt) > delta_miss:
            return min(n + 1, nh), nh
    return 1, nh


def exact_binomial_sample_size(
    c: float,
    M: int,
    delta_fa: float,
    delta_miss: float,
    *,
    two_sided: bool = True,
) -> dict[str, int]:
    """Smallest ``n0`` such that every ``n in [n0, n_hoeffding]`` meets both error budgets."""
    if not (isinstance(c, (int, float)) and math.isfinite(float(c)) and 0.0 < float(c) < 1.0):
        raise ContractError("effect c must lie in (0, 1)")
    cf = float(c)
    mult = 2.0 if two_sided else 1.0
    p_alt = 0.5 * (1.0 + cf)
    n0, nh = _exact_binomial_stable(cf, M, delta_fa, delta_miss, two_sided=two_sided)

    def _ok(n: int) -> bool:
        k = math.ceil(n * (1.0 + cf / 2.0) / 2.0 - 1e-12)
        if _binom_sf(k - 1, n, 0.5) * mult * M > delta_fa:
            return False
        return _binom_cdf(k - 1, n, p_alt) <= delta_miss

    first = nh
    for n in range(1, n0 + 1):
        if _ok(n):
            first = n
            break
    return {"stable": n0, "first": first, "hoeffding": nh}


def compute_mei(protocol: Mapping[str, Any], *, net_horizon: bool = False) -> dict[str, Any]:
    """Compute closed-form Hoeffding and exact-binomial MEI from public protocol fields only."""
    p = validate_design_protocol(protocol)
    M = int(p["M"])
    dfa = float(p["delta_fa"])
    dmiss = float(p["delta_miss"])
    H = int(p["H"])
    rb = float(p["r_bar"])
    lt = float(p["lam_tau"])
    C0 = float(p["C0"])
    unit = rb + lt
    kd = 8.0 * math.log(max(2.0 * M / dfa, 1.0 / dmiss))
    kv = 8.0 * math.log(max(1.0 / dfa, 1.0 / dmiss))
    c_closed = (2.0 * (kd + kv) * unit / (H * (1.0 - dmiss))) ** (1.0 / 3.0)

    c_exact = None
    n_disc = None
    n_ver = None
    h_used = H
    lo = max(0.005, 0.8 * c_closed)
    for i in range(int(lo * 1e4), 10001):
        c = i / 10000.0
        nd, _ = _exact_binomial_stable(c, M, dfa, dmiss, two_sided=True)
        nv, _ = _exact_binomial_stable(c, 1, dfa, dmiss, two_sided=False)
        h_eff = (H - nd - nv) if net_horizon else H
        if h_eff > 0 and h_eff * (1.0 - dmiss) * c / 2.0 >= (nd + nv) * unit + C0:
            c_exact = c
            n_disc = nd
            n_ver = nv
            h_used = h_eff
            break
    if c_exact is None:
        raise ContractError("no feasible MEI found within registered horizon and budget")
    return {
        "c_closed_hoeffding": c_closed,
        "kappa_disc": kd,
        "kappa_ver": kv,
        "c_exact": c_exact,
        "n_disc_exact": n_disc,
        "n_ver_exact": n_ver,
        "threshold": c_exact / 2.0,
        "H_registered": H,
        "H_effective": h_used,
        "net_horizon": bool(net_horizon),
    }


def _strict_bit_array(values: Any, name: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1 or arr.size == 0 or arr.dtype.kind not in "biu":
        raise ContractError(f"{name} must be a nonempty 1-D integer/bool bit array")
    if arr.dtype.kind == "i" and ((arr < 0).any() or (arr > 1).any()):
        raise ContractError(f"{name} entries must be strictly 0 or 1")
    if arr.dtype.kind == "u" and (arr > 1).any():
        raise ContractError(f"{name} entries must be strictly 0 or 1")
    return arr.astype(np.int8, copy=False)


def two_arm_integer_weights(chosen_arm: Any, reward_bit: Any) -> np.ndarray:
    """Exact ``{-1, +1}`` D3 centered HT integer weights for fixed ``pi = 1/2``.

    ``w_t = (2 * Y_t - 1) * (2 * A_t - 1)``, matching
    :func:`centered_ht_pseudo_outcome` when ``propensity == 0.5``.
    """
    arms = _strict_bit_array(chosen_arm, "chosen_arm")
    rewards = _strict_bit_array(reward_bit, "reward_bit")
    if arms.shape != rewards.shape:
        raise ContractError("chosen_arm and reward_bit must have identical shapes")
    return ((2 * rewards - 1) * (2 * arms - 1)).astype(np.int8)


def hajek_cell_difference(chosen_arm: Any, reward_bit: Any) -> dict[str, Any]:
    """Auxiliary D3 Hajek contrast ``mean(Y | A=1) - mean(Y | A=0)``."""
    arms = _strict_bit_array(chosen_arm, "chosen_arm")
    rewards = _strict_bit_array(reward_bit, "reward_bit")
    if arms.shape != rewards.shape:
        raise ContractError("chosen_arm and reward_bit must have identical shapes")
    m1 = arms == 1
    m0 = arms == 0
    n1 = int(np.count_nonzero(m1))
    n0 = int(np.count_nonzero(m0))
    if n1 == 0 or n0 == 0:
        return {
            "defined": False,
            "estimate": None,
            "n_arm1": n1,
            "n_arm0": n0,
            "auxiliary_only": True,
        }
    est = float(rewards[m1].mean() - rewards[m0].mean())
    return {
        "defined": True,
        "estimate": est,
        "n_arm1": n1,
        "n_arm0": n0,
        "auxiliary_only": True,
    }


def exact_binomial_two_sided_p(abs_sum: int, n: int) -> float:
    """Exact two-sided p-value for ``T = sum_{t=1}^n w_t`` with iid Rademacher ``w_t``."""
    s = _strict_nonneg_int(abs_sum, "abs_sum")
    total = _strict_nonneg_int(n, "n")
    if total == 0:
        return 1.0
    if s > total:
        raise ContractError(f"abs_sum {s} exceeds sample size n={total}")
    if s == 0:
        return 1.0
    k_upper = (total + s + 1) // 2
    return min(1.0, 2.0 * _binom_sf(k_upper - 1, total, 0.5))


def exact_binomial_bonferroni_p(abs_sum: int, n: int, M: int) -> float:
    """Bonferroni-adjusted exact two-sided p-value across ``M`` hypotheses."""
    m_val = _strict_nonneg_int(M, "M")
    if m_val < 1:
        raise ContractError("M must be >= 1")
    return min(1.0, float(m_val) * exact_binomial_two_sided_p(abs_sum, n))


def exact_binomial_two_sided_threshold(n: int, M: int, delta_fa: float) -> int:
    """Smallest integer ``u >= 0`` such that ``M * P_0(|T_n| >= u) <= delta_fa``."""
    total = _strict_nonneg_int(n, "n")
    m_val = _strict_nonneg_int(M, "M")
    if m_val < 1:
        raise ContractError("M must be >= 1")
    if isinstance(delta_fa, (bool, np.bool_)) or not isinstance(
        delta_fa, (int, float, np.integer, np.floating)
    ):
        raise ContractError("delta_fa must be a real number in (0, 1)")
    alpha = float(delta_fa)
    if not (math.isfinite(alpha) and 0.0 < alpha < 1.0):
        raise ContractError("delta_fa must lie strictly in (0, 1)")
    if total == 0:
        return 1
    lo, hi = 0, total + 1
    while lo < hi:
        mid = (lo + hi) // 2
        if mid > total:
            hi = mid
        elif exact_binomial_bonferroni_p(mid, total, m_val) <= alpha:
            hi = mid
        else:
            lo = mid + 1
    return lo


def padded_group_layout(d: int, h: int) -> dict[str, int]:
    """Compute ``d' = ceil(d / h) * h`` dummy-zero padding layout for group size ``h``."""
    dim = _strict_nonneg_int(d, "d")
    grp = _strict_nonneg_int(h, "h")
    if dim < 1 or grp < 1:
        raise ContractError("d and h must be >= 1")
    n_groups = (dim + grp - 1) // grp
    d_padded = n_groups * grp
    return {
        "d": dim,
        "h": grp,
        "d_padded": d_padded,
        "n_groups": n_groups,
        "dummy_bits": d_padded - dim,
    }


def enforce_streaming_caps(
    d: int,
    order: int,
    *,
    estimated_bytes: int = 0,
    elapsed_seconds: float = 0.0,
    max_ram_bytes: int | None = None,
    max_wall_seconds: float | None = None,
) -> None:
    """Fail-closed resource guard raising ``MemoryError`` for RAM caps and ``ContractError`` otherwise."""
    dim = _strict_nonneg_int(d, "d")
    ord_val = _strict_nonneg_int(order, "order")
    est = _strict_nonneg_int(estimated_bytes, "estimated_bytes")
    ram_cap = int(RESOURCE_LIMITS["max_ram_bytes"] if max_ram_bytes is None else max_ram_bytes)
    wall_cap = float(
        RESOURCE_LIMITS["max_wall_seconds"] if max_wall_seconds is None else max_wall_seconds
    )
    if ram_cap < 1:
        raise ContractError("max_ram_bytes must be >= 1")
    if not (math.isfinite(wall_cap) and wall_cap > 0.0):
        raise ContractError("max_wall_seconds must be finite and > 0")
    if est > ram_cap:
        raise MemoryError(
            f"estimated RAM {est} bytes exceeds fail-closed cap {ram_cap} bytes"
        )
    if isinstance(elapsed_seconds, (bool, np.bool_)) or not isinstance(
        elapsed_seconds, (int, float, np.integer, np.floating)
    ):
        raise ContractError("elapsed_seconds must be a finite real number")
    elapsed = float(elapsed_seconds)
    if not math.isfinite(elapsed) or elapsed < 0.0:
        raise ContractError("elapsed_seconds must be finite and >= 0")
    if elapsed > wall_cap:
        raise ContractError(
            f"elapsed time {elapsed:.3f}s exceeds fail-closed cap {wall_cap:.3f}s"
        )
    check_resource_limits(
        dim,
        ord_val,
        estimated_bytes=min(est, int(RESOURCE_LIMITS["max_ram_bytes"])),
        elapsed_seconds=min(elapsed, float(RESOURCE_LIMITS["max_wall_seconds"])),
    )


def allocate_minimax_budget(
    total_budget: int,
    class_sizes: Mapping[str, int] | Sequence[int],
) -> dict[str, Any]:
    """Minimax width allocation ``B_c proportional to M_c`` with largest-remainder rounding.

    Guarantees exact sum ``<= total_budget``, caps each class at ``M_c``, and
    avoids zeroing any nonempty class whenever ``total_budget`` is at least the
    number of nonempty classes.
    """
    budget = _strict_nonneg_int(total_budget, "total_budget")
    if isinstance(class_sizes, Mapping):
        keys = list(class_sizes.keys())
        sizes = {k: _strict_nonneg_int(class_sizes[k], f"class_sizes[{k!r}]") for k in keys}
    else:
        raw = list(class_sizes)
        keys = [str(i) for i in range(len(raw))]
        sizes = {keys[i]: _strict_nonneg_int(raw[i], f"class_sizes[{i}]") for i in range(len(raw))}
    if not keys:
        raise ContractError("class_sizes must be nonempty")
    total_m = sum(sizes.values())
    if total_m == 0:
        return {
            "budgets": {k: 0 for k in keys},
            "coverage": {k: 0.0 for k in keys},
            "min_coverage": 0.0,
            "total_allocated": 0,
            "total_capacity": 0,
            "criterion": "minimax_proportional_to_M_c",
        }
    if budget >= total_m:
        return {
            "budgets": dict(sizes),
            "coverage": {k: (1.0 if sizes[k] > 0 else 0.0) for k in keys},
            "min_coverage": min((1.0 for k in keys if sizes[k] > 0), default=0.0),
            "total_allocated": total_m,
            "total_capacity": total_m,
            "criterion": "minimax_proportional_to_M_c",
        }
    exact = {k: budget * sizes[k] / total_m for k in keys}
    alloc = {k: min(sizes[k], int(math.floor(exact[k]))) for k in keys}
    remainder = budget - sum(alloc.values())
    order = sorted(
        keys,
        key=lambda k: (exact[k] - alloc[k], sizes[k], k),
        reverse=True,
    )
    for k in order:
        if remainder == 0:
            break
        if alloc[k] < sizes[k]:
            alloc[k] += 1
            remainder -= 1
    nonempty = [k for k in keys if sizes[k] > 0]
    if budget >= len(nonempty):
        zero_classes = [k for k in nonempty if alloc[k] == 0]
        for z in zero_classes:
            donors = [k for k in nonempty if alloc[k] > 1]
            if not donors:
                break
            donor = max(donors, key=lambda k: (alloc[k] / sizes[k], alloc[k], k))
            alloc[donor] -= 1
            alloc[z] += 1
    coverage = {k: (alloc[k] / sizes[k] if sizes[k] > 0 else 0.0) for k in keys}
    min_cov = min((coverage[k] for k in nonempty), default=0.0)
    return {
        "budgets": alloc,
        "coverage": coverage,
        "min_coverage": min_cov,
        "total_allocated": sum(alloc.values()),
        "total_capacity": total_m,
        "criterion": "minimax_proportional_to_M_c",
    }


def check_proposer_data_boundary(metadata: Mapping[str, Any]) -> None:
    """Reject any generator-truth, unread-outcome, or post-freeze field in proposer input."""
    if not isinstance(metadata, Mapping):
        raise ContractError("proposer metadata must be a mapping")
    bad = sorted(set(metadata.keys()) & FORBIDDEN_PROPOSER_KEYS)
    if bad:
        raise ContractError(f"proposer metadata contains forbidden truth/leak keys: {bad}")


def weighted_bonferroni_sample_size(
    c: float,
    M: int,
    library_size: int,
    omega: float,
    *,
    delta_fa: float = 0.05,
    delta_miss: float = 0.05,
    rho: float | None = None,
    criterion: str = "worst_case",
) -> dict[str, Any]:
    """Exact-binomial sample size for uniform vs library-weighted Bonferroni (D3).

    Under ``criterion="worst_case"``, both library and non-library candidates
    must meet miss ``<= delta_miss``. Under ``criterion="bayes"``, expected
    miss ``rho * m_L(n) + (1 - rho) * m_N(n) <= delta_miss`` is used.
    """
    if not (isinstance(c, (int, float)) and math.isfinite(float(c)) and 0.0 < float(c) < 1.0):
        raise ContractError("effect c must lie in (0, 1)")
    cf = float(c)
    m_val = _strict_nonneg_int(M, "M")
    l_val = _strict_nonneg_int(library_size, "library_size")
    if m_val < 2 or not (1 <= l_val < m_val):
        raise ContractError("require M >= 2 and 1 <= library_size < M")
    if not (isinstance(omega, (int, float)) and math.isfinite(float(omega)) and 0.0 < float(omega) < 1.0):
        raise ContractError("omega must lie strictly in (0, 1)")
    wf = float(omega)
    if criterion not in ("worst_case", "bayes"):
        raise ContractError("criterion must be 'worst_case' or 'bayes'")
    if criterion == "bayes":
        if rho is None or not (
            isinstance(rho, (int, float)) and math.isfinite(float(rho)) and 0.0 <= float(rho) <= 1.0
        ):
            raise ContractError("bayes criterion requires rho in [0, 1]")
        rf = float(rho)
    else:
        rf = 0.0

    alpha_unif = delta_fa / m_val
    alpha_lib = delta_fa * wf / l_val
    alpha_rem = delta_fa * (1.0 - wf) / (m_val - l_val)
    p_alt = 0.5 * (1.0 + cf)
    nh = _n_hoeffding(cf, m_val, min(alpha_lib, alpha_rem) / 2.0, delta_miss)

    def _miss_for_alpha(n: int, alpha_single: float) -> float:
        u_val = exact_binomial_two_sided_threshold(n, 1, alpha_single)
        k_up = (n + u_val + 1) // 2
        return _binom_cdf(k_up - 1, n, p_alt)

    def _scan(ok_fn) -> tuple[int, int]:
        first = nh
        stable = nh
        found_first = False
        last_fail = 0
        for n in range(1, nh + 1):
            if ok_fn(n):
                if not found_first:
                    first = n
                    found_first = True
            else:
                last_fail = n
        if found_first:
            stable = max(first, last_fail + 1)
        return first, stable

    u_first, u_stable = _scan(lambda n: _miss_for_alpha(n, alpha_unif) <= delta_miss)

    def _ok_learned(n: int) -> bool:
        ml = _miss_for_alpha(n, alpha_lib)
        mn = _miss_for_alpha(n, alpha_rem)
        if criterion == "worst_case":
            return max(ml, mn) <= delta_miss
        return rf * ml + (1.0 - rf) * mn <= delta_miss

    n_first, n_stable = _scan(_ok_learned)
    return {
        "criterion": criterion,
        "uniform_first": u_first,
        "uniform_stable": u_stable,
        "learned_first": n_first,
        "learned_stable": n_stable,
        "delta_n_first": u_first - n_first,
        "delta_n_stable": u_stable - n_stable,
        "library_size": l_val,
        "omega": wf,
        "rho": rho if criterion == "bayes" else None,
        "beats_uniform_first": n_first < u_first,
    }


def equal_compute_proposer_comparison(
    *,
    reads_stat: int,
    arith_stat: int,
    reads_learned: int,
    arith_screen_learned: int,
    arith_train: int = 0,
    arith_infer: int = 0,
    arith_hp: int = 0,
    lambda_p: float | None = None,
    miss_stat: float | None = None,
    miss_learned: float | None = None,
    criterion: str = "worst_case",
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Equal-compute accounting comparing a statistical vs learned proposer."""
    if metadata is not None:
        check_proposer_data_boundary(metadata)
    if criterion not in ("worst_case", "bayes"):
        raise ContractError("criterion must be 'worst_case' or 'bayes'")
    rs = _strict_nonneg_int(reads_stat, "reads_stat")
    a_s = _strict_nonneg_int(arith_stat, "arith_stat")
    rl = _strict_nonneg_int(reads_learned, "reads_learned")
    a_sl = _strict_nonneg_int(arith_screen_learned, "arith_screen_learned")
    a_tr = _strict_nonneg_int(arith_train, "arith_train")
    a_inf = _strict_nonneg_int(arith_infer, "arith_infer")
    a_hp = _strict_nonneg_int(arith_hp, "arith_hp")
    overhead = a_tr + a_inf + a_hp
    total_arith_learned = a_sl + overhead
    delta_n = rs - rl
    out: dict[str, Any] = {
        "criterion": criterion,
        "reads_stat": rs,
        "arith_stat": a_s,
        "reads_learned": rl,
        "arith_screen_learned": a_sl,
        "arith_overhead_learned": overhead,
        "total_arith_learned": total_arith_learned,
        "delta_reads": delta_n,
        "delta_total_arith": a_s - total_arith_learned,
        "miss_stat": miss_stat,
        "miss_learned": miss_learned,
        "frontier": {
            "statistical": (rs, a_s),
            "learned": (rl, total_arith_learned),
        },
    }
    if lambda_p is None:
        out["lambda_p"] = None
        out["efficiency_verdict"] = "frontier_only_no_lambda_p"
        out["breakeven_lambda_p"] = (
            (total_arith_learned - a_s) / delta_n if delta_n > 0 else None
        )
        return out
    if isinstance(lambda_p, (bool, np.bool_)) or not isinstance(
        lambda_p, (int, float, np.integer, np.floating)
    ):
        raise ContractError("lambda_p must be a finite positive real number")
    lp = float(lambda_p)
    if not (math.isfinite(lp) and lp > 0.0):
        raise ContractError("lambda_p must be finite and > 0")
    cost_stat = lp * rs + a_s
    cost_learned = lp * rl + total_arith_learned
    extra_reads_for_stat = int(overhead // lp)
    out["lambda_p"] = lp
    out["cost_stat"] = cost_stat
    out["cost_learned"] = cost_learned
    out["stat_reinvested_reads"] = extra_reads_for_stat
    out["breakeven_ok"] = overhead <= lp * delta_n if delta_n > 0 else False
    out["efficiency_verdict"] = (
        "learned_lower_total_cost" if cost_learned < cost_stat else "statistical_retained"
    )
    return out
