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
    "FORBIDDEN_EVENT_FIELDS",
    "FORBIDDEN_PROPOSER_KEYS",
    "PROBE_EVENT_FIELDS",
    "PROBE_FIELDS",
    "PROPENSITY_COMMIT_SCHEMA",
    "PUBLIC_DESIGN_FIELDS",
    "REJECTED_EVENT_STATES",
    "RELEASE_FIELDS",
    "RESOURCE_LIMITS",
    "SCORE_COMMIT_SCHEMA",
    "TWO_ARM_PROBE_COMMIT_SCHEMA",
    "CensorEvent",
    "DelayedFeedbackLedger",
    "DelayedProbeEvent",
    "FeedbackEvent",
    "FrozenScoreDecision",
    "NoFeedbackTwinEnv",
    "PropensityCommitment",
    "ScoreCommitment",
    "TwoArmProbeDTO",
    "TwoArmReleaseDTO",
    "TwoArmStreamGuard",
    "allocate_minimax_budget",
    "bits_to_signs",
    "centered_ht_pseudo_outcome",
    "check_partial_confounding_mde",
    "check_proposer_data_boundary",
    "check_resource_limits",
    "chronological_two_fold_split",
    "classify_propensity_support",
    "commit_frozen_scores",
    "compare_delay_modes_diagnostic",
    "compare_with_no_feedback_twin",
    "compute_mei",
    "compute_probe_event_commit",
    "compute_propensity_commitment",
    "cross_fitted_bayes_value_r1_r2",
    "enforce_streaming_caps",
    "equal_compute_proposer_comparison",
    "estimate_ipw_d3",
    "estimate_snipw_d3",
    "exact_binomial_bonferroni_p",
    "exact_binomial_sample_size",
    "exact_binomial_two_sided_p",
    "exact_binomial_two_sided_threshold",
    "flag_completion_order_dependence",
    "hajek_cell_difference",
    "learner_seeded_tie_break",
    "ope_censoring_interval",
    "padded_group_layout",
    "prequential_cross_predict",
    "s1phi_test",
    "s1res_test",
    "s1two_exact_test",
    "support_lower_tail_check",
    "two_arm_integer_weights",
    "validate_design_protocol",
    "validate_logged_propensity_pair",
    "validate_probe_dto",
    "validate_propensity",
    "validate_release_dto",
    "validate_release_sequence",
    "verify_frozen_scores",
    "verify_probe_event_commit",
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


# ---------------------------------------------------------------------------
# J03: Delayed-feedback identification, pre-readout commitments, and testing
# ---------------------------------------------------------------------------

SCORE_COMMIT_SCHEMA = "clipr-score-commit/1"
TWO_ARM_PROBE_COMMIT_SCHEMA = "clipr-j03-probe-commit/1"

REJECTED_EVENT_STATES = (
    "duplicate",
    "closed",
    "early",
    "late",
    "stale",
    "foreign",
    "unknown",
    "cancelled",
)

PROBE_EVENT_FIELDS = frozenset(
    {
        "scope",
        "generation",
        "t",
        "context",
        "action",
        "propensity",
        "propensity_commit",
        "policy_hash",
        "proposal_id",
        "due",
        "expiry",
    }
)

FORBIDDEN_EVENT_FIELDS = frozenset(
    FORBIDDEN_PROPOSER_KEYS
    | {
        "unselected_reward",
        "other_arm_reward",
        "counterfactual_reward",
        "reward_c",
        "reward_d",
        "joint_law",
        "context_law",
        "p_c",
        "p_d",
        "p0",
        "p1",
        "base_mean",
        "b",
        "walsh_mask",
        "walsh_sign",
        "role",
        "role_name",
        "relation",
        "relation_kind",
        "regime",
        "regime_schedule",
        "delay_param",
        "delay_mean",
        "mean_delay",
        "delay_rate",
        "seed",
        "rng_state",
        "generator_seed",
    }
)


def _is_sha256_hex(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in _HEX_CHARS for ch in value)
    )


def _strict_sha256_hex(value: Any, name: str) -> str:
    if not _is_sha256_hex(value):
        raise ContractError(f"{name} must be a 64-char lowercase hex SHA-256 digest")
    return value


def _strict_finite_float_vector(values: Any, name: str) -> tuple[float, ...]:
    if isinstance(values, (str, bytes, bytearray, Mapping)):
        raise ContractError(f"{name} must be a nonempty 1-D sequence of finite floats")
    arr = np.asarray(values, dtype=object)
    if arr.ndim != 1 or arr.size == 0:
        raise ContractError(f"{name} must be a nonempty 1-D sequence of finite floats")
    out: list[float] = []
    for raw in arr.tolist():
        if isinstance(raw, (bool, np.bool_)) or not isinstance(
            raw, (int, float, np.integer, np.floating)
        ):
            raise ContractError(f"{name} entries must be strict finite real numbers")
        f = float(raw)
        if not math.isfinite(f):
            raise ContractError(f"{name} entries must be finite, got {raw!r}")
        out.append(0.0 if f == 0.0 else f)
    return tuple(out)


def _canonical_json_bytes(body: Mapping[str, Any]) -> bytes:
    return json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")


@dataclass(frozen=True, slots=True)
class ScoreCommitment:
    """Pre-readout SHA-256 commitment binding frozen scores before reading ``Y_A``."""

    scope: str
    generation: int
    tick: int
    model_tag: str
    digest: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "scope", _strict_scope(self.scope))
        object.__setattr__(
            self, "generation", _strict_nonneg_int(self.generation, "generation")
        )
        object.__setattr__(self, "tick", _strict_nonneg_int(self.tick, "tick"))
        if not isinstance(self.model_tag, str) or not self.model_tag:
            raise ContractError("model_tag must be a nonempty string")
        object.__setattr__(self, "digest", _strict_sha256_hex(self.digest, "digest"))


@dataclass(frozen=True, slots=True)
class FrozenScoreDecision:
    """Action/candidate decision frozen via :class:`ScoreCommitment` before readout."""

    commitment: ScoreCommitment
    selected_index: int
    selected_sign: int
    policy_hash: str

    def __post_init__(self) -> None:
        if type(self.commitment) is not ScoreCommitment:
            raise ContractError("commitment must be an exact ScoreCommitment")
        object.__setattr__(
            self, "selected_index", _strict_nonneg_int(self.selected_index, "selected_index")
        )
        if isinstance(self.selected_sign, (bool, np.bool_)) or self.selected_sign not in (
            -1,
            1,
        ):
            raise ContractError("selected_sign must be strictly -1 or +1")
        object.__setattr__(
            self, "policy_hash", _strict_sha256_hex(self.policy_hash, "policy_hash")
        )


def _score_commit_payload(
    scope: str,
    generation: int,
    tick: int,
    model_tag: str,
    scores: tuple[float, ...],
    tie_break_seed_id: str,
) -> bytes:
    return _canonical_json_bytes(
        {
            "schema": SCORE_COMMIT_SCHEMA,
            "scope": scope,
            "generation": generation,
            "tick": tick,
            "model_tag": model_tag,
            "tie_break_seed_id": tie_break_seed_id,
            "scores_hex": [v.hex() for v in scores],
        }
    )


def commit_frozen_scores(
    scope: str,
    generation: int,
    tick: int,
    scores: Sequence[float] | np.ndarray,
    *,
    model_tag: str = "d3_prefix",
    tie_break_seed_id: str = "fixed",
) -> ScoreCommitment:
    """Commit a canonical SHA-256 digest of pre-readout scores before reading ``Y_A``."""
    s = _strict_scope(scope)
    gen = _strict_nonneg_int(generation, "generation")
    t = _strict_nonneg_int(tick, "tick")
    if not isinstance(model_tag, str) or not model_tag:
        raise ContractError("model_tag must be a nonempty string")
    if not isinstance(tie_break_seed_id, str) or not tie_break_seed_id:
        raise ContractError("tie_break_seed_id must be a nonempty string")
    vec = _strict_finite_float_vector(scores, "scores")
    digest = hashlib.sha256(
        _score_commit_payload(s, gen, t, model_tag, vec, tie_break_seed_id)
    ).hexdigest()
    return ScoreCommitment(scope=s, generation=gen, tick=t, model_tag=model_tag, digest=digest)


def verify_frozen_scores(
    commitment: Any,
    scope: str,
    generation: int,
    tick: int,
    scores: Sequence[float] | np.ndarray,
    *,
    model_tag: str = "d3_prefix",
    tie_break_seed_id: str = "fixed",
) -> None:
    """Fail-closed check that scores match the pre-readout frozen commitment."""
    if type(commitment) is not ScoreCommitment:
        raise ContractError(
            f"commitment must be exact ScoreCommitment, got {type(commitment).__name__}"
        )
    expected = commit_frozen_scores(
        scope,
        generation,
        tick,
        scores,
        model_tag=model_tag,
        tie_break_seed_id=tie_break_seed_id,
    )
    if (
        commitment.scope != expected.scope
        or commitment.generation != expected.generation
        or commitment.tick != expected.tick
        or commitment.model_tag != expected.model_tag
        or not hmac.compare_digest(commitment.digest, expected.digest)
    ):
        raise ContractError(
            f"frozen score commitment mismatch for ({expected.scope!r}, gen={expected.generation}, tick={expected.tick})"
        )


def learner_seeded_tie_break(
    scores: Sequence[float] | np.ndarray,
    rng: np.random.Generator | None = None,
    *,
    atol: float = 1e-12,
) -> int:
    """Select argmax index with uniform random tie-breaking (RQ-07)."""
    vec = np.asarray(_strict_finite_float_vector(scores, "scores"), dtype=np.float64)
    if not (isinstance(atol, (int, float)) and math.isfinite(float(atol)) and float(atol) >= 0.0):
        raise ContractError("atol must be finite and >= 0")
    hi = float(np.max(vec))
    ties = np.flatnonzero(np.abs(vec - hi) <= float(atol))
    if ties.size == 1 or rng is None:
        if ties.size > 1 and rng is None:
            raise ContractError("rng is required when scores tie under uniform random tie-break")
        return int(ties[0])
    return int(ties[int(rng.integers(0, ties.size))])


def _extract_propensity_cd(propensity: Any) -> tuple[float, float]:
    if not isinstance(propensity, Mapping):
        raise ContractError("propensity must be a mapping with exact keys {'c', 'd'}")
    keys = set(propensity.keys())
    if keys != {"c", "d"}:
        raise ContractError(
            f"propensity mapping must have exact keys {{'c', 'd'}}, got {sorted(keys)}"
        )
    out: list[float] = []
    for k in ("c", "d"):
        raw = propensity[k]
        if isinstance(raw, (bool, np.bool_)) or not isinstance(
            raw, (float, np.floating)
        ):
            raise ContractError(f"propensity[{k!r}] must be a finite float (no substitution)")
        v = float(raw)
        if not math.isfinite(v):
            raise ContractError(f"propensity[{k!r}] must be finite, got {raw!r}")
        out.append(v)
    return out[0], out[1]


def classify_propensity_support(
    propensity: Mapping[str, float],
    *,
    min_propensity: float = DEFAULT_MIN_PROPENSITY,
) -> str:
    """Classify logged two-arm propensity support without clipping or substitution."""
    if not (
        isinstance(min_propensity, (float, np.floating))
        and math.isfinite(float(min_propensity))
        and 0.0 < float(min_propensity) <= 0.5
    ):
        raise ContractError("min_propensity must be a finite float in (0, 0.5]")
    pc, pd = _extract_propensity_cd(propensity)
    if pc < 0.0 or pc > 1.0 or pd < 0.0 or pd > 1.0:
        raise ContractError(f"propensity outside [0, 1]: c={pc!r}, d={pd!r}")
    if abs((pc + pd) - 1.0) > 1e-12:
        raise ContractError(f"propensity sum mismatch: |{pc!r} + {pd!r} - 1| > 1e-12")
    if pc in (0.0, 1.0) or pd in (0.0, 1.0):
        return "UNIDENTIFIED"
    mp = float(min_propensity)
    if pc < mp or pd < mp:
        return "WEAK_SUPPORT"
    if not (math.isfinite(1.0 / pc) and math.isfinite(1.0 / pd)):
        return "WEAK_SUPPORT"
    return "OK"


def validate_logged_propensity_pair(
    propensity: Any,
    *,
    min_propensity: float = DEFAULT_MIN_PROPENSITY,
    require_fixed_pi: bool = True,
) -> dict[str, float]:
    """Fail-closed validator for ``{c, d}`` logged propensity (never clips or defaults to 1/2)."""
    status = classify_propensity_support(propensity, min_propensity=min_propensity)
    pc, pd = _extract_propensity_cd(propensity)
    if status != "OK":
        raise ContractError(
            f"{status}: logged propensity c={pc!r}, d={pd!r} fails positivity band "
            f"[{min_propensity!r}, {1.0 - min_propensity!r}]"
        )
    if require_fixed_pi and (pc != FIXED_PI or pd != FIXED_PI):
        raise ContractError(f"fixed propensity protocol requires pi_c=pi_d=0.5, got c={pc!r}, d={pd!r}")
    return {"c": pc, "d": pd}


def _probe_event_commit_payload(
    scope: str,
    generation: int,
    t: int,
    context: int,
    propensity: dict[str, float],
    policy_hash: str,
    rng_state_id: str,
) -> bytes:
    return _canonical_json_bytes(
        {
            "schema": TWO_ARM_PROBE_COMMIT_SCHEMA,
            "scope": scope,
            "generation": generation,
            "t": t,
            "context": context,
            "propensity_c_hex": propensity["c"].hex(),
            "propensity_d_hex": propensity["d"].hex(),
            "policy_hash": policy_hash,
            "rng_state_id": rng_state_id,
        }
    )


def compute_probe_event_commit(
    scope: str,
    generation: int,
    t: int,
    context: int,
    propensity: Mapping[str, float],
    policy_hash: str,
    rng_state_id: str,
    *,
    min_propensity: float = DEFAULT_MIN_PROPENSITY,
    require_fixed_pi: bool = True,
) -> str:
    """Compute canonical SHA-256 ``propensity_commit`` for a :class:`DelayedProbeEvent`."""
    s = _strict_scope(scope)
    gen = _strict_nonneg_int(generation, "generation")
    tick = _strict_nonneg_int(t, "t")
    ctx = _strict_nonneg_int(context, "context")
    prop = validate_logged_propensity_pair(
        propensity,
        min_propensity=min_propensity,
        require_fixed_pi=require_fixed_pi,
    )
    ph = _strict_sha256_hex(policy_hash, "policy_hash")
    if not isinstance(rng_state_id, str) or not rng_state_id:
        raise ContractError("rng_state_id must be a nonempty string")
    return hashlib.sha256(
        _probe_event_commit_payload(s, gen, tick, ctx, prop, ph, rng_state_id)
    ).hexdigest()


def verify_probe_event_commit(
    event: DelayedProbeEvent,
    rng_state_id: str,
    *,
    min_propensity: float = DEFAULT_MIN_PROPENSITY,
    require_fixed_pi: bool = True,
) -> None:
    """Verify a :class:`DelayedProbeEvent` commitment matches all bound fields."""
    if type(event) is not DelayedProbeEvent:
        raise ContractError(f"event must be exact DelayedProbeEvent, got {type(event).__name__}")
    expected = compute_probe_event_commit(
        event.scope,
        event.generation,
        event.t,
        event.context,
        event.propensity,
        event.policy_hash,
        rng_state_id,
        min_propensity=min_propensity,
        require_fixed_pi=require_fixed_pi,
    )
    if not hmac.compare_digest(event.propensity_commit, expected):
        raise ContractError(
            f"propensity_commit mismatch for ({event.scope!r}, gen={event.generation}, t={event.t})"
        )


@dataclass(frozen=True, slots=True)
class DelayedProbeEvent:
    """Strict J03 observation DTO for a delayed-feedback two-arm probe."""

    scope: str
    generation: int
    t: int
    context: int
    action: str
    propensity: dict[str, float]
    propensity_commit: str
    policy_hash: str
    proposal_id: str | None
    due: int
    expiry: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "scope", _strict_scope(self.scope))
        object.__setattr__(self, "generation", _strict_nonneg_int(self.generation, "generation"))
        object.__setattr__(self, "t", _strict_nonneg_int(self.t, "t"))
        object.__setattr__(self, "context", _strict_nonneg_int(self.context, "context"))
        if self.action not in ("c", "d"):
            raise ContractError(f"action must be 'c' or 'd', got {self.action!r}")
        prop = validate_logged_propensity_pair(
            self.propensity,
            min_propensity=DEFAULT_MIN_PROPENSITY,
            require_fixed_pi=False,
        )
        object.__setattr__(self, "propensity", prop)
        object.__setattr__(
            self, "propensity_commit", _strict_sha256_hex(self.propensity_commit, "propensity_commit")
        )
        object.__setattr__(self, "policy_hash", _strict_sha256_hex(self.policy_hash, "policy_hash"))
        if self.proposal_id is not None and (
            not isinstance(self.proposal_id, str) or not self.proposal_id
        ):
            raise ContractError("proposal_id must be a nonempty string or None")
        due_v = _strict_nonneg_int(self.due, "due")
        exp_v = _strict_nonneg_int(self.expiry, "expiry")
        if exp_v < due_v:
            raise ContractError(f"expiry {exp_v} must be >= due {due_v}")
        object.__setattr__(self, "due", due_v)
        object.__setattr__(self, "expiry", exp_v)

    @classmethod
    def from_mapping(
        cls,
        raw: Mapping[str, Any],
        *,
        min_propensity: float = DEFAULT_MIN_PROPENSITY,
        require_fixed_pi: bool = True,
    ) -> DelayedProbeEvent:
        if not isinstance(raw, Mapping):
            raise ContractError("DelayedProbeEvent mapping required")
        keys = set(raw.keys())
        forbidden = sorted(keys & FORBIDDEN_EVENT_FIELDS)
        if forbidden:
            raise ContractError(f"probe event contains forbidden fields: {forbidden}")
        extra = sorted(keys - PROBE_EVENT_FIELDS)
        missing = sorted(PROBE_EVENT_FIELDS - keys)
        if extra:
            raise ContractError(f"probe event contains extra fields: {extra}")
        if missing:
            raise ContractError(f"probe event missing required fields: {missing}")
        prop = validate_logged_propensity_pair(
            raw["propensity"],
            min_propensity=min_propensity,
            require_fixed_pi=require_fixed_pi,
        )
        return cls(
            scope=raw["scope"],
            generation=raw["generation"],
            t=raw["t"],
            context=raw["context"],
            action=raw["action"],
            propensity=prop,
            propensity_commit=raw["propensity_commit"],
            policy_hash=raw["policy_hash"],
            proposal_id=raw["proposal_id"],
            due=raw["due"],
            expiry=raw["expiry"],
        )


@dataclass(frozen=True, slots=True)
class FeedbackEvent:
    """Strict J03 feedback DTO for one issued probe."""

    scope: str
    generation: int
    t: int
    bit: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "scope", _strict_scope(self.scope))
        object.__setattr__(self, "generation", _strict_nonneg_int(self.generation, "generation"))
        object.__setattr__(self, "t", _strict_nonneg_int(self.t, "t"))
        object.__setattr__(self, "bit", _strict_bit(self.bit, "bit"))

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> FeedbackEvent:
        if not isinstance(raw, Mapping):
            raise ContractError("FeedbackEvent mapping required")
        keys = set(raw.keys())
        forbidden = sorted(keys & FORBIDDEN_EVENT_FIELDS)
        if forbidden:
            raise ContractError(f"feedback event contains forbidden fields: {forbidden}")
        if keys != {"scope", "generation", "t", "bit"}:
            raise ContractError(f"feedback event must have exact keys, got {sorted(keys)}")
        return cls(scope=raw["scope"], generation=raw["generation"], t=raw["t"], bit=raw["bit"])


@dataclass(frozen=True, slots=True)
class CensorEvent:
    """Strict J03 timeout/censoring closure DTO (never imputes a reward bit)."""

    scope: str
    generation: int
    t: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "scope", _strict_scope(self.scope))
        object.__setattr__(self, "generation", _strict_nonneg_int(self.generation, "generation"))
        object.__setattr__(self, "t", _strict_nonneg_int(self.t, "t"))


def _checked_propensity_array(
    chosen_arm: np.ndarray,
    propensities: Any,
    *,
    min_propensity: float,
    require_fixed_pi: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(pi_chosen, pi_c)`` validated with no clipping or substitution."""
    n = chosen_arm.size
    if propensities is None:
        raise ContractError("propensities must be provided (no 1/2 substitution)")
    if isinstance(propensities, Mapping):
        if set(propensities.keys()) != {"c", "d"}:
            raise ContractError("propensity mapping must have exact keys {'c', 'd'}")
        pc_raw = np.asarray(propensities["c"], dtype=object)
        pd_raw = np.asarray(propensities["d"], dtype=object)
        if pc_raw.shape != (n,) or pd_raw.shape != (n,):
            raise ContractError("propensity arrays must match sample length")
        pi_c = np.empty(n, dtype=np.float64)
        pi_d = np.empty(n, dtype=np.float64)
        for i in range(n):
            pair = validate_logged_propensity_pair(
                {"c": pc_raw[i], "d": pd_raw[i]},
                min_propensity=min_propensity,
                require_fixed_pi=require_fixed_pi,
            )
            pi_c[i] = pair["c"]
            pi_d[i] = pair["d"]
    else:
        raw = np.asarray(propensities, dtype=object)
        if raw.ndim == 2 and raw.shape == (n, 2):
            pi_c = np.empty(n, dtype=np.float64)
            pi_d = np.empty(n, dtype=np.float64)
            for i in range(n):
                pair = validate_logged_propensity_pair(
                    {"c": raw[i, 1], "d": raw[i, 0]},
                    min_propensity=min_propensity,
                    require_fixed_pi=require_fixed_pi,
                )
                pi_c[i] = pair["c"]
                pi_d[i] = pair["d"]
        elif raw.ndim == 1 and raw.shape == (n,):
            pi_chosen = np.empty(n, dtype=np.float64)
            pi_c = np.empty(n, dtype=np.float64)
            pi_d = np.empty(n, dtype=np.float64)
            for i in range(n):
                val = raw[i]
                if isinstance(val, (bool, np.bool_)) or not isinstance(
                    val, (float, np.floating)
                ):
                    raise ContractError("propensity entries must be finite floats (no substitution)")
                pv = validate_propensity(
                    float(val),
                    min_propensity=min_propensity,
                    require_fixed_pi=require_fixed_pi,
                )
                pi_chosen[i] = pv
                if chosen_arm[i] == 1:
                    pi_c[i] = pv
                    pi_d[i] = 1.0 - pv
                else:
                    pi_d[i] = pv
                    pi_c[i] = 1.0 - pv
            return pi_chosen, pi_c
        else:
            raise ContractError("propensities must be length-n 1-D array, (n, 2) array, or {'c','d'} mapping")
    pi_chosen = np.where(chosen_arm == 1, pi_c, pi_d)
    return pi_chosen, pi_c


def _validate_inverse_propensity_sums(pi_chosen: np.ndarray) -> tuple[float, float, float]:
    inv = 1.0 / pi_chosen
    inv_sq = inv * inv
    if not (np.all(np.isfinite(inv)) and np.all(np.isfinite(inv_sq))):
        raise ContractError("non-finite inverse propensity weight detected")
    sum_inv = float(np.sum(inv, dtype=np.float64))
    sum_inv_sq = float(np.sum(inv_sq, dtype=np.float64))
    if not (math.isfinite(sum_inv) and math.isfinite(sum_inv_sq) and sum_inv_sq > 0.0):
        raise ContractError("sum(1/pi) or sum(1/pi^2) is non-finite")
    ess = (sum_inv * sum_inv) / sum_inv_sq
    if not math.isfinite(ess):
        raise ContractError("effective sample size is non-finite")
    return sum_inv, sum_inv_sq, ess


def estimate_ipw_d3(
    chosen_arm: Any,
    reward_bit: Any,
    propensities: Any,
    *,
    min_propensity: float = DEFAULT_MIN_PROPENSITY,
    require_fixed_pi: bool = True,
    weights: Sequence[float] | np.ndarray | None = None,
    delta_fa: float = 0.05,
    M: int = 1,
) -> dict[str, Any]:
    """D3 centered Horvitz-Thompson IPW estimator with strict propensity checks (RQ-01/RQ-02)."""
    arms = _strict_bit_array(chosen_arm, "chosen_arm")
    rewards = _strict_bit_array(reward_bit, "reward_bit")
    if arms.shape != rewards.shape:
        raise ContractError("chosen_arm and reward_bit must have identical shapes")
    pi_chosen, _ = _checked_propensity_array(
        arms,
        propensities,
        min_propensity=min_propensity,
        require_fixed_pi=require_fixed_pi,
    )
    sum_inv, sum_inv_sq, ess = _validate_inverse_propensity_sums(pi_chosen)
    gamma = ((2.0 * rewards - 1.0) * (2.0 * arms - 1.0)) / (2.0 * pi_chosen)
    if not np.all(np.isfinite(gamma)):
        raise ContractError("non-finite centered HT pseudo-outcome")
    n = arms.size
    if weights is None:
        w = np.ones(n, dtype=np.float64)
    else:
        w = np.asarray(_strict_finite_float_vector(weights, "weights"), dtype=np.float64)
        if w.shape != (n,):
            raise ContractError("weights must match sample length")
    terms = w * gamma
    est = float(np.mean(terms, dtype=np.float64))
    se = float(np.std(terms, ddof=1) / math.sqrt(n)) if n > 1 else None
    all_half = bool(np.all(pi_chosen == FIXED_PI))
    unit_w = bool(np.all((w == 1.0) | (w == -1.0)))
    exact_p = None
    if all_half and unit_w:
        int_sum = int(np.rint(np.sum(terms)))
        exact_p = exact_binomial_bonferroni_p(abs(int_sum), n, M)
    max_abs_term = float(np.max(np.abs(w) / (2.0 * pi_chosen)))
    hoeff_rad = (
        max_abs_term * math.sqrt(2.0 * math.log(2.0 * M / delta_fa) / n)
        if (0.0 < delta_fa < 1.0 and M >= 1)
        else None
    )
    return {
        "estimator": "D3_centered_ht_ipw",
        "n": n,
        "estimate": est,
        "se": se,
        "sum_inv_pi": sum_inv,
        "sum_inv_pi_sq": sum_inv_sq,
        "ess": ess,
        "all_fixed_pi_half": all_half,
        "exact_binomial_p": exact_p,
        "hoeffding_radius": hoeff_rad,
        "hajek_auxiliary": hajek_cell_difference(arms, rewards),
    }


def estimate_snipw_d3(
    chosen_arm: Any,
    reward_bit: Any,
    propensities: Any,
    *,
    min_propensity: float = DEFAULT_MIN_PROPENSITY,
    require_fixed_pi: bool = True,
) -> dict[str, Any]:
    """Self-normalized IPW (Hajek per-arm) contrast with strict positivity checks (auxiliary)."""
    arms = _strict_bit_array(chosen_arm, "chosen_arm")
    rewards = _strict_bit_array(reward_bit, "reward_bit")
    if arms.shape != rewards.shape:
        raise ContractError("chosen_arm and reward_bit must have identical shapes")
    pi_chosen, _ = _checked_propensity_array(
        arms,
        propensities,
        min_propensity=min_propensity,
        require_fixed_pi=require_fixed_pi,
    )
    sum_inv, sum_inv_sq, ess = _validate_inverse_propensity_sums(pi_chosen)
    m1 = arms == 1
    m0 = arms == 0
    n1 = int(np.count_nonzero(m1))
    n0 = int(np.count_nonzero(m0))
    if n1 == 0 or n0 == 0:
        return {
            "estimator": "D3_snipw_hajek",
            "defined": False,
            "estimate": None,
            "mu_c": None,
            "mu_d": None,
            "n_c": n1,
            "n_d": n0,
            "sum_inv_pi": sum_inv,
            "sum_inv_pi_sq": sum_inv_sq,
            "ess": ess,
            "exact_law_available": False,
            "auxiliary_only": True,
        }
    w1 = 1.0 / pi_chosen[m1]
    w0 = 1.0 / pi_chosen[m0]
    mu_c = float(np.sum(w1 * rewards[m1]) / np.sum(w1))
    mu_d = float(np.sum(w0 * rewards[m0]) / np.sum(w0))
    return {
        "estimator": "D3_snipw_hajek",
        "defined": True,
        "estimate": mu_c - mu_d,
        "mu_c": mu_c,
        "mu_d": mu_d,
        "n_c": n1,
        "n_d": n0,
        "sum_inv_pi": sum_inv,
        "sum_inv_pi_sq": sum_inv_sq,
        "ess": ess,
        "exact_law_available": False,
        "auxiliary_only": True,
    }


def support_lower_tail_check(
    chosen_arm: Any,
    min_propensity: float,
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Arm-support binomial lower-tail check (U3-C38): ``P(Bin(n, pi_min) <= k_c) <= alpha``."""
    arms = _strict_bit_array(chosen_arm, "chosen_arm")
    if not (
        isinstance(min_propensity, (float, np.floating))
        and math.isfinite(float(min_propensity))
        and 0.0 < float(min_propensity) <= 0.5
    ):
        raise ContractError("min_propensity must be a finite float in (0, 0.5]")
    if not (math.isfinite(float(alpha)) and 0.0 < float(alpha) < 1.0):
        raise ContractError("alpha must lie strictly in (0, 1)")
    n = int(arms.size)
    n_c = int(np.count_nonzero(arms == 1))
    n_d = int(np.count_nonzero(arms == 0))
    mp = float(min_propensity)
    if _binom_cdf(0, n, mp) > float(alpha):
        return {
            "mode": "deterministic_propensity_audit_only",
            "n": n,
            "n_c": n_c,
            "n_d": n_d,
            "min_propensity": mp,
            "k_c": None,
            "alpha": float(alpha),
            "flagged": (n_c == 0 or n_d == 0),
        }
    k_c = 0
    lo, hi = 0, n
    while lo <= hi:
        mid = (lo + hi) // 2
        if _binom_cdf(mid, n, mp) <= float(alpha):
            k_c = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return {
        "mode": "binomial_lower_tail",
        "n": n,
        "n_c": n_c,
        "n_d": n_d,
        "min_propensity": mp,
        "k_c": k_c,
        "alpha": float(alpha),
        "flagged": (n_c <= k_c or n_d <= k_c),
    }


def check_partial_confounding_mde(
    residual_second_moment: float,
    mei: float,
    *,
    H: int = 4096,
    M: int = 57,
    delta_fa: float = 0.05,
    delta_miss: float = 0.05,
    r_bar: float = 0.5,
    lam_tau: float = 0.0,
    C0: float = 0.0,
    eps: float = 1e-9,
) -> dict[str, Any]:
    """RQ-05 partial-confounding gate: mark ``UNIDENTIFIED`` when effective ``MDE > MEI``."""
    if isinstance(residual_second_moment, (bool, np.bool_)) or not isinstance(
        residual_second_moment, (int, float, np.integer, np.floating)
    ):
        raise ContractError("residual_second_moment must be a finite real number")
    v_res = float(residual_second_moment)
    if not math.isfinite(v_res) or v_res < 0.0:
        raise ContractError("residual_second_moment must be finite and >= 0")
    if not (math.isfinite(float(mei)) and float(mei) > 0.0):
        raise ContractError("mei must be finite and > 0")
    mei_val = float(mei)
    if v_res <= float(eps):
        return {
            "status": "UNIDENTIFIED",
            "identifiable": False,
            "reason": "zero_or_degenerate_residual_variance",
            "residual_second_moment": v_res,
            "mei": mei_val,
            "mde_effective": None,
        }
    # Effective MDE under reduced orthogonal signal energy v_res = E_{P_n}[h_S^2]:
    # sample size scales as 1/v_res, so Hoeffding/exact c scales as 1/sqrt(v_res) (clipped at <=1).
    base_mei = compute_mei(
        {
            "d": 6,
            "M": M,
            "delta_fa": delta_fa,
            "delta_miss": delta_miss,
            "H": H,
            "r_bar": r_bar,
            "lam_tau": lam_tau,
            "C0": C0,
        }
    )["c_exact"]
    mde_eff = float(base_mei) / math.sqrt(min(v_res, 1.0))
    identifiable = mde_eff <= mei_val
    return {
        "status": "IDENTIFIABLE" if identifiable else "UNIDENTIFIED",
        "identifiable": identifiable,
        "reason": "mde_within_mei" if identifiable else "mde_gt_mei",
        "residual_second_moment": v_res,
        "base_c_exact": float(base_mei),
        "mei": mei_val,
        "mde_effective": mde_eff,
    }


def chronological_two_fold_split(
    n: int,
    *,
    adaptive_propensity: bool = False,
    mode: str = "prefix_only",
) -> tuple[np.ndarray, np.ndarray]:
    """Return chronological ``(fold_a_idx, fold_b_idx)`` enforcing U1-C1."""
    total = _strict_nonneg_int(n, "n")
    if total < 2:
        raise ContractError("need at least 2 observations for a two-fold split")
    if mode not in ("prefix_only", "two_fold_fixed_pi"):
        raise ContractError(f"unsupported split mode {mode!r}")
    if adaptive_propensity and mode != "prefix_only":
        raise ContractError("adaptive propensity requires prefix_only cross-fitting (U1-C1)")
    mid = total // 2
    return np.arange(0, mid, dtype=np.int64), np.arange(mid, total, dtype=np.int64)


def prequential_cross_predict(
    scope: str,
    generation: int,
    ticks: Sequence[int],
    features: Any,
    chosen_arm: Any,
    reward_bit: Any,
    propensities: Any,
    *,
    block_size: int,
    fit_fn: Any,
    score_fn: Any,
    min_propensity: float = DEFAULT_MIN_PROPENSITY,
    require_fixed_pi: bool = True,
    adaptive_propensity: bool = False,
    model_tag: str = "preq_prefix",
    tie_break_seed_id: str = "fixed",
) -> dict[str, Any]:
    """Strictly chronological prefix-only prequential cross-prediction.

    Block ``k >= 1`` is scored exclusively from a model fitted on blocks
    ``0..k-1`` (zero self-sample leakage, zero future-fold leakage), and the
    pre-readout :class:`ScoreCommitment` is committed BEFORE reading block ``k``
    rewards.
    """
    s = _strict_scope(scope)
    gen = _strict_nonneg_int(generation, "generation")
    bsize = _strict_nonneg_int(block_size, "block_size")
    if bsize < 1:
        raise ContractError("block_size must be >= 1")
    if adaptive_propensity and require_fixed_pi:
        raise ContractError("adaptive_propensity=True conflicts with require_fixed_pi=True")
    arms = _strict_bit_array(chosen_arm, "chosen_arm")
    rewards = _strict_bit_array(reward_bit, "reward_bit")
    n = int(arms.size)
    if rewards.shape != (n,):
        raise ContractError("chosen_arm and reward_bit must have identical shapes")
    t_arr = np.asarray(ticks)
    if t_arr.ndim != 1 or t_arr.shape != (n,) or t_arr.dtype.kind not in "iu":
        raise ContractError("ticks must be a length-n 1-D integer array")
    if n > 1 and not bool(np.all(np.diff(t_arr) > 0)):
        raise ContractError("ticks must be strictly increasing chronological issue order")
    pi_chosen, _ = _checked_propensity_array(
        arms,
        propensities,
        min_propensity=min_propensity,
        require_fixed_pi=require_fixed_pi,
    )
    feats = np.asarray(features)
    if feats.shape[0] != n:
        raise ContractError("features first dimension must match sample length")

    n_blocks = n // bsize
    if n_blocks < 2:
        raise ContractError("need at least 2 complete chronological blocks")
    records: list[dict[str, Any]] = []
    all_scores: list[float] = []
    all_gammas: list[float] = []
    all_eval_idx: list[int] = []
    for k in range(1, n_blocks):
        end_train = k * bsize
        start_eval = end_train
        end_eval = min(n, (k + 1) * bsize)
        train_slice = slice(0, end_train)
        eval_slice = slice(start_eval, end_eval)
        # Fit strictly on prefix [0, end_train): never sees eval or future rewards.
        model = fit_fn(
            feats[train_slice],
            arms[train_slice],
            rewards[train_slice],
            pi_chosen[train_slice],
        )
        # Compute and commit pre-readout scores BEFORE touching rewards[eval_slice].
        preds = np.asarray(score_fn(model, feats[eval_slice]), dtype=np.float64)
        if preds.shape != (end_eval - start_eval,):
            raise ContractError("score_fn must return one finite float per evaluation item")
        eval_tick = int(t_arr[start_eval])
        comm = commit_frozen_scores(
            s,
            gen,
            eval_tick,
            preds,
            model_tag=model_tag,
            tie_break_seed_id=tie_break_seed_id,
        )
        # Verify commitment immediately before reading outcomes for this block.
        verify_frozen_scores(
            comm,
            s,
            gen,
            eval_tick,
            preds,
            model_tag=model_tag,
            tie_break_seed_id=tie_break_seed_id,
        )
        y_eval = rewards[eval_slice]
        a_eval = arms[eval_slice]
        p_eval = pi_chosen[eval_slice]
        g_eval = ((2.0 * y_eval - 1.0) * (2.0 * a_eval - 1.0)) / (2.0 * p_eval)
        records.append(
            {
                "block": k,
                "train_end_exclusive": end_train,
                "eval_start": start_eval,
                "eval_end_exclusive": end_eval,
                "eval_first_tick": eval_tick,
                "commitment_digest": comm.digest,
                "self_sample_overlap": 0,
                "future_fold_overlap": 0,
                "mean_gamma": float(np.mean(g_eval)),
                "pred_gamma_corr_num": float(np.sum(np.sign(preds) * g_eval)),
            }
        )
        all_scores.extend(float(v) for v in preds.tolist())
        all_gammas.extend(float(v) for v in g_eval.tolist())
        all_eval_idx.extend(range(start_eval, end_eval))

    arr_s = np.asarray(all_scores, dtype=np.float64)
    arr_g = np.asarray(all_gammas, dtype=np.float64)
    decisions = np.where(arr_s > 0.0, 1.0, np.where(arr_s < 0.0, 0.0, 0.5))
    return {
        "scope": s,
        "generation": gen,
        "mode": "prefix_only",
        "block_size": bsize,
        "n_blocks_scored": len(records),
        "n_eval": int(arr_s.size),
        "self_sample_overlap": 0,
        "future_fold_overlap": 0,
        "mean_signed_value": float(np.mean(decisions * arr_g)),
        "mean_gamma": float(np.mean(arr_g)),
        "blocks": records,
    }


def cross_fitted_bayes_value_r1_r2(
    fold_a_contexts: Sequence[int],
    fold_a_arm: Any,
    fold_a_reward: Any,
    fold_a_propensity: Any,
    fold_b_contexts: Sequence[int],
    fold_b_arm: Any,
    fold_b_reward: Any,
    fold_b_propensity: Any,
    *,
    coarse_key_fn: Any,
    fine_key_fn: Any,
    coarse_weights: Mapping[Any, float] | None = None,
    min_propensity: float = DEFAULT_MIN_PROPENSITY,
    require_fixed_pi: bool = True,
    tie_tau: float = 0.5,
    fold_a_ticks: Sequence[int] | None = None,
    fold_b_ticks: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Paired R1 cross-fitted Bayes value point estimate and R2 strict lower bound (RQ-04).

    R1 uses ``tau = 1/2`` randomized tie handling in fold-A decisions:
    ``g = 1 if S > 0, tau if S == 0, 0 if S < 0``, evaluated on independent
    fold-B centered HT pseudo-outcomes ``Gamma_t``.
    R2 subtracts ``sum_z q_z / sqrt(e * n_z^A)`` to remain conservative even on
    same-sign heterogeneous nulls where R1 can have positive bias (U1-C22).
    """
    if not (math.isfinite(float(tie_tau)) and 0.0 <= float(tie_tau) <= 1.0):
        raise ContractError("tie_tau must lie in [0, 1]")
    if fold_a_ticks is not None and fold_b_ticks is not None:
        ta = np.asarray(fold_a_ticks)
        tb = np.asarray(fold_b_ticks)
        if ta.size and tb.size and int(np.max(ta)) >= int(np.min(tb)):
            raise ContractError("fold_a_ticks must strictly precede fold_b_ticks (prefix-only)")

    aa = _strict_bit_array(fold_a_arm, "fold_a_arm")
    ya = _strict_bit_array(fold_a_reward, "fold_a_reward")
    ab = _strict_bit_array(fold_b_arm, "fold_b_arm")
    yb = _strict_bit_array(fold_b_reward, "fold_b_reward")
    if aa.shape != ya.shape or len(fold_a_contexts) != aa.size:
        raise ContractError("fold A arrays must share identical length")
    if ab.shape != yb.shape or len(fold_b_contexts) != ab.size:
        raise ContractError("fold B arrays must share identical length")
    pia, _ = _checked_propensity_array(
        aa, fold_a_propensity, min_propensity=min_propensity, require_fixed_pi=require_fixed_pi
    )
    pib, _ = _checked_propensity_array(
        ab, fold_b_propensity, min_propensity=min_propensity, require_fixed_pi=require_fixed_pi
    )
    _validate_inverse_propensity_sums(pia)
    _validate_inverse_propensity_sums(pib)
    ga = ((2.0 * ya - 1.0) * (2.0 * aa - 1.0)) / (2.0 * pia)
    gb = ((2.0 * yb - 1.0) * (2.0 * ab - 1.0)) / (2.0 * pib)

    coarse_sum: dict[Any, float] = {}
    coarse_cnt: dict[Any, int] = {}
    fine_sum: dict[Any, float] = {}
    fine_cnt: dict[Any, int] = {}
    for x, gval in zip(fold_a_contexts, ga.tolist()):
        z = coarse_key_fn(int(x))
        c = fine_key_fn(int(x))
        coarse_sum[z] = coarse_sum.get(z, 0.0) + float(gval)
        coarse_cnt[z] = coarse_cnt.get(z, 0) + 1
        fine_sum[c] = fine_sum.get(c, 0.0) + float(gval)
        fine_cnt[c] = fine_cnt.get(c, 0) + 1

    def _rule(total: float) -> float:
        if total > 1e-12:
            return 1.0
        if total < -1e-12:
            return 0.0
        return float(tie_tau)

    diffs = np.empty(ab.size, dtype=np.float64)
    g_fine_vals = np.empty(ab.size, dtype=np.float64)
    g_coarse_vals = np.empty(ab.size, dtype=np.float64)
    empty_fine_fallbacks = 0
    empty_coarse_fallbacks = 0
    for i, x in enumerate(fold_b_contexts):
        z = coarse_key_fn(int(x))
        c = fine_key_fn(int(x))
        if z in coarse_cnt:
            gz = _rule(coarse_sum[z])
        else:
            gz = 0.0
            empty_coarse_fallbacks += 1
        if c in fine_cnt:
            gf = _rule(fine_sum[c])
        else:
            gf = gz
            empty_fine_fallbacks += 1
        g_fine_vals[i] = gf
        g_coarse_vals[i] = gz
        diffs[i] = gf - gz

    terms = diffs * gb
    v_r1 = float(np.mean(terms))
    se_r1 = float(np.std(terms, ddof=1) / math.sqrt(ab.size)) if ab.size > 1 else None
    if coarse_weights is None:
        n_a = float(aa.size)
        q_map = {z: cnt / n_a for z, cnt in coarse_cnt.items()}
        for x in fold_b_contexts:
            z = coarse_key_fn(int(x))
            if z not in q_map:
                q_map[z] = 1.0 / max(1, ab.size)
        q_tot = sum(q_map.values())
        q_map = {z: v / q_tot for z, v in q_map.items()}
    else:
        q_map = {z: float(v) for z, v in coarse_weights.items()}
        if any(not math.isfinite(v) or v < 0.0 for v in q_map.values()):
            raise ContractError("coarse_weights must be finite and >= 0")

    r2_defined = True
    r2_penalty = 0.0
    for z, qz in q_map.items():
        if qz == 0.0:
            continue
        nz = coarse_cnt.get(z, 0)
        if nz <= 0:
            r2_defined = False
            r2_penalty = float("inf")
            break
        r2_penalty += qz / math.sqrt(math.e * nz)

    v_r2_lb = (v_r1 - r2_penalty) if r2_defined else None
    return {
        "rule": "R1_primary_R2_strict_lower_bound",
        "tie_tau": float(tie_tau),
        "n_fold_a": int(aa.size),
        "n_fold_b": int(ab.size),
        "V_hat_R1": v_r1,
        "se_R1": se_r1,
        "R2_defined": r2_defined,
        "R2_penalty": r2_penalty if r2_defined else None,
        "V_hat_R2_lb": v_r2_lb,
        "R3_note": "realized_gain_only_not_oracle_bayes_value",
        "empty_fine_fallbacks": empty_fine_fallbacks,
        "empty_coarse_fallbacks": empty_coarse_fallbacks,
    }


def ope_censoring_interval(
    v_lo_est: float,
    v_hi_est: float,
    n: int,
    min_propensity: float,
    *,
    delta: float = 0.05,
) -> dict[str, Any]:
    """OPE censoring interval ``[V_lo - r, V_hi + r]`` per U3-C39."""
    total = _strict_nonneg_int(n, "n")
    if total < 1:
        raise ContractError("n must be >= 1")
    if not (
        math.isfinite(float(v_lo_est))
        and math.isfinite(float(v_hi_est))
        and float(v_lo_est) <= float(v_hi_est)
    ):
        raise ContractError("v_lo_est and v_hi_est must be finite with v_lo_est <= v_hi_est")
    if not (math.isfinite(float(min_propensity)) and 0.0 < float(min_propensity) <= 0.5):
        raise ContractError("min_propensity must lie in (0, 0.5]")
    if not (math.isfinite(float(delta)) and 0.0 < float(delta) < 1.0):
        raise ContractError("delta must lie strictly in (0, 1)")
    radius = (1.0 / float(min_propensity)) * math.sqrt(math.log(2.0 / float(delta)) / (2.0 * total))
    return {
        "lo": float(v_lo_est) - radius,
        "hi": float(v_hi_est) + radius,
        "radius": radius,
        "n": total,
        "min_propensity": float(min_propensity),
        "delta": float(delta),
    }


class DelayedFeedbackLedger:
    """Issue-order delayed-feedback ledger with 8 fail-closed rejection states (G05, U1-C29)."""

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
        self._events: dict[int, DelayedProbeEvent] = {}
        self._commits: dict[int, str] = {}
        self._order: list[int] = []
        self._resolved: dict[int, FeedbackEvent] = {}
        self._resolved_ticks: dict[int, int] = {}
        self._censored: dict[int, CensorEvent] = {}
        self._cancelled: set[int] = set()
        self._last_t = -1
        self.counters: dict[str, int] = {
            "issued": 0,
            "applied": 0,
            "censored": 0,
            "withdrawn": 0,
            **{k: 0 for k in REJECTED_EVENT_STATES},
        }

    def issue(self, event: DelayedProbeEvent | Mapping[str, Any], rng_state_id: str) -> str:
        """Issue one probe after verifying DTO purity and pre-readout propensity commitment."""
        ev = (
            event
            if type(event) is DelayedProbeEvent
            else DelayedProbeEvent.from_mapping(
                event,
                min_propensity=self.min_propensity,
                require_fixed_pi=self.require_fixed_pi,
            )
        )
        if ev.scope != self.scope:
            raise ContractError(f"probe scope {ev.scope!r} != ledger scope {self.scope!r}")
        if ev.generation != self.generation:
            raise ContractError(
                f"probe generation {ev.generation} != ledger generation {self.generation}"
            )
        validate_logged_propensity_pair(
            ev.propensity,
            min_propensity=self.min_propensity,
            require_fixed_pi=self.require_fixed_pi,
        )
        verify_probe_event_commit(
            ev,
            rng_state_id,
            min_propensity=self.min_propensity,
            require_fixed_pi=self.require_fixed_pi,
        )
        if ev.t <= self._last_t:
            raise ContractError(f"probe issue index t={ev.t} must exceed previous {self._last_t}")
        self._last_t = ev.t
        self._events[ev.t] = ev
        self._commits[ev.t] = ev.propensity_commit
        self._order.append(ev.t)
        self.counters["issued"] += 1
        return ev.propensity_commit

    def cancel(self, t: int) -> str:
        """Withdraw an open probe before feedback arrives."""
        tick = _strict_nonneg_int(t, "t")
        if tick not in self._events:
            self.counters["unknown"] += 1
            return "unknown"
        if tick in self._resolved or tick in self._censored or tick in self._cancelled:
            self.counters["closed"] += 1
            return "closed"
        self._cancelled.add(tick)
        self.counters["withdrawn"] += 1
        return "withdrawn"

    def receive(self, feedback: FeedbackEvent | Mapping[str, Any], *, arrival_tick: int) -> str:
        """Accept or reject one feedback event without mutating prefix on rejection."""
        now = _strict_nonneg_int(arrival_tick, "arrival_tick")
        fb = (
            feedback
            if type(feedback) is FeedbackEvent
            else FeedbackEvent.from_mapping(feedback)
        )
        if fb.scope != self.scope:
            self.counters["foreign"] += 1
            return "foreign"
        if fb.generation != self.generation:
            self.counters["stale"] += 1
            return "stale"
        if fb.t not in self._events:
            self.counters["unknown"] += 1
            return "unknown"
        if fb.t in self._cancelled:
            self.counters["cancelled"] += 1
            return "cancelled"
        if fb.t in self._resolved:
            self.counters["duplicate"] += 1
            return "duplicate"
        if fb.t in self._censored:
            self.counters["closed"] += 1
            return "closed"
        ev = self._events[fb.t]
        if now < ev.due:
            self.counters["early"] += 1
            return "early"
        if now > ev.expiry:
            self.counters["late"] += 1
            return "late"
        self._resolved[fb.t] = fb
        self._resolved_ticks[fb.t] = now
        self.counters["applied"] += 1
        return "applied"

    def sweep(self, now_tick: int) -> list[CensorEvent]:
        """Close every open probe past ``expiry`` with a ``CensorEvent``."""
        now = _strict_nonneg_int(now_tick, "now_tick")
        emitted: list[CensorEvent] = []
        for t in self._order:
            if t in self._resolved or t in self._censored or t in self._cancelled:
                continue
            if now > self._events[t].expiry:
                cev = CensorEvent(scope=self.scope, generation=self.generation, t=t)
                self._censored[t] = cev
                self.counters["censored"] += 1
                emitted.append(cev)
        return emitted

    def complete_prefix(self) -> list[tuple[DelayedProbeEvent, FeedbackEvent]]:
        """Return maximal contiguous resolved prefix strictly in issue order."""
        out: list[tuple[DelayedProbeEvent, FeedbackEvent]] = []
        for t in self._order:
            if t in self._resolved:
                out.append((self._events[t], self._resolved[t]))
            else:
                break
        return out

    def issue_order_resolved(self) -> list[tuple[DelayedProbeEvent, FeedbackEvent]]:
        """Return all resolved pairs sorted by ascending issue index ``t``."""
        return [
            (self._events[t], self._resolved[t])
            for t in self._order
            if t in self._resolved
        ]

    def censoring_stats(self) -> dict[str, Any]:
        issued = self.counters["issued"]
        applied = self.counters["applied"]
        censored = self.counters["censored"]
        withdrawn = self.counters["withdrawn"]
        pending = issued - applied - censored - withdrawn
        lags = [
            self._resolved_ticks[t] - self._events[t].due
            for t in self._order
            if t in self._resolved
        ]
        return {
            "issued": issued,
            "applied": applied,
            "censored": censored,
            "withdrawn": withdrawn,
            "pending": pending,
            "complete_prefix_len": len(self.complete_prefix()),
            "censor_rate": (censored / issued) if issued > 0 else 0.0,
            "pending_rate": (pending / issued) if issued > 0 else 0.0,
            "max_observed_lag": max(lags) if lags else None,
            "mean_observed_lag": (sum(lags) / len(lags)) if lags else None,
            "rejected": {k: self.counters[k] for k in REJECTED_EVENT_STATES},
        }

    def interim_worst_case_stats(
        self,
        char_values: Mapping[int, float] | None = None,
        *,
        signed_direction: int = 1,
        mode: str = "worst",
        M: int = 1,
        delta_fa: float = 0.05,
    ) -> dict[str, Any]:
        """Interim decision summary; permits ONLY ``worst`` (never ``avail``, U1-C29)."""
        if mode != "worst":
            raise ContractError(
                f"interim mode {mode!r} forbidden under delayed censoring; only 'worst' allowed (U1-C29)"
            )
        if isinstance(signed_direction, (bool, np.bool_)) or signed_direction not in (-1, 1):
            raise ContractError("signed_direction must be strictly -1 or +1")
        n = len(self._order)
        if n == 0:
            return {"mode": "worst", "n": 0, "k_plus": 0, "threshold": 1, "rejected": False}
        k_plus = 0
        for t in self._order:
            ev = self._events[t]
            if t not in self._resolved:
                # Pending/censored/withdrawn imputed strictly as -1 (worst case).
                continue
            fb = self._resolved[t]
            a_bit = 1 if ev.action == "c" else 0
            chi = 1.0 if char_values is None else float(char_values[t])
            gamma = (2.0 * fb.bit - 1.0) * (2.0 * a_bit - 1.0)
            term = signed_direction * chi * gamma
            if term > 0.0:
                k_plus += 1
        u_val = exact_binomial_two_sided_threshold(n, M, delta_fa)
        # Convert two-sided |2*k - n| >= u to one-sided k >= ceil((n + u)/2).
        k_thresh = (n + u_val + 1) // 2
        return {
            "mode": "worst",
            "n": n,
            "n_resolved": self.counters["applied"],
            "n_imputed_minus_one": n - self.counters["applied"],
            "k_plus": k_plus,
            "k_threshold": k_thresh,
            "rejected": bool(k_plus >= k_thresh),
        }


def flag_completion_order_dependence(
    issue_ticks: Sequence[int],
    completion_ticks: Sequence[int],
    rewards: Any,
    *,
    chosen_arm: Any | None = None,
    alpha: float = 0.01,
) -> dict[str, Any]:
    """Audit diagnostic flagging outcome- or arm-dependent completion order."""
    it = np.asarray(issue_ticks, dtype=np.int64)
    ct = np.asarray(completion_ticks, dtype=np.int64)
    y = _strict_bit_array(rewards, "rewards")
    if it.ndim != 1 or ct.ndim != 1 or it.shape != ct.shape or it.shape != y.shape:
        raise ContractError("issue_ticks, completion_ticks, and rewards must share 1-D length")
    if it.size < 4:
        raise ContractError("need at least 4 samples to audit completion-order dependence")
    if np.any(ct < it):
        raise ContractError("completion_tick must be >= issue_tick")
    lags = (ct - it).astype(np.float64)
    comp_order = np.argsort(ct, kind="stable")
    issue_order = np.argsort(it, kind="stable")
    inversions = int(np.count_nonzero(comp_order != issue_order))
    inv_rate = inversions / float(it.size)

    def _welch_z(g1: np.ndarray, g0: np.ndarray) -> tuple[float, float, float]:
        if g1.size < 2 or g0.size < 2:
            return 0.0, 0.0, 1.0
        m1, m0 = float(np.mean(g1)), float(np.mean(g0))
        diff = m1 - m0
        v = float(np.var(g1, ddof=1) / g1.size + np.var(g0, ddof=1) / g0.size)
        if v <= 0.0:
            return diff, 0.0, 1.0
        z = diff / math.sqrt(v)
        p = math.erfc(abs(z) / math.sqrt(2.0))
        return diff, z, p

    diff_y, z_y, p_y = _welch_z(lags[y == 1], lags[y == 0])
    diff_a, z_a, p_a = (0.0, 0.0, 1.0)
    if chosen_arm is not None:
        a = _strict_bit_array(chosen_arm, "chosen_arm")
        if a.shape != y.shape:
            raise ContractError("chosen_arm must match rewards length")
        diff_a, z_a, p_a = _welch_z(lags[a == 1], lags[a == 0])

    # Flag if either outcome- or arm-dependent lag difference is significant (Bonferroni /2).
    flagged = bool((p_y <= alpha / 2.0) or (chosen_arm is not None and p_a <= alpha / 2.0))
    return {
        "flagged": flagged,
        "alpha": float(alpha),
        "n": int(it.size),
        "mean_delay_y1": float(np.mean(lags[y == 1])) if np.any(y == 1) else None,
        "mean_delay_y0": float(np.mean(lags[y == 0])) if np.any(y == 0) else None,
        "delay_diff_y1_minus_y0": diff_y,
        "z_outcome_delay": z_y,
        "p_outcome_delay": p_y,
        "delay_diff_arm1_minus_arm0": diff_a if chosen_arm is not None else None,
        "z_arm_delay": z_a if chosen_arm is not None else None,
        "p_arm_delay": p_a if chosen_arm is not None else None,
        "order_mismatch_rate": inv_rate,
    }


def compare_delay_modes_diagnostic(
    terms: Sequence[int] | np.ndarray,
    available_mask: Sequence[bool] | np.ndarray,
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Read-only diagnostic contrasting ``avail``, ``complete``, and ``worst`` (U1-C29)."""
    t_arr = np.asarray(terms, dtype=np.int64)
    a_arr = np.asarray(available_mask, dtype=bool)
    if t_arr.ndim != 1 or a_arr.shape != t_arr.shape or t_arr.size == 0:
        raise ContractError("terms and available_mask must share nonempty 1-D shape")
    if not np.all((t_arr == 1) | (t_arr == -1)):
        raise ContractError("terms must be strictly in {-1, +1}")
    n = int(t_arr.size)
    na = int(np.count_nonzero(a_arr))
    ka = int(np.count_nonzero((t_arr == 1) & a_arr))
    kc = int(np.count_nonzero(t_arr == 1))

    def _rej(k: int, m: int) -> bool:
        if m == 0:
            return False
        # One-sided exact sign test at alpha: P(Bin(m, 0.5) >= k) <= alpha.
        return _binom_sf(k - 1, m, 0.5) <= alpha

    return {
        "n": n,
        "n_available": na,
        "available_fraction": na / float(n),
        "avail_rejected": _rej(ka, na),
        "complete_rejected": _rej(kc, n),
        "worst_rejected": _rej(ka, n),
    }


def _walsh_order2plus_matrix(d: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(HI_masks, CH[2^d, M], ZC[2^d, d+1])`` using bit 1 -> +1 sign convention."""
    dim = _strict_nonneg_int(d, "d")
    if dim < 2 or dim > 10:
        raise ContractError("exact Walsh table requires 2 <= d <= 10")
    ncell = 1 << dim
    cells = np.arange(ncell, dtype=np.int64)
    bits = ((cells[:, None] >> np.arange(dim)[None, :]) & 1).astype(np.float64)
    xt = bits * 2.0 - 1.0
    zc = np.concatenate([np.ones((ncell, 1), dtype=np.float64), xt], axis=1)
    masks = [m for m in range(ncell) if m.bit_count() >= 2]
    hi = np.asarray(masks, dtype=np.int64)
    ch = np.empty((ncell, hi.size), dtype=np.float64)
    for j, mask in enumerate(masks):
        parity = np.ones(ncell, dtype=np.float64)
        for bit in range(dim):
            if (mask >> bit) & 1:
                parity *= xt[:, bit]
        ch[:, j] = parity
    return hi, ch, zc


def _fold_counts_and_gamma(
    contexts: np.ndarray,
    arms: np.ndarray,
    rewards: np.ndarray,
    ncell: int,
) -> tuple[np.ndarray, np.ndarray]:
    gamma = two_arm_integer_weights(arms, rewards).astype(np.float64)
    n_cnt = np.bincount(contexts, minlength=ncell).astype(np.float64)
    g_sum = np.bincount(contexts, weights=gamma, minlength=ncell).astype(np.float64)
    return n_cnt, g_sum


def s1res_test(
    fold_f_ctx: Any,
    fold_f_arm: Any,
    fold_f_rew: Any,
    fold_h_ctx: Any,
    fold_h_arm: Any,
    fold_h_rew: Any,
    *,
    d: int = 6,
    alpha: float = 0.05,
    eps: float = 1e-9,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Conditional additive-residual test ``S1res`` (U1-C25)."""
    hi, ch, zc = _walsh_order2plus_matrix(d)
    ncell = 1 << d
    xf = np.asarray(fold_f_ctx, dtype=np.int64)
    xh = np.asarray(fold_h_ctx, dtype=np.int64)
    if np.any((xf < 0) | (xf >= ncell)) or np.any((xh < 0) | (xh >= ncell)):
        raise ContractError("context index out of range [0, 2^d)")
    nf, gf = _fold_counts_and_gamma(xf, fold_f_arm, fold_f_rew, ncell)
    nh, gh = _fold_counts_and_gamma(xh, fold_h_arm, fold_h_rew, ncell)

    def _resid(n_cnt: np.ndarray, g_sum: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gram = (zc * n_cnt[:, None]).T @ zc
        bm = (zc * n_cnt[:, None]).T @ ch
        theta = np.linalg.pinv(gram) @ bm
        num = (g_sum @ ch) - (g_sum @ zc) @ theta
        den = float(np.sum(n_cnt)) - np.sum(theta * bm, axis=0)
        return num, den

    num_f, den_f = _resid(nf, gf)
    valid_f = den_f > eps
    if not np.any(valid_f):
        return {
            "test": "S1res",
            "untestable": True,
            "rejected": False,
            "selected_mask": None,
            "selected_sign": None,
            "W": 0.0,
            "V_r": 0.0,
        }
    z_f = np.where(valid_f, np.abs(num_f) / np.sqrt(np.clip(den_f, eps, None)), -1.0)
    sel_col = learner_seeded_tie_break(z_f, rng) if rng is not None else int(np.argmax(z_f))
    sgn = 1.0 if num_f[sel_col] >= 0.0 else -1.0
    num_h, den_h = _resid(nh, gh)
    w_val = float(sgn * num_h[sel_col])
    v_val = float(den_h[sel_col])
    ln_inv = math.log(1.0 / float(alpha))
    untestable = bool(v_val <= eps)
    rej = (not untestable) and (w_val > 0.0) and (w_val * w_val >= 2.0 * v_val * ln_inv)
    return {
        "test": "S1res",
        "untestable": untestable,
        "rejected": bool(rej),
        "selected_mask": int(hi[sel_col]),
        "selected_sign": int(sgn),
        "W": w_val,
        "V_r": v_val,
    }


def s1two_exact_test(
    fold_f_ctx: Any,
    fold_f_arm: Any,
    fold_f_rew: Any,
    fold_h_ctx: Any,
    fold_h_arm: Any,
    fold_h_rew: Any,
    *,
    d: int = 6,
    alpha: float = 0.05,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Two-arm exact binomial ``S1two_exact`` (valid under uniform ``P`` only, U1-C27)."""
    hi, ch, _ = _walsh_order2plus_matrix(d)
    ncell = 1 << d
    xf = np.asarray(fold_f_ctx, dtype=np.int64)
    xh = np.asarray(fold_h_ctx, dtype=np.int64)
    _, gf = _fold_counts_and_gamma(xf, fold_f_arm, fold_f_rew, ncell)
    nh_cnt, gh = _fold_counts_and_gamma(xh, fold_h_arm, fold_h_rew, ncell)
    bh = gf @ ch
    sel_col = (
        learner_seeded_tie_break(np.abs(bh), rng) if rng is not None else int(np.argmax(np.abs(bh)))
    )
    sgn = 1.0 if bh[sel_col] >= 0.0 else -1.0
    w_val = float(sgn * (ch[:, sel_col] @ gh))
    n_h = int(np.sum(nh_cnt))
    k_pos = int(np.rint((n_h + w_val) / 2.0))
    rej = bool(n_h > 0 and _binom_sf(k_pos - 1, n_h, 0.5) <= float(alpha))
    return {
        "test": "S1two_exact",
        "rejected": rej,
        "selected_mask": int(hi[sel_col]),
        "selected_sign": int(sgn),
        "W": w_val,
        "n_h": n_h,
    }


def s1phi_test(
    fold_f_ctx: Any,
    fold_f_arm: Any,
    fold_f_rew: Any,
    fold_h_ctx: Any,
    fold_h_arm: Any,
    fold_h_rew: Any,
    *,
    d: int = 6,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Standardized character test ``S1phi`` flagging deficient-support bits as ``UNIDENTIFIED``."""
    hi, _, zc = _walsh_order2plus_matrix(d)
    xt = zc[:, 1:]
    ncell = 1 << d
    xf = np.asarray(fold_f_ctx, dtype=np.int64)
    xh = np.asarray(fold_h_ctx, dtype=np.int64)
    nf, gf = _fold_counts_and_gamma(xf, fold_f_arm, fold_f_rew, ncell)
    _, gh = _fold_counts_and_gamma(xh, fold_h_arm, fold_h_rew, ncell)
    n_f = float(np.sum(nf))
    n_h = float(len(xh))
    mu = (nf @ xt) / n_f
    ok_bit = np.abs(mu) < 1.0 - 1e-12
    sd = np.sqrt(np.clip(1.0 - mu * mu, 1e-300, None))
    zs = np.where(ok_bit[None, :], (xt - mu[None, :]) / sd[None, :], 0.0)
    best_abs = -1.0
    best_sign = 1.0
    best_mask = None
    best_phi = None
    any_unident = False
    for mask in hi.tolist():
        bits = [i for i in range(d) if (mask >> i) & 1]
        if not bool(np.all(ok_bit[bits])):
            any_unident = True
            continue
        phi = np.prod(zs[:, bits], axis=1)
        est = float(phi @ gf)
        if abs(est) > best_abs:
            best_abs = abs(est)
            best_sign = 1.0 if est >= 0.0 else -1.0
            best_mask = int(mask)
            best_phi = phi
    if best_phi is None:
        return {
            "test": "S1phi",
            "status": "UNIDENTIFIED",
            "unident": True,
            "rejected": False,
            "selected_mask": None,
            "W": 0.0,
        }
    w_val = float(best_sign * (best_phi @ gh))
    rng_w = 2.0 * float(np.max(np.abs(best_phi)))
    ln_inv = math.log(1.0 / float(alpha))
    rej = (best_abs >= 0.0) and (w_val > 0.0) and (w_val * w_val >= rng_w * rng_w * n_h * ln_inv / 2.0)
    return {
        "test": "S1phi",
        "status": "UNIDENTIFIED" if any_unident else "TESTED",
        "unident": bool(any_unident),
        "rejected": bool(rej),
        "selected_mask": best_mask,
        "selected_sign": int(best_sign),
        "W": w_val,
    }


class NoFeedbackTwinEnv:
    """Paired zero-feedback environment emitting only ``CensorEvent`` closures after expiry."""

    def __init__(self, scope: str, generation: int = 0, *, require_fixed_pi: bool = True) -> None:
        self.ledger = DelayedFeedbackLedger(
            scope=scope,
            generation=generation,
            require_fixed_pi=require_fixed_pi,
        )

    def issue(self, event: DelayedProbeEvent | Mapping[str, Any], rng_state_id: str) -> str:
        return self.ledger.issue(event, rng_state_id)

    def advance_and_censor(self, now_tick: int) -> list[CensorEvent]:
        return self.ledger.sweep(now_tick)


def compare_with_no_feedback_twin(
    events: Sequence[DelayedProbeEvent],
    rng_state_ids: Sequence[str],
    feedbacks: Sequence[tuple[FeedbackEvent, int]],
    *,
    sweep_tick: int,
    min_propensity: float = DEFAULT_MIN_PROPENSITY,
    require_fixed_pi: bool = True,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compare real delayed-feedback run against paired zero-feedback twin environment."""
    if not events or len(events) != len(rng_state_ids):
        raise ContractError("events and rng_state_ids must be nonempty and equal length")
    scope = events[0].scope
    gen = events[0].generation
    real_ledger = DelayedFeedbackLedger(
        scope=scope,
        generation=gen,
        min_propensity=min_propensity,
        require_fixed_pi=require_fixed_pi,
    )
    twin = NoFeedbackTwinEnv(scope=scope, generation=gen, require_fixed_pi=require_fixed_pi)
    real_commits: list[str] = []
    twin_commits: list[str] = []
    for ev, rid in zip(events, rng_state_ids):
        real_commits.append(real_ledger.issue(ev, rid))
        twin_commits.append(twin.issue(ev, rid))
    for fb, arr in feedbacks:
        real_ledger.receive(fb, arrival_tick=arr)
    real_ledger.sweep(sweep_tick)
    twin.advance_and_censor(sweep_tick)
    real_stats = real_ledger.censoring_stats()
    twin_stats = twin.ledger.censoring_stats()
    twin_worst = twin.ledger.interim_worst_case_stats(mode="worst", delta_fa=alpha)
    twin_ope = ope_censoring_interval(-1.0, 1.0, len(events), min_propensity=min_propensity, delta=alpha)
    return {
        "n_issued": len(events),
        "identical_pre_readout_commits": (real_commits == twin_commits),
        "real": {
            "applied": real_stats["applied"],
            "censored": real_stats["censored"],
            "pending": real_stats["pending"],
            "complete_prefix_len": real_stats["complete_prefix_len"],
        },
        "no_feedback_twin": {
            "status": "NO_FEEDBACK_UNIDENTIFIED",
            "applied": twin_stats["applied"],
            "censored": twin_stats["censored"],
            "pending": twin_stats["pending"],
            "complete_prefix_len": twin_stats["complete_prefix_len"],
            "worst_case_rejected": twin_worst["rejected"],
            "ope_interval_vacuous": twin_ope,
        },
    }
