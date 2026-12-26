"""Research-only observation contracts and 7-identifier memo partitioning for games.

Nothing in the default ``direct``/``mlp`` path imports or enables this module,
and importing ``clipr_net`` does not import this module or ``torch``.

Two formal contracts are registered separately so bandit/stream learning signals
and policy/value self-play learning signals cannot be conflated:

:class:`SingleReadoutContract`
    Single-read delayed bandit/stream contract: one delayed binary outcome bit
    per issued tick, logged positive propensity, legal action mask, and no
    unread outcomes or policy/value trajectory targets.

:class:`SelfPlayContract`
    Policy/value game trajectory contract: legal action mask, legal-masked
    policy distribution summing to 1, terminal or delayed scalar outcome in
    ``value_range``, and no unread outcomes or unobserved sibling-branch rewards.

Memoization keys (:class:`GameMemoKey`) partition strictly across all seven
identifiers:

    ``(state_key, path_key, rng_key, rule_id, weights_sha256, generation, evaluator_id)``

where ``path_key`` carries the canonical move-order history when evaluation is
history-dependent (``None`` only for strictly Markov evaluation).
:class:`PartitionedGameCache` fails closed on missing or malformed identifiers,
cross-rule/weight/generation/evaluator binding mismatches, path-dependent state
aliasing, forbidden signal fields, and unobserved sibling-branch reward access.
When exact memoization is disabled (``enabled=False``), evaluation falls back
directly to the pure evaluator.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .cache import CacheCorrupt, _same
from .contract import ContractError

__all__ = [
    "CONTRACT_REGISTRY_SCHEMA",
    "FORBIDDEN_SIGNAL_FIELDS",
    "GAME_MEMO_KEY_SCHEMA",
    "KEY_FIELDS",
    "SELF_PLAY_SIGNAL_FIELDS",
    "SINGLE_READOUT_SIGNAL_FIELDS",
    "CachePartitionError",
    "ContractRegistry",
    "GameMemoKey",
    "GuardedGameEvaluator",
    "PartitionedGameCache",
    "SelfPlayContract",
    "SelfPlayStepSignal",
    "SiblingBranchGuard",
    "SingleReadoutContract",
    "SingleReadoutSignal",
    "UnobservedBranchError",
    "build_contract_evidence",
    "build_game_memo_key",
    "canonical_path_key",
    "canonical_rng_key",
    "default_game_contract_registry",
    "weights_digest",
]

CONTRACT_REGISTRY_SCHEMA = "clipr-game-contract-registry/1"
GAME_MEMO_KEY_SCHEMA = "clipr-game-memo-key/1"
KEY_FIELDS = (
    "state_key",
    "path_key",
    "rng_key",
    "rule_id",
    "weights_sha256",
    "generation",
    "evaluator_id",
)
SINGLE_READOUT_SIGNAL_FIELDS = frozenset(
    {
        "tick",
        "context",
        "legal_mask",
        "chosen_action",
        "propensity",
        "reward_bit",
        "release_tick",
        "observed_at_tick",
        "history_path",
    }
)
SELF_PLAY_SIGNAL_FIELDS = frozenset(
    {
        "game_id",
        "ply",
        "observation",
        "legal_mask",
        "policy_target",
        "outcome",
        "terminal_ply",
        "observed_at_ply",
        "observed_actions",
        "history_path",
    }
)
FORBIDDEN_SIGNAL_FIELDS = frozenset(
    {
        "unread_outcome",
        "unread_outcomes",
        "sibling_reward",
        "sibling_rewards",
        "unobserved_branch_reward",
        "unobserved_branch_rewards",
        "counterfactual_reward",
        "counterfactual_rewards",
        "future_outcome",
        "future_outcomes",
        "future_move",
        "future_moves",
        "oracle_value",
        "oracle_policy",
        "hidden_state",
        "true_sign",
        "true_mask",
        "change_point",
        "latent_label",
    }
)

_HEX_CHARS = frozenset("0123456789abcdef")
_SEP_FORBIDDEN = ("\x00", "\x1f")


class CachePartitionError(ContractError):
    """Raised when a memo key, cache binding, or path-partition invariant fails."""


class UnobservedBranchError(ContractError):
    """Raised on any attempt to attach, store, or read an unobserved branch reward."""


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _require_nonneg_int(value: Any, name: str) -> int:
    if not _is_strict_int(value):
        raise CachePartitionError(f"{name} must be a non-bool integer")
    out = int(value)
    if out < 0:
        raise CachePartitionError(f"{name} must be nonnegative")
    return out


def _require_pos_int(value: Any, name: str) -> int:
    out = _require_nonneg_int(value, name)
    if out < 1:
        raise CachePartitionError(f"{name} must be positive")
    return out


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ContractError(f"{name} must be a strict bool")
    return value


def _require_identifier(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise CachePartitionError(f"{name} must be a nonempty trimmed string")
    if any(ch in value for ch in _SEP_FORBIDDEN):
        raise CachePartitionError(f"{name} contains forbidden control separator")
    return value


def _require_sha256(value: Any, name: str = "weights_sha256") -> str:
    if not isinstance(value, str) or len(value) != 64 or any(ch not in _HEX_CHARS for ch in value):
        raise CachePartitionError(f"{name} must be a 64-character lowercase hex SHA-256")
    return value


def _require_nonempty_bytes(value: Any, name: str) -> bytes:
    if not isinstance(value, bytes) or len(value) == 0:
        raise CachePartitionError(f"{name} must be nonempty bytes")
    return value


def _len_prefixed(tag: bytes, payload: bytes) -> bytes:
    return tag + len(payload).to_bytes(8, "little") + payload


def _snapshot(value: Any) -> Any:
    """Deep-copy cached values and mark NumPy arrays read-only."""
    out = deepcopy(value)
    seen: set[int] = set()

    def _freeze(obj: Any) -> None:
        oid = id(obj)
        if oid in seen:
            return
        if isinstance(obj, np.ndarray):
            seen.add(oid)
            if obj.dtype.hasobject:
                for item in obj.flat:
                    _freeze(item)
            obj.setflags(write=False)
        elif isinstance(obj, np.void) and obj.dtype.hasobject and obj.dtype.names:
            seen.add(oid)
            for name in obj.dtype.names:
                _freeze(obj[name])
        elif isinstance(obj, Mapping):
            seen.add(oid)
            for v in obj.values():
                _freeze(v)
        elif isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray, range, memoryview)):
            seen.add(oid)
            for item in obj:
                _freeze(item)

    _freeze(out)
    return out


def _check_no_forbidden(obj: Any, where: str, _seen: set[int] | None = None) -> None:
    """Fail closed if any mapping key at any nesting depth is a forbidden signal field."""
    if _seen is None:
        _seen = set()
    oid = id(obj)
    if oid in _seen:
        return
    if isinstance(obj, Mapping):
        _seen.add(oid)
        for k, v in obj.items():
            if isinstance(k, str) and k in FORBIDDEN_SIGNAL_FIELDS:
                raise UnobservedBranchError(f"forbidden signal field {k!r} in {where}")
            _check_no_forbidden(v, where, _seen)
    elif isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray, range, memoryview)):
        _seen.add(oid)
        for item in obj:
            _check_no_forbidden(item, where, _seen)
    elif isinstance(obj, np.ndarray) and obj.dtype.hasobject:
        _seen.add(oid)
        for item in obj.flat:
            _check_no_forbidden(item, where, _seen)
    elif isinstance(obj, np.void) and obj.dtype.hasobject and obj.dtype.names:
        _seen.add(oid)
        for name in obj.dtype.names:
            _check_no_forbidden(obj[name], where, _seen)


def _check_branch_rewards(
    obj: Any,
    observed_action: int | None,
    where: str,
    _seen: set[int] | None = None,
) -> None:
    """Fail closed if any nested mapping exposes unobserved branch_rewards."""
    if _seen is None:
        _seen = set()
    oid = id(obj)
    if oid in _seen:
        return
    if isinstance(obj, Mapping):
        _seen.add(oid)
        for k, v in obj.items():
            if isinstance(k, str) and k == "branch_rewards":
                if not isinstance(v, Mapping):
                    raise UnobservedBranchError(
                        f"non-mapping branch_rewards exposes unobserved sibling-branch rewards in {where}"
                    )
                if observed_action is None:
                    if len(v) > 0:
                        raise UnobservedBranchError(
                            f"unscoped branch_rewards exposes unobserved branch rewards in {where}"
                        )
                elif any(not _is_strict_int(a) or int(a) != observed_action for a in v):
                    raise UnobservedBranchError(
                        f"cached output exposes unobserved sibling-branch rewards in {where}"
                    )
            _check_branch_rewards(v, observed_action, where, _seen)
    elif isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray, range, memoryview)):
        _seen.add(oid)
        for item in obj:
            _check_branch_rewards(item, observed_action, where, _seen)
    elif isinstance(obj, np.ndarray) and obj.dtype.hasobject:
        _seen.add(oid)
        for item in obj.flat:
            _check_branch_rewards(item, observed_action, where, _seen)
    elif isinstance(obj, np.void) and obj.dtype.hasobject and obj.dtype.names:
        _seen.add(oid)
        for name in obj.dtype.names:
            _check_branch_rewards(obj[name], observed_action, where, _seen)


def _check_legal_mask(mask: Any, actions: int) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.shape != (actions,) or arr.dtype != np.bool_:
        raise ContractError(f"legal_mask must be bool vector of shape ({actions},)")
    if not arr.any():
        raise ContractError("legal_mask must have at least one legal action")
    out = arr.copy()
    out.setflags(write=False)
    return out


def _check_array(value: Any, shape: tuple[int, ...], dtype_name: str, name: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.shape != shape:
        raise ContractError(f"{name} shape {arr.shape} != {shape}")
    if arr.dtype != np.dtype(dtype_name):
        raise ContractError(f"{name} dtype {arr.dtype} != {dtype_name}")
    if arr.dtype.kind == "f" and not np.isfinite(arr).all():
        raise ContractError(f"{name} contains non-finite values")
    out = arr.copy()
    out.setflags(write=False)
    return out


def _validate_prob(value: Any, min_propensity: float, name: str = "propensity") -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (float, int, np.floating, np.integer)):
        raise ContractError(f"{name} must be a real float")
    p = float(value)
    if not (math.isfinite(p) and min_propensity <= p <= 1.0 and math.isfinite(1.0 / p)):
        raise ContractError(f"{name} {p!r} outside [{min_propensity}, 1.0] or non-finite inverse")
    return p


def _normalize_action_seq(seq: Sequence[int], actions: int | None, name: str) -> tuple[int, ...]:
    if isinstance(seq, (str, bytes, bytearray)):
        raise ContractError(f"{name} must be a sequence of integer actions")
    out = []
    for item in seq:
        a = _require_nonneg_int(item, name)
        if actions is not None and a >= actions:
            raise ContractError(f"{name} action {a} outside [0, {actions})")
        out.append(a)
    return tuple(out)


def canonical_path_key(history: Sequence[int]) -> bytes:
    """Encode an action history sequence into deterministic, injective bytes."""
    moves = _normalize_action_seq(history, None, "history")
    header = b"P" + len(moves).to_bytes(8, "little")
    body = b"".join(int(m).to_bytes(8, "little") for m in moves)
    return header + body


def canonical_rng_key(seed: int, stream_id: str = "default", draw_index: int = 0) -> bytes:
    """Encode ``(stream_id, seed, draw_index)`` into canonical non-empty RNG bytes."""
    sid = _require_identifier(stream_id, "stream_id").encode("utf-8")
    s_val = _require_nonneg_int(seed, "seed")
    d_val = _require_nonneg_int(draw_index, "draw_index")
    return (
        b"R"
        + _len_prefixed(b"S", sid)
        + _len_prefixed(b"E", str(s_val).encode("ascii"))
        + _len_prefixed(b"D", str(d_val).encode("ascii"))
    )


def weights_digest(payload: bytes | Mapping[str, Any] | np.ndarray) -> str:
    """Return a deterministic lowercase 64-hex SHA-256 over weights bytes or arrays."""
    h = hashlib.sha256(b"clipr-weights/1\x00")
    if isinstance(payload, bytes):
        h.update(_len_prefixed(b"B", payload))
    elif isinstance(payload, np.ndarray):
        if payload.dtype.hasobject or payload.dtype.fields is not None or payload.dtype.kind not in "biufc":
            raise CachePartitionError("weights array requires a primitive numeric/bool dtype")
        arr = np.ascontiguousarray(payload)
        h.update(_len_prefixed(b"T", f"{arr.dtype.str}{arr.shape}".encode("ascii")))
        h.update(_len_prefixed(b"A", arr.tobytes(order="C")))
    elif isinstance(payload, Mapping):
        for key in sorted(payload.keys()):
            if not isinstance(key, str):
                raise CachePartitionError("weights mapping keys must be strings")
            val = payload[key]
            h.update(_len_prefixed(b"K", key.encode("utf-8")))
            if hasattr(val, "detach"):
                val = val.detach().cpu().numpy()
            if isinstance(val, np.ndarray):
                arr = np.ascontiguousarray(val)
                if arr.dtype.hasobject or arr.dtype.fields is not None or arr.dtype.kind not in "biufc":
                    raise CachePartitionError(f"weights entry {key!r} requires primitive dtype")
                h.update(_len_prefixed(b"T", f"{arr.dtype.str}{arr.shape}".encode("ascii")))
                h.update(_len_prefixed(b"A", arr.tobytes(order="C")))
            elif isinstance(val, bytes):
                h.update(_len_prefixed(b"B", val))
            else:
                raise CachePartitionError(f"unsupported weights entry type {type(val).__name__}")
    else:
        raise CachePartitionError(f"unsupported weights payload type {type(payload).__name__}")
    return h.hexdigest()


@dataclass(frozen=True)
class SingleReadoutSignal:
    """Learning signal DTO for a single delayed bandit/stream readout."""

    tick: int
    context: np.ndarray
    legal_mask: np.ndarray
    chosen_action: int
    propensity: float
    reward_bit: int | None = None
    release_tick: int | None = None
    observed_at_tick: int | None = None
    history_path: tuple[int, ...] | None = None


@dataclass(frozen=True)
class SelfPlayStepSignal:
    """Learning signal DTO for one policy/value self-play trajectory step."""

    game_id: str
    ply: int
    observation: np.ndarray
    legal_mask: np.ndarray
    policy_target: np.ndarray
    outcome: float | None = None
    terminal_ply: int | None = None
    observed_at_ply: int | None = None
    observed_actions: tuple[int, ...] = ()
    history_path: tuple[int, ...] | None = None


@dataclass(frozen=True)
class SingleReadoutContract:
    """Formal contract for single-read delayed bandit/stream experiments."""

    contract_id: str
    actions: int
    delay: int
    input_shape: tuple[int, ...]
    input_dtype: str = "float32"
    min_propensity: float = 1e-6
    history_dependent: bool = False
    contract_kind: str = "single_readout"
    feedback_cardinality: int = 1
    allows_unread_outcomes: bool = False
    allows_policy_vector: bool = False
    allows_value_target: bool = False

    def __post_init__(self) -> None:
        _require_identifier(self.contract_id, "contract_id")
        if self.contract_kind != "single_readout":
            raise ContractError("SingleReadoutContract contract_kind must be 'single_readout'")
        actions = _require_pos_int(self.actions, "actions")
        delay = _require_nonneg_int(self.delay, "delay")
        shape = tuple(_require_pos_int(s, "input_shape") for s in self.input_shape)
        if not shape:
            raise ContractError("input_shape must be nonempty")
        if np.dtype(self.input_dtype).kind not in "biuf":
            raise ContractError("input_dtype must be numeric or bool")
        min_p = _validate_prob(self.min_propensity, 1e-12, "min_propensity")
        hist = _require_bool(self.history_dependent, "history_dependent")
        if _require_pos_int(self.feedback_cardinality, "feedback_cardinality") != 1:
            raise ContractError("SingleReadoutContract allows strictly one delayed bit per tick")
        if self.allows_unread_outcomes is not False:
            raise ContractError("SingleReadoutContract forbids unread outcomes")
        if self.allows_policy_vector is not False or self.allows_value_target is not False:
            raise ContractError("SingleReadoutContract forbids self-play policy/value targets")
        object.__setattr__(self, "actions", actions)
        object.__setattr__(self, "delay", delay)
        object.__setattr__(self, "input_shape", shape)
        object.__setattr__(self, "min_propensity", min_p)
        object.__setattr__(self, "history_dependent", hist)

    def validate_signal(self, signal: SingleReadoutSignal) -> SingleReadoutSignal:
        if not isinstance(signal, SingleReadoutSignal):
            raise ContractError(f"expected SingleReadoutSignal, got {type(signal).__name__}")
        tick = _require_nonneg_int(signal.tick, "tick")
        ctx = _check_array(signal.context, self.input_shape, self.input_dtype, "context")
        legal = _check_legal_mask(signal.legal_mask, self.actions)
        action = _require_nonneg_int(signal.chosen_action, "chosen_action")
        if action >= self.actions or not bool(legal[action]):
            raise ContractError(f"chosen_action {action} is illegal")
        prop = _validate_prob(signal.propensity, self.min_propensity, "propensity")
        bit = signal.reward_bit
        rel_tick = signal.release_tick
        obs_tick = signal.observed_at_tick
        if bit is None:
            if rel_tick is not None or obs_tick is not None:
                raise ContractError("pending single readout cannot carry release_tick or observed_at_tick")
        else:
            if not _is_strict_int(bit) or int(bit) not in (0, 1):
                raise ContractError("reward_bit must be strict integer 0 or 1")
            bit = int(bit)
            if rel_tick is None or _require_nonneg_int(rel_tick, "release_tick") != tick + self.delay:
                raise ContractError("release_tick must equal tick + delay")
            if obs_tick is not None:
                obs_tick = _require_nonneg_int(obs_tick, "observed_at_tick")
                if obs_tick < rel_tick:
                    raise ContractError("reward_bit observed before release_tick")
        path = signal.history_path
        if self.history_dependent:
            if path is None:
                raise CachePartitionError("history_path required when history_dependent=True")
            path = _normalize_action_seq(path, self.actions, "history_path")
        elif path is not None:
            path = _normalize_action_seq(path, self.actions, "history_path")
        return SingleReadoutSignal(
            tick=tick,
            context=ctx,
            legal_mask=legal,
            chosen_action=action,
            propensity=prop,
            reward_bit=bit,
            release_tick=rel_tick,
            observed_at_tick=obs_tick,
            history_path=path,
        )

    def validate_signal_dict(self, payload: Mapping[str, Any]) -> SingleReadoutSignal:
        if not isinstance(payload, Mapping):
            raise ContractError("payload must be a mapping")
        _check_no_forbidden(payload, f"SingleReadoutContract({self.contract_id})")
        extra = set(payload.keys()) - SINGLE_READOUT_SIGNAL_FIELDS
        if extra:
            raise ContractError(f"disallowed fields for SingleReadoutContract: {sorted(extra)}")
        required = {"tick", "context", "legal_mask", "chosen_action", "propensity"}
        missing = required - set(payload.keys())
        if missing:
            raise ContractError(f"missing required fields for SingleReadoutContract: {sorted(missing)}")
        return self.validate_signal(SingleReadoutSignal(**payload))

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract_id": self.contract_id,
            "contract_kind": self.contract_kind,
            "learning_signal_type": "single_delayed_bit_with_propensity",
            "actions": self.actions,
            "delay": self.delay,
            "input_shape": list(self.input_shape),
            "input_dtype": self.input_dtype,
            "min_propensity": self.min_propensity,
            "history_dependent": self.history_dependent,
            "feedback_cardinality": self.feedback_cardinality,
            "allows_unread_outcomes": self.allows_unread_outcomes,
            "allows_policy_vector": self.allows_policy_vector,
            "allows_value_target": self.allows_value_target,
        }


@dataclass(frozen=True)
class SelfPlayContract:
    """Formal contract for policy/value self-play game trajectories."""

    contract_id: str
    rule_id: str
    actions: int
    obs_shape: tuple[int, ...]
    obs_dtype: str = "float32"
    outcome_delay: int = 0
    value_range: tuple[float, float] = (-1.0, 1.0)
    policy_sum_tol: float = 1e-6
    history_dependent: bool = False
    contract_kind: str = "self_play"
    requires_legal_mask: bool = True
    allows_unread_outcomes: bool = False
    allows_sibling_branch_rewards: bool = False
    allows_single_readout_bit: bool = False

    def __post_init__(self) -> None:
        _require_identifier(self.contract_id, "contract_id")
        _require_identifier(self.rule_id, "rule_id")
        if self.contract_kind != "self_play":
            raise ContractError("SelfPlayContract contract_kind must be 'self_play'")
        actions = _require_pos_int(self.actions, "actions")
        shape = tuple(_require_pos_int(s, "obs_shape") for s in self.obs_shape)
        if not shape:
            raise ContractError("obs_shape must be nonempty")
        if np.dtype(self.obs_dtype).kind not in "biuf":
            raise ContractError("obs_dtype must be numeric or bool")
        delay = _require_nonneg_int(self.outcome_delay, "outcome_delay")
        lo, hi = float(self.value_range[0]), float(self.value_range[1])
        if not (len(self.value_range) == 2 and math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            raise ContractError("value_range must be two finite floats with lo < hi")
        tol = float(self.policy_sum_tol)
        if not (math.isfinite(tol) and tol > 0.0):
            raise ContractError("policy_sum_tol must be positive and finite")
        hist = _require_bool(self.history_dependent, "history_dependent")
        if self.requires_legal_mask is not True:
            raise ContractError("SelfPlayContract requires a legal mask")
        if self.allows_unread_outcomes is not False or self.allows_sibling_branch_rewards is not False:
            raise ContractError("SelfPlayContract forbids unread outcomes and sibling-branch rewards")
        if self.allows_single_readout_bit is not False:
            raise ContractError("SelfPlayContract forbids bandit single-readout bit signals")
        object.__setattr__(self, "actions", actions)
        object.__setattr__(self, "obs_shape", shape)
        object.__setattr__(self, "outcome_delay", delay)
        object.__setattr__(self, "value_range", (lo, hi))
        object.__setattr__(self, "policy_sum_tol", tol)
        object.__setattr__(self, "history_dependent", hist)

    def validate_step(self, signal: SelfPlayStepSignal) -> SelfPlayStepSignal:
        if not isinstance(signal, SelfPlayStepSignal):
            raise ContractError(f"expected SelfPlayStepSignal, got {type(signal).__name__}")
        gid = _require_identifier(signal.game_id, "game_id")
        ply = _require_nonneg_int(signal.ply, "ply")
        obs = _check_array(signal.observation, self.obs_shape, self.obs_dtype, "observation")
        legal = _check_legal_mask(signal.legal_mask, self.actions)
        pol = np.asarray(signal.policy_target, dtype=np.float64)
        if pol.shape != (self.actions,) or not np.isfinite(pol).all():
            raise ContractError(f"policy_target must be finite vector of shape ({self.actions},)")
        if (pol < 0.0).any():
            raise ContractError("policy_target entries must be nonnegative")
        if (pol[~legal] != 0.0).any():
            raise ContractError("policy_target assigns nonzero mass to illegal action")
        if abs(float(pol.sum()) - 1.0) > self.policy_sum_tol:
            raise ContractError("policy_target must sum to 1 within policy_sum_tol")
        pol = pol.copy()
        pol.setflags(write=False)

        term = signal.terminal_ply
        obs_at = signal.observed_at_ply
        out = signal.outcome
        if out is None:
            if obs_at is not None:
                raise ContractError("pending self-play step cannot carry observed_at_ply")
            if term is not None:
                term = _require_nonneg_int(term, "terminal_ply")
                if term < ply:
                    raise ContractError("terminal_ply cannot precede ply")
        else:
            if isinstance(out, (bool, np.bool_)) or not isinstance(out, (int, float, np.integer, np.floating)):
                raise UnobservedBranchError("outcome must be a single scalar, not a branch reward vector")
            out = float(out)
            lo, hi = self.value_range
            if not (math.isfinite(out) and lo <= out <= hi):
                raise ContractError(f"outcome {out!r} outside value_range [{lo}, {hi}]")
            if term is None:
                raise ContractError("released outcome requires terminal_ply")
            term = _require_nonneg_int(term, "terminal_ply")
            if term < ply:
                raise ContractError("terminal_ply cannot precede ply")
            if obs_at is None:
                raise ContractError("released outcome requires observed_at_ply")
            obs_at = _require_nonneg_int(obs_at, "observed_at_ply")
            if obs_at < term + self.outcome_delay:
                raise ContractError("outcome observed before terminal_ply + outcome_delay")

        played = _normalize_action_seq(signal.observed_actions, self.actions, "observed_actions")
        path = signal.history_path
        if self.history_dependent:
            if path is None:
                raise CachePartitionError("history_path required when history_dependent=True")
            path = _normalize_action_seq(path, self.actions, "history_path")
            if played and path != played:
                raise CachePartitionError("history_path must match observed_actions prefix")
        elif path is not None:
            path = _normalize_action_seq(path, self.actions, "history_path")
            if played and path != played:
                raise CachePartitionError("history_path must match observed_actions prefix")

        return SelfPlayStepSignal(
            game_id=gid,
            ply=ply,
            observation=obs,
            legal_mask=legal,
            policy_target=pol,
            outcome=out,
            terminal_ply=term,
            observed_at_ply=obs_at,
            observed_actions=played,
            history_path=path,
        )

    def validate_step_dict(self, payload: Mapping[str, Any]) -> SelfPlayStepSignal:
        if not isinstance(payload, Mapping):
            raise ContractError("payload must be a mapping")
        _check_no_forbidden(payload, f"SelfPlayContract({self.contract_id})")
        extra = set(payload.keys()) - SELF_PLAY_SIGNAL_FIELDS
        if extra:
            raise ContractError(f"disallowed fields for SelfPlayContract: {sorted(extra)}")
        required = {"game_id", "ply", "observation", "legal_mask", "policy_target"}
        missing = required - set(payload.keys())
        if missing:
            raise ContractError(f"missing required fields for SelfPlayContract: {sorted(missing)}")
        return self.validate_step(SelfPlayStepSignal(**payload))

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract_id": self.contract_id,
            "contract_kind": self.contract_kind,
            "learning_signal_type": "policy_value_trajectory_with_legal_mask",
            "rule_id": self.rule_id,
            "actions": self.actions,
            "obs_shape": list(self.obs_shape),
            "obs_dtype": self.obs_dtype,
            "outcome_delay": self.outcome_delay,
            "value_range": list(self.value_range),
            "policy_sum_tol": self.policy_sum_tol,
            "history_dependent": self.history_dependent,
            "requires_legal_mask": self.requires_legal_mask,
            "allows_unread_outcomes": self.allows_unread_outcomes,
            "allows_sibling_branch_rewards": self.allows_sibling_branch_rewards,
            "allows_single_readout_bit": self.allows_single_readout_bit,
        }


class ContractRegistry:
    """Registry keeping single-readout and self-play contracts strictly separated."""

    def __init__(self) -> None:
        self._single: dict[str, SingleReadoutContract] = {}
        self._self_play: dict[str, SelfPlayContract] = {}

    def register(self, contract: SingleReadoutContract | SelfPlayContract) -> None:
        if isinstance(contract, SingleReadoutContract):
            cid = contract.contract_id
            if cid in self._single or cid in self._self_play:
                raise ContractError(f"duplicate contract_id {cid!r}")
            self._single[cid] = contract
        elif isinstance(contract, SelfPlayContract):
            cid = contract.contract_id
            if cid in self._single or cid in self._self_play:
                raise ContractError(f"duplicate contract_id {cid!r}")
            self._self_play[cid] = contract
        else:
            raise ContractError(f"unsupported contract type {type(contract).__name__}")

    def get_single_readout(self, contract_id: str) -> SingleReadoutContract:
        if contract_id not in self._single:
            raise ContractError(f"contract {contract_id!r} is not a registered SingleReadoutContract")
        return self._single[contract_id]

    def get_self_play(self, contract_id: str) -> SelfPlayContract:
        if contract_id not in self._self_play:
            raise ContractError(f"contract {contract_id!r} is not a registered SelfPlayContract")
        return self._self_play[contract_id]

    def contract_ids(self) -> tuple[str, ...]:
        return tuple(sorted((*self._single.keys(), *self._self_play.keys())))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": CONTRACT_REGISTRY_SCHEMA,
            "single_readout": {k: self._single[k].to_dict() for k in sorted(self._single)},
            "self_play": {k: self._self_play[k].to_dict() for k in sorted(self._self_play)},
        }


def default_game_contract_registry() -> ContractRegistry:
    """Return a registry with distinct canonical single-readout and self-play contracts."""
    reg = ContractRegistry()
    reg.register(
        SingleReadoutContract(
            contract_id="single_readout/sixbit_v1",
            actions=2,
            delay=1,
            input_shape=(6,),
            input_dtype="float32",
            min_propensity=1e-6,
            history_dependent=False,
        )
    )
    reg.register(
        SelfPlayContract(
            contract_id="self_play/mnk_3x3_3_v1",
            rule_id="mnk-3x3-3",
            actions=9,
            obs_shape=(3, 3, 3),
            obs_dtype="float32",
            outcome_delay=0,
            value_range=(-1.0, 1.0),
            history_dependent=False,
        )
    )
    reg.register(
        SelfPlayContract(
            contract_id="self_play/ring_8_v1",
            rule_id="ring-8",
            actions=8,
            obs_shape=(3, 1, 8),
            obs_dtype="float32",
            outcome_delay=0,
            value_range=(-1.0, 1.0),
            history_dependent=False,
        )
    )
    return reg


@dataclass(frozen=True)
class GameMemoKey:
    """Strict 7-identifier memo key preventing state, path, and version aliasing."""

    state_key: bytes
    path_key: bytes | None
    rng_key: bytes
    rule_id: str
    weights_sha256: str
    generation: int
    evaluator_id: str

    def __post_init__(self) -> None:
        sk = _require_nonempty_bytes(self.state_key, "state_key")
        pk = None if self.path_key is None else _require_nonempty_bytes(self.path_key, "path_key")
        rk = _require_nonempty_bytes(self.rng_key, "rng_key")
        rid = _require_identifier(self.rule_id, "rule_id")
        wsha = _require_sha256(self.weights_sha256, "weights_sha256")
        gen = _require_nonneg_int(self.generation, "generation")
        eid = _require_identifier(self.evaluator_id, "evaluator_id")
        object.__setattr__(self, "state_key", sk)
        object.__setattr__(self, "path_key", pk)
        object.__setattr__(self, "rng_key", rk)
        object.__setattr__(self, "rule_id", rid)
        object.__setattr__(self, "weights_sha256", wsha)
        object.__setattr__(self, "generation", gen)
        object.__setattr__(self, "evaluator_id", eid)

    def as_tuple(self) -> tuple[bytes, bytes | None, bytes, str, str, int, str]:
        return (
            self.state_key,
            self.path_key,
            self.rng_key,
            self.rule_id,
            self.weights_sha256,
            self.generation,
            self.evaluator_id,
        )

    def base_bytes_without_path(self) -> bytes:
        """Canonical encoding of the 6 non-path identifiers for alias detection."""
        return b"".join(
            (
                b"clipr-game-memo-base/1\x00",
                _len_prefixed(b"B", self.state_key),
                _len_prefixed(b"B", self.rng_key),
                _len_prefixed(b"S", self.rule_id.encode("utf-8")),
                _len_prefixed(b"H", self.weights_sha256.encode("ascii")),
                _len_prefixed(b"I", str(self.generation).encode("ascii")),
                _len_prefixed(b"S", self.evaluator_id.encode("utf-8")),
            )
        )

    def canonical_bytes(self) -> bytes:
        """Injective length-prefixed encoding over all 7 identifiers."""
        pk_part = b"N" if self.path_key is None else _len_prefixed(b"B", self.path_key)
        return b"".join(
            (
                GAME_MEMO_KEY_SCHEMA.encode("ascii") + b"\x00",
                _len_prefixed(b"B", self.state_key),
                pk_part,
                _len_prefixed(b"B", self.rng_key),
                _len_prefixed(b"S", self.rule_id.encode("utf-8")),
                _len_prefixed(b"H", self.weights_sha256.encode("ascii")),
                _len_prefixed(b"I", str(self.generation).encode("ascii")),
                _len_prefixed(b"S", self.evaluator_id.encode("utf-8")),
            )
        )

    def digest(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()


def build_game_memo_key(
    *,
    state_key: bytes,
    rng_key: bytes,
    rule_id: str,
    weights_sha256: str,
    generation: int,
    evaluator_id: str,
    history_dependent: bool,
    path: Sequence[int] | None = None,
    path_key: bytes | None = None,
) -> GameMemoKey:
    """Construct a :class:`GameMemoKey`, requiring ``path``/``path_key`` when history-dependent."""
    hist = _require_bool(history_dependent, "history_dependent")
    if path is not None and path_key is not None:
        encoded = canonical_path_key(path)
        if encoded != path_key:
            raise CachePartitionError("path and path_key disagree")
        pk: bytes | None = path_key
    elif path_key is not None:
        pk = path_key
    elif path is not None and hist:
        pk = canonical_path_key(path)
    elif hist:
        raise CachePartitionError("history_dependent=True requires path or path_key")
    else:
        pk = None
    return GameMemoKey(
        state_key=state_key,
        path_key=pk,
        rng_key=rng_key,
        rule_id=rule_id,
        weights_sha256=weights_sha256,
        generation=generation,
        evaluator_id=evaluator_id,
    )


class SiblingBranchGuard:
    """Enforces zero unobserved sibling-branch reward exposure at every decision point."""

    def __init__(self) -> None:
        self._records: dict[tuple[str, int], tuple[np.ndarray, int, float | None]] = {}
        self.blocked_reads = 0
        self.blocked_writes = 0

    def record_branch(
        self,
        *,
        episode_id: str,
        ply: int,
        legal_mask: np.ndarray,
        chosen_action: int,
        rewards_by_action: Mapping[int, float] | None = None,
        observed_reward: float | None = None,
    ) -> None:
        eid = _require_identifier(episode_id, "episode_id")
        step = _require_nonneg_int(ply, "ply")
        arr_legal = np.asarray(legal_mask)
        if arr_legal.ndim != 1:
            raise ContractError("legal_mask must be a 1-D boolean vector")
        legal = _check_legal_mask(arr_legal, arr_legal.shape[0])
        act = _require_nonneg_int(chosen_action, "chosen_action")
        if act >= len(legal) or not bool(legal[act]):
            raise ContractError(f"chosen_action {act} is illegal")
        if rewards_by_action is not None:
            if not isinstance(rewards_by_action, Mapping):
                self.blocked_writes += 1
                raise UnobservedBranchError("rewards_by_action must be a mapping")
            extra_branches = [a for a in rewards_by_action.keys() if not _is_strict_int(a) or int(a) != act]
            if extra_branches:
                self.blocked_writes += 1
                raise UnobservedBranchError(
                    f"attempt to record unobserved sibling-branch rewards: {extra_branches}"
                )
            if observed_reward is not None and act in rewards_by_action:
                if float(rewards_by_action[act]) != float(observed_reward):
                    self.blocked_writes += 1
                    raise UnobservedBranchError("conflicting observed reward values")
            observed_reward = rewards_by_action.get(act, observed_reward)
        if observed_reward is not None:
            if isinstance(observed_reward, (bool, np.bool_)) or not isinstance(
                observed_reward, (int, float, np.integer, np.floating)
            ):
                self.blocked_writes += 1
                raise UnobservedBranchError("observed_reward must be a finite scalar")
            observed_reward = float(observed_reward)
            if not math.isfinite(observed_reward):
                self.blocked_writes += 1
                raise UnobservedBranchError("observed_reward must be finite")
        key = (eid, step)
        if key in self._records:
            prev_legal, prev_act, prev_rew = self._records[key]
            if prev_act != act or not np.array_equal(prev_legal, legal):
                self.blocked_writes += 1
                raise UnobservedBranchError("cannot overwrite recorded branch choice for (episode_id, ply)")
            if prev_rew is not None and observed_reward != prev_rew:
                self.blocked_writes += 1
                raise UnobservedBranchError("cannot rewrite already-released branch reward")
        self._records[key] = (legal, act, observed_reward)

    def read_reward(self, episode_id: str, ply: int, action: int) -> float | None:
        eid = _require_identifier(episode_id, "episode_id")
        step = _require_nonneg_int(ply, "ply")
        act = _require_nonneg_int(action, "action")
        rec = self._records.get((eid, step))
        if rec is None:
            self.blocked_reads += 1
            raise UnobservedBranchError(f"no observed branch recorded for ({eid!r}, {step})")
        legal, chosen, reward = rec
        if act >= len(legal):
            self.blocked_reads += 1
            raise ContractError(f"action {act} out of bounds")
        if act != chosen:
            self.blocked_reads += 1
            raise UnobservedBranchError(
                f"unobserved sibling-branch reward access blocked: requested {act}, observed {chosen}"
            )
        return reward


class PartitionedGameCache:
    """Fail-closed exact memo partitioned across all 7 :class:`GameMemoKey` fields."""

    def __init__(
        self,
        *,
        capacity: int = 65536,
        enabled: bool = True,
        history_dependent: bool = False,
        expected_rule_id: str | None = None,
        expected_weights_sha256: str | None = None,
        expected_generation: int | None = None,
        expected_evaluator_id: str | None = None,
        verify: float = 0.0,
        seed: int = 0,
        same: Callable[[Any, Any], bool] = _same,
    ) -> None:
        if not _is_strict_int(capacity) or int(capacity) < 1:
            raise ContractError("capacity must be a positive integer")
        self.capacity = int(capacity)
        self.enabled = _require_bool(enabled, "enabled")
        self.history_dependent = _require_bool(history_dependent, "history_dependent")
        if not (isinstance(verify, (int, float)) and not isinstance(verify, bool) and 0.0 <= float(verify) <= 1.0):
            raise ContractError("verify must be in [0, 1]")
        self.verify = float(verify)
        self._same = same
        self._rng = np.random.default_rng(seed)
        self._expected_rule_id = None if expected_rule_id is None else _require_identifier(expected_rule_id, "expected_rule_id")
        self._expected_weights_sha256 = (
            None if expected_weights_sha256 is None else _require_sha256(expected_weights_sha256, "expected_weights_sha256")
        )
        self._expected_generation = (
            None if expected_generation is None else _require_nonneg_int(expected_generation, "expected_generation")
        )
        self._expected_evaluator_id = (
            None if expected_evaluator_id is None else _require_identifier(expected_evaluator_id, "expected_evaluator_id")
        )
        self._data: OrderedDict[bytes, tuple[GameMemoKey, Any]] = OrderedDict()
        self._base_mode: dict[bytes, bool] = {}
        self._base_paths: dict[bytes, set[tuple[int, ...]]] = {}
        self.stats: dict[str, int] = dict(
            requests=0,
            hits=0,
            misses=0,
            bypasses=0,
            pure_evals=0,
            verified=0,
            evictions=0,
            rejected_keys=0,
            rejected_aliases=0,
            rejected_collisions=0,
            rejected_branch_leaks=0,
            rejected_forbidden_fields=0,
        )

    def __len__(self) -> int:
        return len(self._data)

    def _validate_key(
        self,
        key: Any,
        *,
        observed_path: Sequence[int] | None,
        history_dependent_override: bool | None,
    ) -> tuple[bytes, bytes, tuple[int, ...] | None]:
        if not isinstance(key, GameMemoKey):
            self.stats["rejected_keys"] += 1
            raise CachePartitionError(f"expected GameMemoKey, got {type(key).__name__}")
        # Re-validate defensively in case a caller bypassed __init__.
        try:
            _require_nonempty_bytes(key.state_key, "state_key")
            if key.path_key is not None:
                _require_nonempty_bytes(key.path_key, "path_key")
            _require_nonempty_bytes(key.rng_key, "rng_key")
            _require_identifier(key.rule_id, "rule_id")
            _require_sha256(key.weights_sha256, "weights_sha256")
            _require_nonneg_int(key.generation, "generation")
            _require_identifier(key.evaluator_id, "evaluator_id")
        except CachePartitionError:
            self.stats["rejected_keys"] += 1
            raise

        if self._expected_rule_id is not None and key.rule_id != self._expected_rule_id:
            self.stats["rejected_collisions"] += 1
            raise CachePartitionError(
                f"rule_id mismatch: got {key.rule_id!r}, expected {self._expected_rule_id!r}"
            )
        if self._expected_weights_sha256 is not None and key.weights_sha256 != self._expected_weights_sha256:
            self.stats["rejected_collisions"] += 1
            raise CachePartitionError("weights_sha256 mismatch against bound cache")
        if self._expected_generation is not None and key.generation != self._expected_generation:
            self.stats["rejected_collisions"] += 1
            raise CachePartitionError(
                f"generation mismatch: got {key.generation}, expected {self._expected_generation}"
            )
        if self._expected_evaluator_id is not None and key.evaluator_id != self._expected_evaluator_id:
            self.stats["rejected_collisions"] += 1
            raise CachePartitionError(
                f"evaluator_id mismatch: got {key.evaluator_id!r}, expected {self._expected_evaluator_id!r}"
            )

        need_path = self.history_dependent if history_dependent_override is None else (
            self.history_dependent or _require_bool(history_dependent_override, "history_dependent")
        )
        if need_path and key.path_key is None:
            self.stats["rejected_aliases"] += 1
            raise CachePartitionError("path_key is required when history_dependent=True")

        obs_tuple = None if observed_path is None else _normalize_action_seq(observed_path, None, "observed_path")
        if key.path_key is not None and obs_tuple is not None and key.path_key != canonical_path_key(obs_tuple):
            self.stats["rejected_aliases"] += 1
            raise CachePartitionError("key.path_key does not match observed_path")

        slot = key.canonical_bytes()
        base = key.base_bytes_without_path()
        has_path = key.path_key is not None
        prev_mode = self._base_mode.get(base)
        if prev_mode is not None and prev_mode != has_path:
            self.stats["rejected_aliases"] += 1
            raise CachePartitionError("cannot mix path-keyed and pathless entries for the same state/version")
        if not has_path:
            seen_paths = self._base_paths.get(base)
            if obs_tuple is not None:
                if seen_paths is not None and obs_tuple not in seen_paths:
                    self.stats["rejected_aliases"] += 1
                    raise CachePartitionError(
                        "path-dependent state aliasing detected: distinct observed_path values share path_key=None"
                    )
            elif seen_paths:
                self.stats["rejected_aliases"] += 1
                raise CachePartitionError(
                    "missing observed_path for state that previously tracked an observed path"
                )
        return slot, base, obs_tuple

    def _record_base(self, base: bytes, has_path: bool, obs_tuple: tuple[int, ...] | None) -> None:
        self._base_mode[base] = has_path
        if not has_path and obs_tuple is not None:
            self._base_paths.setdefault(base, set()).add(obs_tuple)

    def _prune_base_tracking(self) -> None:
        live_bases = {k.base_bytes_without_path() for k, _ in self._data.values()}
        for base in [b for b in self._base_mode if b not in live_bases]:
            del self._base_mode[base]
        for base in [b for b in self._base_paths if b not in live_bases]:
            del self._base_paths[base]

    def _check_output_clean(self, value: Any, *, observed_action: int | None) -> None:
        obs_action = None if observed_action is None else _require_nonneg_int(observed_action, "observed_action")
        try:
            _check_no_forbidden(value, "PartitionedGameCache output")
        except UnobservedBranchError:
            self.stats["rejected_forbidden_fields"] += 1
            raise
        try:
            _check_branch_rewards(value, obs_action, "PartitionedGameCache output")
        except UnobservedBranchError:
            self.stats["rejected_branch_leaks"] += 1
            raise

    def evaluate(
        self,
        key: GameMemoKey,
        compute: Callable[[], Any],
        *,
        pure_compute: Callable[[], Any] | None = None,
        observed_path: Sequence[int] | None = None,
        observed_action: int | None = None,
        history_dependent: bool | None = None,
    ) -> Any:
        """Return memoized or freshly computed value, failing closed on any boundary fault."""
        self.stats["requests"] += 1
        slot, base, obs_tuple = self._validate_key(
            key,
            observed_path=observed_path,
            history_dependent_override=history_dependent,
        )
        if not self.enabled:
            self.stats["bypasses"] += 1
            self.stats["pure_evals"] += 1
            fn = compute if pure_compute is None else pure_compute
            fresh = fn()
            self._check_output_clean(fresh, observed_action=observed_action)
            return _snapshot(fresh)

        entry = self._data.get(slot)
        if entry is not None:
            stored_key, stored_val = entry
            if stored_key.as_tuple() != key.as_tuple():
                self.stats["rejected_collisions"] += 1
                raise CachePartitionError("stored GameMemoKey differs from lookup key on one or more identifiers")
            self._check_output_clean(stored_val, observed_action=observed_action)
            self._data.move_to_end(slot)
            self._record_base(base, key.path_key is not None, obs_tuple)
            self.stats["hits"] += 1
            if self.verify and self._rng.random() < self.verify:
                self.stats["verified"] += 1
                fn = compute if pure_compute is None else pure_compute
                check_val = fn()
                self._check_output_clean(check_val, observed_action=observed_action)
                if not self._same(stored_val, check_val):
                    self.drop_all()
                    raise CacheCorrupt("stored output disagrees with fresh evaluation")
            return _snapshot(stored_val)

        self.stats["misses"] += 1
        fresh = compute()
        self._check_output_clean(fresh, observed_action=observed_action)
        snap = _snapshot(fresh)
        self._data[slot] = (key, snap)
        self._data.move_to_end(slot)
        self._record_base(base, key.path_key is not None, obs_tuple)
        evicted = False
        while len(self._data) > self.capacity:
            self._data.popitem(last=False)
            self.stats["evictions"] += 1
            evicted = True
        if evicted:
            self._prune_base_tracking()
        return _snapshot(snap)

    def inject_raw_for_audit(self, slot: bytes, stored_key: GameMemoKey, value: Any) -> None:
        """Test helper that inserts a mismatched key under ``slot`` to verify collision checks."""
        self._data[slot] = (stored_key, _snapshot(value))

    def drop_rule(self, rule_id: str) -> int:
        rid = _require_identifier(rule_id, "rule_id")
        victims = [s for s, (k, _) in self._data.items() if k.rule_id == rid]
        for s in victims:
            del self._data[s]
        self._prune_base_tracking()
        return len(victims)

    def drop_weights(self, digest: str) -> int:
        sha = _require_sha256(digest, "weights_sha256")
        victims = [s for s, (k, _) in self._data.items() if k.weights_sha256 == sha]
        for s in victims:
            del self._data[s]
        self._prune_base_tracking()
        return len(victims)

    def drop_generation(self, generation: int) -> int:
        gen = _require_nonneg_int(generation, "generation")
        victims = [s for s, (k, _) in self._data.items() if k.generation == gen]
        for s in victims:
            del self._data[s]
        self._prune_base_tracking()
        return len(victims)

    def drop_evaluator(self, evaluator_id: str) -> int:
        eid = _require_identifier(evaluator_id, "evaluator_id")
        victims = [s for s, (k, _) in self._data.items() if k.evaluator_id == eid]
        for s in victims:
            del self._data[s]
        self._prune_base_tracking()
        return len(victims)

    def drop_all(self) -> None:
        self._data.clear()
        self._base_mode.clear()
        self._base_paths.clear()


class GuardedGameEvaluator:
    """Wraps a Markov or history-dependent evaluator with 7-identifier memo partitioning.

    When ``cache`` is ``None`` or ``cache.enabled`` is ``False``, calls route
    directly to ``pure_evaluator`` (or ``evaluator`` if no separate pure
    evaluator was supplied).
    """

    def __init__(
        self,
        game: Any,
        evaluator: Callable[..., Any],
        *,
        contract: SelfPlayContract,
        evaluator_id: str,
        weights_sha256: str,
        generation: int = 0,
        rng_key: bytes,
        cache: PartitionedGameCache | None = None,
        pure_evaluator: Callable[..., Any] | None = None,
        history_dependent: bool | None = None,
    ) -> None:
        if not isinstance(contract, SelfPlayContract):
            raise ContractError("GuardedGameEvaluator requires a SelfPlayContract")
        self.game = game
        self.evaluator = evaluator
        self.pure_evaluator = pure_evaluator
        self.contract = contract
        self.evaluator_id = _require_identifier(evaluator_id, "evaluator_id")
        self.weights_sha256 = _require_sha256(weights_sha256, "weights_sha256")
        self.generation = _require_nonneg_int(generation, "generation")
        self.rng_key = _require_nonempty_bytes(rng_key, "rng_key")
        self.cache = cache
        inferred_hist = contract.history_dependent or bool(getattr(evaluator, "history_dependent", False))
        self.history_dependent = inferred_hist if history_dependent is None else (
            inferred_hist or _require_bool(history_dependent, "history_dependent")
        )
        self.direct_calls = 0
        self.pure_calls = 0

    def _call_eval(self, fn: Callable[..., Any], state: Any, path: Sequence[int] | None) -> Any:
        if self.history_dependent:
            return fn(state, path)
        return fn(state)

    def make_key(self, state: Any, *, path: Sequence[int] | None = None, rng_key: bytes | None = None) -> GameMemoKey:
        legal = _check_legal_mask(self.game.legal(state), self.contract.actions)
        skey = bytes(self.game.key(state)) + b"\x1f" + legal.tobytes()
        rkey = self.rng_key if rng_key is None else rng_key
        return build_game_memo_key(
            state_key=skey,
            rng_key=rkey,
            rule_id=self.contract.rule_id,
            weights_sha256=self.weights_sha256,
            generation=self.generation,
            evaluator_id=self.evaluator_id,
            history_dependent=self.history_dependent,
            path=path,
        )

    def __call__(
        self,
        state: Any,
        *,
        path: Sequence[int] | None = None,
        rng_key: bytes | None = None,
        observed_action: int | None = None,
    ) -> Any:
        key = self.make_key(state, path=path, rng_key=rng_key)

        def _run_primary() -> Any:
            self.direct_calls += 1
            return self._call_eval(self.evaluator, state, path)

        def _run_pure() -> Any:
            self.pure_calls += 1
            target = self.evaluator if self.pure_evaluator is None else self.pure_evaluator
            return self._call_eval(target, state, path)

        if self.cache is None or not self.cache.enabled:
            if self.cache is not None:
                return self.cache.evaluate(
                    key,
                    _run_primary,
                    pure_compute=_run_pure,
                    observed_path=path,
                    observed_action=observed_action,
                    history_dependent=self.history_dependent,
                )
            obs_action = None if observed_action is None else _require_nonneg_int(observed_action, "observed_action")
            fresh = _run_pure()
            _check_no_forbidden(fresh, "GuardedGameEvaluator output")
            _check_branch_rewards(fresh, obs_action, "GuardedGameEvaluator output")
            return _snapshot(fresh)

        return self.cache.evaluate(
            key,
            _run_primary,
            pure_compute=_run_pure,
            observed_path=path,
            observed_action=observed_action,
            history_dependent=self.history_dependent,
        )

    def cross_check_with_pure(
        self,
        state: Any,
        *,
        path: Sequence[int] | None = None,
        rng_key: bytes | None = None,
    ) -> dict[str, Any]:
        """Compare memoized output against the pure evaluator with exact memo bypassed."""
        key = self.make_key(state, path=path, rng_key=rng_key)
        memo_val = self(state, path=path, rng_key=rng_key)
        self.pure_calls += 1
        target = self.evaluator if self.pure_evaluator is None else self.pure_evaluator
        pure_val = self._call_eval(target, state, path)
        ok = bool(_same(memo_val, pure_val))
        if not ok:
            if self.cache is not None:
                self.cache.drop_all()
            raise CacheCorrupt("pure evaluator disagrees with memoized output")
        return {
            "match": ok,
            "key_digest": key.digest(),
            "memo_output": _snapshot(memo_val),
            "pure_output": _snapshot(pure_val),
        }


def build_contract_evidence() -> dict[str, Any]:
    """Produce deterministic, timing-free verification evidence for node G01."""
    from .games import MNK, Ring, solve

    registry = default_game_contract_registry()
    sr = registry.get_single_readout("single_readout/sixbit_v1")
    sp_mnk = registry.get_self_play("self_play/mnk_3x3_3_v1")
    sp_ring = registry.get_self_play("self_play/ring_8_v1")

    # 1. Cross-contract isolation checks.
    sr_sig = sr.validate_signal_dict(
        {
            "tick": 0,
            "context": np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0], dtype=np.float32),
            "legal_mask": np.array([True, True], dtype=bool),
            "chosen_action": 1,
            "propensity": 0.5,
            "reward_bit": 1,
            "release_tick": 1,
            "observed_at_tick": 1,
        }
    )
    mnk = MNK(3, 3, 3)
    s_init = mnk.initial()
    legal_init = mnk.legal(s_init)
    sp_sig = sp_mnk.validate_step_dict(
        {
            "game_id": "g1",
            "ply": 0,
            "observation": mnk.encode(s_init),
            "legal_mask": legal_init,
            "policy_target": legal_init.astype(np.float64) / float(legal_init.sum()),
            "outcome": -1.0,
            "terminal_ply": 5,
            "observed_at_ply": 5,
            "observed_actions": (),
        }
    )
    cross_contract_rejects = 0
    for fn in (
        lambda: sp_mnk.validate_step(sr_sig),  # type: ignore[arg-type]
        lambda: sr.validate_signal(sp_sig),  # type: ignore[arg-type]
        lambda: sr.validate_signal_dict(
            {
                "tick": 0,
                "context": np.zeros(6, dtype=np.float32),
                "legal_mask": np.array([True, True], dtype=bool),
                "chosen_action": 0,
                "propensity": 0.5,
                "unread_outcomes": [0, 1],
            }
        ),
        lambda: sp_mnk.validate_step_dict(
            {
                "game_id": "g1",
                "ply": 0,
                "observation": mnk.encode(s_init),
                "legal_mask": legal_init,
                "policy_target": legal_init.astype(np.float64) / float(legal_init.sum()),
                "sibling_rewards": {1: 1.0},
            }
        ),
    ):
        try:
            fn()
        except ContractError:
            cross_contract_rejects += 1

    # 2. Same-state distinct-path transposition in MNK(3, 3, 3).
    path_a = (0, 4, 1)
    path_b = (1, 4, 0)
    state_a = s_init
    for a in path_a:
        state_a = mnk.play(state_a, a)
    state_b = s_init
    for a in path_b:
        state_b = mnk.play(state_b, a)
    assert state_a == state_b and mnk.key(state_a) == mnk.key(state_b)

    w_a = weights_digest({"w": np.array([1.0, 2.0, 3.0], dtype=np.float32)})
    w_b = weights_digest({"w": np.array([1.0, 2.0, 4.0], dtype=np.float32)})
    rng_0 = canonical_rng_key(1301001, "selfplay", 0)
    rng_1 = canonical_rng_key(1301002, "selfplay", 0)

    def path_ctrl(state: Any, path: Sequence[int]) -> float:
        return 0.75 if path[0] == 0 else -0.25

    path_ctrl.history_dependent = True  # type: ignore[attr-defined]
    path_cache = PartitionedGameCache(history_dependent=True)
    path_eval = GuardedGameEvaluator(
        mnk,
        path_ctrl,
        contract=sp_mnk,
        evaluator_id="path_ctrl/v1",
        weights_sha256=w_a,
        generation=0,
        rng_key=rng_0,
        cache=path_cache,
    )
    out_a1 = path_eval(state_a, path=path_a)
    out_b1 = path_eval(state_b, path=path_b)
    out_a2 = path_eval(state_a, path=path_a)
    out_b2 = path_eval(state_b, path=path_b)
    path_contamination = int(not (out_a1 == out_a2 == 0.75 and out_b1 == out_b2 == -0.25))

    # Detect aliasing when path_key=None is reused for distinct observed paths.
    alias_cache = PartitionedGameCache(history_dependent=False)
    base_key = GameMemoKey(
        state_key=mnk.key(state_a),
        path_key=None,
        rng_key=rng_0,
        rule_id=sp_mnk.rule_id,
        weights_sha256=w_a,
        generation=0,
        evaluator_id="markov/v1",
    )
    alias_cache.evaluate(base_key, lambda: 0.75, observed_path=path_a)
    alias_blocked = False
    try:
        alias_cache.evaluate(base_key, lambda: -0.25, observed_path=path_b)
    except CachePartitionError:
        alias_blocked = True

    # 3. Sibling-branch guard.
    guard = SiblingBranchGuard()
    guard.record_branch(
        episode_id="ep1",
        ply=0,
        legal_mask=legal_init,
        chosen_action=0,
        rewards_by_action={0: 0.0},
    )
    sibling_leaks = 0
    for sibling in range(1, mnk.actions):
        try:
            guard.read_reward("ep1", 0, sibling)
            sibling_leaks += 1
        except UnobservedBranchError:
            pass
    multi_write_blocked = False
    try:
        guard.record_branch(
            episode_id="ep1",
            ply=1,
            legal_mask=mnk.legal(mnk.play(s_init, 0)),
            chosen_action=4,
            rewards_by_action={4: 0.0, 1: 1.0},
        )
    except UnobservedBranchError:
        multi_write_blocked = True

    # 4. 7-identifier partitioning pairwise distinctness.
    ring = Ring(8)
    s_ring = ring.initial()
    ref_key = GameMemoKey(
        state_key=mnk.key(state_a),
        path_key=canonical_path_key(path_a),
        rng_key=rng_0,
        rule_id=sp_mnk.rule_id,
        weights_sha256=w_a,
        generation=0,
        evaluator_id="eval/v1",
    )
    variants = {
        "state_key": GameMemoKey(
            state_key=mnk.key(s_init),
            path_key=canonical_path_key(path_a),
            rng_key=rng_0,
            rule_id=sp_mnk.rule_id,
            weights_sha256=w_a,
            generation=0,
            evaluator_id="eval/v1",
        ),
        "path_key": GameMemoKey(
            state_key=mnk.key(state_a),
            path_key=canonical_path_key(path_b),
            rng_key=rng_0,
            rule_id=sp_mnk.rule_id,
            weights_sha256=w_a,
            generation=0,
            evaluator_id="eval/v1",
        ),
        "rng_key": GameMemoKey(
            state_key=mnk.key(state_a),
            path_key=canonical_path_key(path_a),
            rng_key=rng_1,
            rule_id=sp_mnk.rule_id,
            weights_sha256=w_a,
            generation=0,
            evaluator_id="eval/v1",
        ),
        "rule_id": GameMemoKey(
            state_key=ring.key(s_ring),
            path_key=canonical_path_key(path_a),
            rng_key=rng_0,
            rule_id=sp_ring.rule_id,
            weights_sha256=w_a,
            generation=0,
            evaluator_id="eval/v1",
        ),
        "weights_sha256": GameMemoKey(
            state_key=mnk.key(state_a),
            path_key=canonical_path_key(path_a),
            rng_key=rng_0,
            rule_id=sp_mnk.rule_id,
            weights_sha256=w_b,
            generation=0,
            evaluator_id="eval/v1",
        ),
        "generation": GameMemoKey(
            state_key=mnk.key(state_a),
            path_key=canonical_path_key(path_a),
            rng_key=rng_0,
            rule_id=sp_mnk.rule_id,
            weights_sha256=w_a,
            generation=1,
            evaluator_id="eval/v1",
        ),
        "evaluator_id": GameMemoKey(
            state_key=mnk.key(state_a),
            path_key=canonical_path_key(path_a),
            rng_key=rng_0,
            rule_id=sp_mnk.rule_id,
            weights_sha256=w_a,
            generation=0,
            evaluator_id="eval/v2",
        ),
    }
    all_digests = {ref_key.digest()} | {k.digest() for k in variants.values()}
    partition_distinct = len(all_digests) == 1 + len(KEY_FIELDS)

    # 5. Pure evaluator fallback when exact memo is disabled.
    memo_table: dict[bytes, float] = {}
    pure_value = float(solve(mnk, state_a, table=memo_table)[0])
    memo_on = PartitionedGameCache(enabled=True, history_dependent=False)
    memo_off = PartitionedGameCache(enabled=False, history_dependent=False)
    ev_on = GuardedGameEvaluator(
        mnk,
        lambda s: float(solve(mnk, s, table={})[0]),
        contract=sp_mnk,
        evaluator_id="exact_negamax/v1",
        weights_sha256=weights_digest(b"exact-negamax-mnk-3x3-3"),
        generation=0,
        rng_key=rng_0,
        cache=memo_on,
        pure_evaluator=lambda s: float(solve(mnk, s, table={})[0]),
    )
    ev_off = GuardedGameEvaluator(
        mnk,
        lambda s: float(solve(mnk, s, table={})[0]),
        contract=sp_mnk,
        evaluator_id="exact_negamax/v1",
        weights_sha256=weights_digest(b"exact-negamax-mnk-3x3-3"),
        generation=0,
        rng_key=rng_0,
        cache=memo_off,
        pure_evaluator=lambda s: float(solve(mnk, s, table={})[0]),
    )
    val_on_1 = ev_on(state_a)
    val_on_2 = ev_on(state_a)
    check = ev_on.cross_check_with_pure(state_a)
    val_off = ev_off(state_a)

    return {
        "schema": "clipr-g01-game-contract-evidence/1",
        "node": "G01",
        "version": "1.3.0.dev0",
        "registry": registry.to_dict(),
        "key_fields": list(KEY_FIELDS),
        "transposition_check": {
            "game": "mnk-3x3-3",
            "path_a": list(path_a),
            "path_b": list(path_b),
            "same_state_key": bool(mnk.key(state_a) == mnk.key(state_b)),
            "path_a_value": out_a1,
            "path_b_value": out_b1,
            "path_a_repeat": out_a2,
            "path_b_repeat": out_b2,
            "distinct_cache_entries": len(path_cache),
            "path_cache_stats": dict(path_cache.stats),
            "same_state_path_contamination": path_contamination,
            "pathless_aliasing_blocked": alias_blocked,
            "alias_cache_rejected": alias_cache.stats["rejected_aliases"],
        },
        "sibling_branch_check": {
            "observed_action": 0,
            "sibling_actions_probed": mnk.actions - 1,
            "blocked_reads": guard.blocked_reads,
            "multi_branch_write_blocked": multi_write_blocked,
            "blocked_writes": guard.blocked_writes,
            "unobserved_sibling_reward_leaks": sibling_leaks,
        },
        "cross_contract_isolation": {
            "rejected_cases": cross_contract_rejects,
            "total_cases": 4,
        },
        "identifier_partitioning": {
            "reference_digest": ref_key.digest(),
            "variant_digests": {name: key.digest() for name, key in sorted(variants.items())},
            "distinct_count": len(all_digests),
            "expected_count": 1 + len(KEY_FIELDS),
            "all_seven_fields_partition": partition_distinct,
        },
        "pure_evaluator_fallback": {
            "exact_negamax_value": pure_value,
            "memo_on_first": val_on_1,
            "memo_on_repeat": val_on_2,
            "memo_on_entries": len(memo_on),
            "memo_on_hits": memo_on.stats["hits"],
            "cross_check_match": check["match"],
            "cross_check_key_digest": check["key_digest"],
            "memo_off_value": val_off,
            "memo_off_entries": len(memo_off),
            "memo_off_bypasses": memo_off.stats["bypasses"],
            "memo_off_pure_evals": memo_off.stats["pure_evals"],
            "memo_off_matches_pure": bool(val_off == pure_value),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Emit deterministic G01 game contract evidence JSON.")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON file path.")
    args = parser.parse_args(argv)
    evidence = build_contract_evidence()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(evidence, indent=2, sort_keys=True) + "\n"
    args.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
