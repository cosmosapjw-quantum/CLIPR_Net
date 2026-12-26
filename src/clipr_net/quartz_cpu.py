"""Research-only lightweight CPU feedback controller for QUARTZ telemetry.

Design rules:
- Lazy ``torch`` import: importing ``clipr_net`` or ``clipr_net.quartz_cpu``
  never imports ``torch``.
- Trains strictly on past *released* search and audit telemetry (zero future,
  unread, oracle, or unobserved sibling-branch signals). Reuses G01's
  ``game_contract`` forbidden-field definitions, ``SingleReadoutContract``,
  and 7-identifier ``GameMemoKey`` / ``PartitionedGameCache`` partitioning.
- Separates decision authority explicitly via ``mode in ("observe_only",
  "active")``, defaulting to ``"observe_only"``.
- Enforces the G04 fail rule: when path-dependent evaluation contamination is
  detected on same-position different-path transpositions, the safety gate
  restricts the controller to ``"observe_only"`` and refuses promotion to
  ``"active"``.
- Fails safe to ``"observe_only"`` / bypass whenever a CPU budget overrun,
  inference error, or non-finite output occurs.
- Never modifies QUARTZ and keeps ``policies.DEFAULT == "direct"`` and
  ``DEFAULT_STYLE == "mlp"`` unchanged.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .contract import ContractError
from .game_contract import (
    FORBIDDEN_SIGNAL_FIELDS,
    GameMemoKey,
    PartitionedGameCache,
    SingleReadoutContract,
    SingleReadoutSignal,
    build_game_memo_key,
    canonical_path_key,
    canonical_rng_key,
    default_game_contract_registry,
)
from .games import MNK
from .reentry import order_statistic_interval

__all__ = [
    "AUTHORITY_MODES",
    "CLPRCPU_MAGIC",
    "DEFAULT_ARCH_CFG",
    "DEFAULT_AUTHORITY_MODE",
    "FEATURE_DIM",
    "FEATURE_NAMES",
    "FEATURE_SCHEMA",
    "HISTORY_MODES",
    "MARKOV_FEATURE_SLICE",
    "ControllerDecision",
    "DelayedAuditLedger",
    "QuartzCpuController",
    "TelemetryRecord",
    "WithdrawalLeaseTracker",
    "build_prefix_training_samples",
    "compute_feature_vector",
    "enforce_path_safety_gate",
    "load_controller_weights",
    "save_controller_weights",
    "sha256_bytes",
    "sha256_file",
    "train_cpu_controller",
    "wilson_interval",
]

AUTHORITY_MODES = ("observe_only", "active")
DEFAULT_AUTHORITY_MODE = "observe_only"
HISTORY_MODES = ("trajectory", "markov_only")
CLPRCPU_MAGIC = b"CLPRCPU01\n"
FEATURE_SCHEMA = "clipr-quartz-cpu-features/1"

FEATURE_NAMES = (
    "ply_norm",
    "legal_frac",
    "root_value",
    "sims_norm",
    "early_stopped",
    "overrun_flag",
    "hist_mean_root_value",
    "hist_mean_sims_norm",
    "hist_early_stop_rate",
    "hist_wall_norm",
    "hist_move_order_ema",
    "audit_released_err_ema",
)
FEATURE_DIM = len(FEATURE_NAMES)
MARKOV_FEATURE_SLICE = slice(0, 6)
HISTORY_FEATURE_SLICE = slice(6, 12)

DEFAULT_ARCH_CFG: dict[str, Any] = {
    "arch": "clipr_quartz_cpu_feedback_mlp_v1",
    "in_dim": FEATURE_DIM,
    "hidden_dim": 24,
    "out_dim": 3,  # (withdraw_logit, stop_logit, value_residual)
}

_REQUIRED_TELEMETRY_KEYS = (
    "game_id",
    "issued_tick",
    "ply",
    "legal_count",
    "root_value",
    "sims_total",
    "early_stopped",
    "block0_overrun",
    "deadline_miss",
    "wall_ms",
)
_ALLOWED_EXTRA_KEYS = frozenset(
    {
        "move_path",
        "board_key",
        "requested_iters",
        "chosen_move",
        "proposed_move",
        "propensity",
        "game_end_tick",
        "release_tick",
        "receipt_missing",
        "audit_withdraw_label",
        "audit_stop_label",
        "released_outcome",
        "audit_error_bit",
        "rng_seed",
        "rule_id",
        "evaluator_id",
    }
)
_ALLOWED_TELEMETRY_KEYS = frozenset(_REQUIRED_TELEMETRY_KEYS) | _ALLOWED_EXTRA_KEYS


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | os.PathLike[str]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _strict_int(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ContractError(f"{name} must be an integer, got {type(value).__name__}")
    out = int(value)
    if out < minimum:
        raise ContractError(f"{name} must be >= {minimum}, got {out}")
    return out


def _strict_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ContractError(f"{name} must be a real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ContractError(f"{name} must be finite, got {value!r}")
    return out


def _strict_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise ContractError(f"{name} must be bool, got {type(value).__name__}")
    return value


def _reject_forbidden_mapping(mapping: Mapping[Any, Any], *, where: str) -> None:
    seen: set[int] = set()

    def walk(obj: Any, path: str) -> None:
        oid = id(obj)
        if oid in seen:
            return
        if isinstance(obj, Mapping):
            seen.add(oid)
            for k, v in obj.items():
                ks = str(k)
                if ks in FORBIDDEN_SIGNAL_FIELDS:
                    raise ContractError(f"forbidden signal field {ks!r} at {path}")
                walk(v, f"{path}.{ks}")
        elif isinstance(obj, (list, tuple)):
            seen.add(oid)
            for idx, item in enumerate(obj):
                walk(item, f"{path}[{idx}]")

    walk(mapping, where)


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _tanh(x: float) -> float:
    return math.tanh(x)


def wilson_interval(successes: int, total: int, *, z: float = 1.959963984540054) -> dict[str, float | int | None]:
    """Two-sided Wilson score interval for a binomial proportion."""
    k = _strict_int(successes, "successes", minimum=0)
    n = _strict_int(total, "total", minimum=0)
    if k > n:
        raise ContractError("successes cannot exceed total")
    if n == 0:
        return {"k": 0, "n": 0, "rate": None, "low": None, "high": None}
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return {
        "k": k,
        "n": n,
        "rate": round(p, 6),
        "low": round(max(0.0, center - half), 6),
        "high": round(min(1.0, center + half), 6),
    }


@dataclass(frozen=True)
class TelemetryRecord:
    """One search/audit telemetry observation emitted strictly at ``issued_tick``.

    Delayed audit labels (``audit_withdraw_label``, ``audit_stop_label``,
    ``released_outcome``, ``audit_error_bit``) remain censored until
    ``now_tick >= release_tick`` and ``not receipt_missing``.
    """

    game_id: str
    issued_tick: int
    ply: int
    legal_count: int
    root_value: float
    sims_total: int
    early_stopped: bool
    block0_overrun: bool
    deadline_miss: bool
    wall_ms: float
    move_path: tuple[int, ...] = ()
    board_key: str = ""
    requested_iters: int = 64
    chosen_move: int | None = None
    propensity: float = 1.0
    game_end_tick: int | None = None
    release_tick: int | None = None
    receipt_missing: bool = False
    audit_withdraw_label: int | None = None
    audit_stop_label: int | None = None
    released_outcome: float | None = None
    audit_error_bit: int | None = None
    rule_id: str = "mnk_3x3_3"
    evaluator_id: str = "quartz_cpu_stat"
    proposed_move: int | None = None  # recommendation, never used for credit

    def __post_init__(self) -> None:
        issued = _strict_int(self.issued_tick, "issued_tick", minimum=0)
        prop = _strict_float(self.propensity, "propensity")
        if not (0.0 < prop <= 1.0):
            raise ContractError(f"propensity must lie in (0, 1], got {prop}")
        if self.release_tick is not None:
            rel = _strict_int(self.release_tick, "release_tick", minimum=issued + 1)
        else:
            rel = None
        if self.game_end_tick is not None:
            gend = _strict_int(self.game_end_tick, "game_end_tick", minimum=issued + 1)
            if rel is not None and rel < gend:
                raise ContractError(
                    f"release_tick ({rel}) must be >= game_end_tick ({gend})"
                )

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> TelemetryRecord:
        if not isinstance(raw, Mapping):
            raise ContractError("telemetry record must be a mapping")
        _reject_forbidden_mapping(raw, where="telemetry")
        unknown = set(raw.keys()) - _ALLOWED_TELEMETRY_KEYS
        if unknown:
            raise ContractError(f"unknown telemetry keys: {sorted(str(k) for k in unknown)}")
        missing = [k for k in _REQUIRED_TELEMETRY_KEYS if k not in raw]
        if missing:
            raise ContractError(f"missing required telemetry keys: {missing}")

        gid = raw["game_id"]
        if not isinstance(gid, str) or not gid.strip():
            raise ContractError("game_id must be a nonempty string")
        issued_tick = _strict_int(raw["issued_tick"], "issued_tick", minimum=0)
        ply = _strict_int(raw["ply"], "ply", minimum=0)
        legal_count = _strict_int(raw["legal_count"], "legal_count", minimum=0)
        root_value = _strict_float(raw["root_value"], "root_value")
        sims_total = _strict_int(raw["sims_total"], "sims_total", minimum=0)
        early_stopped = _strict_bool(raw["early_stopped"], "early_stopped")
        block0_overrun = _strict_bool(raw["block0_overrun"], "block0_overrun")
        deadline_miss = _strict_bool(raw["deadline_miss"], "deadline_miss")
        wall_ms = _strict_float(raw["wall_ms"], "wall_ms")
        if wall_ms < 0.0:
            raise ContractError("wall_ms must be >= 0")

        mp_raw = raw.get("move_path", ())
        if isinstance(mp_raw, (str, bytes)) or not isinstance(mp_raw, Sequence):
            raise ContractError("move_path must be a sequence of ints")
        move_path = tuple(_strict_int(m, "move_path[i]", minimum=0) for m in mp_raw)

        propensity = _strict_float(raw.get("propensity", 1.0), "propensity")
        if not (0.0 < propensity <= 1.0):
            raise ContractError(f"propensity must lie in (0, 1], got {propensity}")

        gend_raw = raw.get("game_end_tick")
        game_end_tick: int | None
        if gend_raw is None:
            game_end_tick = None
        else:
            game_end_tick = _strict_int(gend_raw, "game_end_tick", minimum=issued_tick + 1)

        rel_raw = raw.get("release_tick")
        release_tick: int | None
        if rel_raw is None:
            release_tick = None
        else:
            release_tick = _strict_int(rel_raw, "release_tick", minimum=issued_tick + 1)
            if game_end_tick is not None and release_tick < game_end_tick:
                raise ContractError(
                    f"release_tick ({release_tick}) must be >= game_end_tick ({game_end_tick})"
                )

        receipt_missing = _strict_bool(raw.get("receipt_missing", False), "receipt_missing")

        def opt_bit(name: str) -> int | None:
            val = raw.get(name)
            if val is None:
                return None
            b = _strict_int(val, name, minimum=0)
            if b not in (0, 1):
                raise ContractError(f"{name} must be 0 or 1, got {b}")
            return b

        ro_raw = raw.get("released_outcome")
        released_outcome = None if ro_raw is None else _strict_float(ro_raw, "released_outcome")
        if released_outcome is not None and not (-1.0 <= released_outcome <= 1.0):
            raise ContractError(f"released_outcome must lie in [-1, 1], got {released_outcome}")

        pm_raw = raw.get("proposed_move")
        cm_raw = raw.get("chosen_move")
        chosen_move = None if cm_raw is None else _strict_int(cm_raw, "chosen_move", minimum=0)

        return cls(
            game_id=gid,
            issued_tick=issued_tick,
            ply=ply,
            legal_count=legal_count,
            root_value=max(-1.0, min(1.0, root_value)),
            sims_total=sims_total,
            early_stopped=early_stopped,
            block0_overrun=block0_overrun,
            deadline_miss=deadline_miss,
            wall_ms=wall_ms,
            move_path=move_path,
            board_key=str(raw.get("board_key", "")),
            requested_iters=_strict_int(raw.get("requested_iters", 64), "requested_iters", minimum=1),
            chosen_move=chosen_move,
            proposed_move=None if pm_raw is None else _strict_int(pm_raw, "proposed_move"),
            propensity=propensity,
            game_end_tick=game_end_tick,
            release_tick=release_tick,
            receipt_missing=receipt_missing,
            audit_withdraw_label=opt_bit("audit_withdraw_label"),
            audit_stop_label=opt_bit("audit_stop_label"),
            released_outcome=released_outcome,
            audit_error_bit=opt_bit("audit_error_bit"),
            rule_id=str(raw.get("rule_id", "mnk_3x3_3")),
            evaluator_id=str(raw.get("evaluator_id", "quartz_cpu_stat")),
        )


@dataclass(frozen=True)
class _HistoryState:
    steps: int = 0
    mean_root_value: float = 0.0
    mean_sims_norm: float = 0.0
    early_stop_rate: float = 0.0
    wall_norm: float = 0.0
    move_order_ema: float = 0.0
    audit_err_ema: float = 0.0


def _encode_move_order_ema(move_path: Sequence[int]) -> float:
    h = 0.0
    for mv in move_path:
        h = 0.5 * h + 0.5 * (min(int(mv), 8) / 8.0)
    return h


def compute_feature_vector(
    record: TelemetryRecord,
    history: _HistoryState | None = None,
    *,
    history_mode: str = "trajectory",
    audit_err_ema: float = 0.0,
) -> np.ndarray:
    """Build the 12-float causal feature vector strictly from pre-decision fields."""
    if history_mode not in HISTORY_MODES:
        raise ContractError(f"history_mode must be one of {HISTORY_MODES}, got {history_mode!r}")
    feat = np.zeros(FEATURE_DIM, dtype=np.float32)
    feat[0] = np.float32(min(record.ply, 9) / 9.0)
    feat[1] = np.float32(min(record.legal_count, 9) / 9.0)
    feat[2] = np.float32(max(-1.0, min(1.0, record.root_value)))
    feat[3] = np.float32(min(record.sims_total, 256) / 256.0)
    feat[4] = np.float32(1.0 if record.early_stopped else 0.0)
    feat[5] = np.float32(1.0 if (record.block0_overrun or record.deadline_miss) else 0.0)
    if history_mode == "trajectory":
        st = history if history is not None else _HistoryState()
        feat[6] = np.float32(max(-1.0, min(1.0, st.mean_root_value)))
        feat[7] = np.float32(max(0.0, min(1.0, st.mean_sims_norm)))
        feat[8] = np.float32(max(0.0, min(1.0, st.early_stop_rate)))
        feat[9] = np.float32(max(0.0, min(1.0, st.wall_norm)))
        if st.steps > 0:
            feat[10] = np.float32(max(0.0, min(1.0, st.move_order_ema)))
        elif record.move_path:
            feat[10] = np.float32(_encode_move_order_ema(record.move_path))
        feat[11] = np.float32(max(0.0, min(1.0, audit_err_ema)))
    return feat


def _advance_history(st: _HistoryState, record: TelemetryRecord) -> _HistoryState:
    n = st.steps + 1
    alpha = 0.5
    sims_n = min(record.sims_total, 256) / 256.0
    wall_n = min(record.wall_ms, 20.0) / 20.0
    es = 1.0 if record.early_stopped else 0.0
    mv_ema = _encode_move_order_ema(record.move_path) if record.move_path else st.move_order_ema
    if st.steps == 0:
        return _HistoryState(
            steps=1,
            mean_root_value=max(-1.0, min(1.0, record.root_value)),
            mean_sims_norm=sims_n,
            early_stop_rate=es,
            wall_norm=wall_n,
            move_order_ema=mv_ema,
            audit_err_ema=st.audit_err_ema,
        )
    return _HistoryState(
        steps=n,
        mean_root_value=(1.0 - alpha) * st.mean_root_value + alpha * max(-1.0, min(1.0, record.root_value)),
        mean_sims_norm=(1.0 - alpha) * st.mean_sims_norm + alpha * sims_n,
        early_stop_rate=((n - 1) * st.early_stop_rate + es) / n,
        wall_norm=(1.0 - alpha) * st.wall_norm + alpha * wall_n,
        move_order_ema=mv_ema,
        audit_err_ema=st.audit_err_ema,
    )


def _audit_legal_mask(rec: TelemetryRecord) -> np.ndarray:
    """Replay the supported game, independently of the claimed action and count."""
    if rec.rule_id != "mnk_3x3_3":
        raise ContractError("unknown rule_id for QUARTZ receipt")
    if _strict_int(rec.ply, "ply") != len(rec.move_path):
        raise ContractError("ply does not match move_path")
    game = MNK(3, 3, 3)
    state = game.initial()
    for action in rec.move_path:
        state = game.play(state, _strict_int(action, "move_path[i]"))
    if game.outcome(state) is not None:
        raise ContractError("cannot issue a receipt from a terminal state")
    mask = game.legal(state)
    if _strict_int(rec.legal_count, "legal_count") != int(mask.sum()):
        raise ContractError("legal_count does not match move_path")
    for name in ("chosen_move", "proposed_move"):
        value = getattr(rec, name)
        if value is None:
            if name == "chosen_move":
                raise ContractError("chosen_move is required for a receipt")
            continue
        move = _strict_int(value, name)
        if move >= mask.size or not mask[move]:
            raise ContractError(f"illegal {name} for move_path")
    return mask


class DelayedAuditLedger:
    """Enforces delayed-feedback censoring and missing-receipt accounting.

    Reuses G01's ``SingleReadoutContract`` validator when single-bit audit
    receipts are checked. Never releases future ticks or imputes missing
    receipts as zero.
    """

    def __init__(self, *, min_propensity: float = 0.05):
        self._registry = default_game_contract_registry()
        self._contracts_by_delay: dict[tuple[int, int], SingleReadoutContract] = {}
        self._min_propensity = _strict_float(min_propensity, "min_propensity")
        if not (1e-12 <= self._min_propensity <= 1.0):
            raise ContractError(f"min_propensity must lie in [1e-12, 1.0], got {self._min_propensity}")
        self._issued: list[TelemetryRecord] = []
        self._issued_keys: set[tuple[str, int]] = set()
        self._released_keys: set[tuple[str, int]] = set()
        self.released_history: list[TelemetryRecord] = []
        self.blocked_future_reads = 0
        self.blocked_forbidden_fields = 0
        self.missing_receipt_count = 0
        self.audit_err_ema = 0.0

    def _contract_for_delay(self, delay: int, actions: int) -> SingleReadoutContract:
        key = (delay, actions)
        contract = self._contracts_by_delay.get(key)
        if contract is None:
            contract = SingleReadoutContract(
                contract_id=f"quartz_cpu_audit_d{delay}_a{actions}",
                actions=actions,
                delay=delay,
                input_shape=(2,),
                input_dtype="float32",
                min_propensity=self._min_propensity,
                history_dependent=True,
            )
            self._registry.register(contract)
            self._contracts_by_delay[key] = contract
        return contract

    def record_issued(self, raw: TelemetryRecord | Mapping[str, Any]) -> TelemetryRecord:
        try:
            rec = raw if isinstance(raw, TelemetryRecord) else TelemetryRecord.from_mapping(raw)
        except ContractError as exc:
            if "forbidden signal field" in str(exc):
                self.blocked_forbidden_fields += 1
            raise
        ikey = (rec.game_id, rec.issued_tick)
        if ikey in self._issued_keys:
            raise ContractError(f"duplicate telemetry key (game_id={rec.game_id!r}, issued_tick={rec.issued_tick})")
        if rec.chosen_move is not None:
            _audit_legal_mask(rec)
        self._issued_keys.add(ikey)
        self._issued.append(rec)
        return rec

    def read_outcome_at(
        self,
        issued_tick: int,
        *,
        now_tick: int,
        game_id: str | None = None,
    ) -> dict[str, Any]:
        """Attempt to read an issued tick's audit receipt at ``now_tick``."""
        t_issue = _strict_int(issued_tick, "issued_tick", minimum=0)
        t_now = _strict_int(now_tick, "now_tick", minimum=0)
        if game_id is not None:
            if not isinstance(game_id, str) or not game_id.strip():
                raise ContractError("game_id must be a nonempty string")
            matches = [r for r in self._issued if r.game_id == game_id and r.issued_tick == t_issue]
            if not matches:
                self.blocked_future_reads += 1
                return {"status": "absent", "released": False, "game_id": game_id}
        else:
            matches = [r for r in self._issued if r.issued_tick == t_issue]
            if not matches:
                self.blocked_future_reads += 1
                return {"status": "absent", "released": False}
            if len(matches) > 1:
                gids = sorted({r.game_id for r in matches})
                raise ContractError(
                    f"ambiguous issued_tick={t_issue} across games {gids}; specify game_id"
                )
        rec = matches[0]
        if rec.release_tick is None or t_now < rec.release_tick:
            self.blocked_future_reads += 1
            return {"status": "censored_pending", "released": False, "game_id": rec.game_id}
        if rec.receipt_missing:
            return {"status": "missing_receipt", "released": False, "game_id": rec.game_id}
        if rec.propensity < self._min_propensity:
            raise ContractError("propensity below min_propensity")
        if rec.audit_error_bit is not None:
            _audit_legal_mask(rec)
        return {
            "status": "released",
            "released": True,
            "game_id": rec.game_id,
            "audit_withdraw_label": rec.audit_withdraw_label,
            "audit_stop_label": rec.audit_stop_label,
            "released_outcome": rec.released_outcome,
            "audit_error_bit": rec.audit_error_bit,
        }

    def release_ready(self, now_tick: int) -> list[TelemetryRecord]:
        """Release strictly receipts with ``release_tick <= now_tick`` and present receipt."""
        t_now = _strict_int(now_tick, "now_tick", minimum=0)
        newly_released: list[TelemetryRecord] = []
        for rec in self._issued:
            rkey = (rec.game_id, rec.issued_tick)
            if rkey in self._released_keys:
                continue
            if rec.release_tick is None or rec.release_tick > t_now:
                continue
            if rec.receipt_missing:
                self._released_keys.add(rkey)
                self.missing_receipt_count += 1
                continue
            if rec.release_tick <= rec.issued_tick:
                raise ContractError(
                    f"release_tick ({rec.release_tick}) must be > issued_tick ({rec.issued_tick})"
                )
            if rec.propensity < self._min_propensity:
                raise ContractError(
                    f"propensity {rec.propensity} below min_propensity {self._min_propensity}"
                )
            # Validate single-bit audit readout through G01 contract when bit present.
            if rec.audit_error_bit is not None:
                if rec.chosen_move is None:
                    raise ContractError("chosen_move is required to validate single-bit audit readout")
                delay = rec.release_tick - rec.issued_tick
                legal = _audit_legal_mask(rec)
                n_actions = int(legal.size)
                sig = SingleReadoutSignal(
                    tick=rec.issued_tick,
                    context=np.asarray([rec.root_value, float(rec.ply)], dtype=np.float32),
                    legal_mask=legal,
                    chosen_action=rec.chosen_move,
                    propensity=rec.propensity,
                    reward_bit=int(rec.audit_error_bit),
                    release_tick=rec.release_tick,
                    observed_at_tick=t_now,
                    history_path=rec.move_path,
                )
                self._contract_for_delay(delay, n_actions).validate_signal(sig)
                self.audit_err_ema = 0.7 * self.audit_err_ema + 0.3 * float(rec.audit_error_bit)
            self._released_keys.add(rkey)
            self.released_history.append(rec)
            newly_released.append(rec)
        return newly_released

    def stats(self, *, now_tick: int) -> dict[str, int]:
        t_now = _strict_int(now_tick, "now_tick", minimum=0)
        pending = sum(
            1
            for r in self._issued
            if (r.game_id, r.issued_tick) not in self._released_keys
            and (r.release_tick is None or r.release_tick > t_now)
        )
        return {
            "issued_count": len(self._issued),
            "released_count": len(self.released_history),
            "censored_pending_count": pending,
            "missing_receipt_count": self.missing_receipt_count,
            "blocked_future_reads": self.blocked_future_reads,
            "blocked_forbidden_fields": self.blocked_forbidden_fields,
        }


def build_prefix_training_samples(
    records: Sequence[TelemetryRecord | Mapping[str, Any]],
    *,
    cutoff_tick: int,
    history_mode: str = "trajectory",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build strictly causal training arrays using ONLY receipts released <= ``cutoff_tick``.

    Each sample ``i`` uses:
    - Features computed strictly from pre-decision telemetry at ``issued_tick``
      plus prior plies inside the same ``game_id`` and strictly past *released*
      audit errors (``issued_tick_src < issued_tick``, ``release_tick > issued_tick_src``,
      ``release_tick <= issued_tick``, and ``not receipt_missing``).
    - Targets released on or before ``cutoff_tick`` (``release_tick <= cutoff_tick``,
      ``release_tick > issued_tick``, ``issued_tick < cutoff_tick``,
      ``game_end_tick <= cutoff_tick`` when present, and ``not receipt_missing``).
    """
    t_cut = _strict_int(cutoff_tick, "cutoff_tick", minimum=0)
    if history_mode not in HISTORY_MODES:
        raise ContractError(f"history_mode must be one of {HISTORY_MODES}, got {history_mode!r}")

    parsed = [r if isinstance(r, TelemetryRecord) else TelemetryRecord.from_mapping(r) for r in records]
    parsed.sort(key=lambda r: (r.issued_tick, r.game_id, r.ply))
    for rec in parsed:
        if (rec.release_tick is not None and rec.release_tick <= t_cut
                and not rec.receipt_missing and (rec.audit_error_bit is not None or rec.chosen_move is not None)):
            _audit_legal_mask(rec)

    hist_by_game: dict[str, _HistoryState] = {}
    released_audit_ema = 0.0
    consumed_audit_keys: set[tuple[str, int]] = set()

    # Keep only eligible targets strictly released by cutoff_tick.
    xs: list[np.ndarray] = []
    ys: list[list[float]] = []
    dropped_future = 0
    dropped_missing = 0
    dropped_unlabeled = 0
    used_ticks: list[int] = []
    used_release_ticks: list[int] = []

    # Pre-index strictly delayed released error bits for causal lookup before each issued_tick.
    release_events = sorted(
        (
            r.release_tick,
            r.game_id,
            r.issued_tick,
            r.audit_error_bit,
        )
        for r in parsed
        if r.release_tick is not None
        and r.release_tick > r.issued_tick
        and r.release_tick <= t_cut
        and (r.game_end_tick is None or r.game_end_tick <= t_cut)
        and not r.receipt_missing
        and r.audit_error_bit is not None
    )
    rel_ptr = 0

    for rec in parsed:
        if rec.issued_tick >= t_cut:
            dropped_future += 1
            continue
        while rel_ptr < len(release_events) and release_events[rel_ptr][0] <= rec.issued_tick:
            _, rgid, itick, ebit = release_events[rel_ptr]
            ckey = (rgid, itick)
            if itick < rec.issued_tick and ckey not in consumed_audit_keys:
                released_audit_ema = 0.7 * released_audit_ema + 0.3 * float(ebit)
                consumed_audit_keys.add(ckey)
            rel_ptr += 1

        st = hist_by_game.get(rec.game_id, _HistoryState())
        feat = compute_feature_vector(rec, st, history_mode=history_mode, audit_err_ema=released_audit_ema)
        hist_by_game[rec.game_id] = _advance_history(st, rec)

        if rec.receipt_missing:
            dropped_missing += 1
            continue
        if (
            rec.release_tick is None
            or rec.release_tick <= rec.issued_tick
            or rec.release_tick > t_cut
            or (rec.game_end_tick is not None and rec.game_end_tick > t_cut)
        ):
            dropped_future += 1
            continue
        if (
            rec.audit_withdraw_label is None
            or rec.audit_stop_label is None
            or rec.released_outcome is None
        ):
            dropped_unlabeled += 1
            continue
        residual = max(-1.0, min(1.0, rec.released_outcome - rec.root_value))
        xs.append(feat)
        ys.append([float(rec.audit_withdraw_label), float(rec.audit_stop_label), float(residual)])
        used_ticks.append(rec.issued_tick)
        used_release_ticks.append(rec.release_tick)

    if not xs:
        x_arr = np.zeros((0, FEATURE_DIM), dtype=np.float32)
        y_arr = np.zeros((0, 3), dtype=np.float32)
    else:
        x_arr = np.stack(xs, axis=0).astype(np.float32, copy=False)
        y_arr = np.asarray(ys, dtype=np.float32)

    meta = {
        "cutoff_tick": t_cut,
        "history_mode": history_mode,
        "used_samples": int(len(xs)),
        "dropped_future_or_pending": int(dropped_future),
        "dropped_missing_receipt": int(dropped_missing),
        "dropped_unlabeled": int(dropped_unlabeled),
        "max_used_issued_tick": max(used_ticks) if used_ticks else None,
        "max_used_release_tick": max(used_release_ticks) if used_release_ticks else None,
        "dataset_sha256": sha256_bytes(x_arr.tobytes() + y_arr.tobytes()),
    }
    return x_arr, y_arr, meta


def _import_torch():
    """Lazy torch import so bare ``clipr_net`` and ``clipr_net.quartz_cpu`` stay torch-free."""
    import torch

    return torch


def _canonical_weights_bytes(arch_cfg: Mapping[str, Any], tensors: Mapping[str, np.ndarray]) -> bytes:
    names = sorted(tensors.keys())
    tensor_meta = []
    payload_parts = []
    for name in names:
        arr = np.ascontiguousarray(tensors[name], dtype="<f4")
        tensor_meta.append({"name": name, "shape": list(arr.shape), "nbytes": int(arr.nbytes)})
        payload_parts.append(arr.tobytes())
    manifest = {"arch_cfg": dict(sorted(arch_cfg.items())), "tensors": tensor_meta}
    header = (json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    return CLPRCPU_MAGIC + header + b"".join(payload_parts)


def save_controller_weights(
    path: str | os.PathLike[str],
    arch_cfg: Mapping[str, Any],
    tensors: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    blob = _canonical_weights_bytes(arch_cfg, tensors)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(blob)
    digest = sha256_bytes(blob)
    param_count = int(sum(int(np.asarray(v).size) for v in tensors.values()))
    return {
        "weights_sha256": digest,
        "bytes": len(blob),
        "param_count": param_count,
        "tensor_count": len(tensors),
    }


def load_controller_weights(path: str | os.PathLike[str]) -> tuple[dict[str, Any], dict[str, np.ndarray], str]:
    blob = Path(path).read_bytes()
    if not blob.startswith(CLPRCPU_MAGIC):
        raise ContractError("invalid CLPRCPU01 magic header")
    rest = blob[len(CLPRCPU_MAGIC) :]
    nl = rest.find(b"\n")
    if nl < 0:
        raise ContractError("corrupt CLPRCPU01 manifest line")
    manifest = json.loads(rest[:nl].decode("utf-8"))
    payload = rest[nl + 1 :]
    offset = 0
    tensors: dict[str, np.ndarray] = {}
    for item in manifest["tensors"]:
        nbytes = int(item["nbytes"])
        if offset + nbytes > len(payload):
            raise ContractError(f"truncated tensor {item['name']!r}")
        arr = np.frombuffer(payload[offset : offset + nbytes], dtype="<f4").reshape(item["shape"]).copy()
        tensors[str(item["name"])] = arr
        offset += nbytes
    if offset != len(payload):
        raise ContractError("unexpected trailing bytes in CLPRCPU01 payload")
    return dict(manifest["arch_cfg"]), tensors, sha256_bytes(blob)


def _cpu_mlp_forward_numpy(tensors: Mapping[str, np.ndarray], feat: np.ndarray) -> np.ndarray:
    """Fast deterministic FP32 CPU inference matching the PyTorch MLP exactly."""
    w0 = tensors["0.weight"]
    b0 = tensors["0.bias"]
    w1 = tensors["2.weight"]
    b1 = tensors["2.bias"]
    h = np.tanh(w0 @ feat + b0)
    out = w1 @ h + b1
    return out.astype(np.float32, copy=False)


def train_cpu_controller(
    records: Sequence[TelemetryRecord | Mapping[str, Any]],
    *,
    cutoff_tick: int,
    seed: int = 26040101,
    epochs: int = 40,
    lr: float = 0.03,
    hidden_dim: int = 24,
    history_mode: str = "trajectory",
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any]]:
    """Train the lightweight PyTorch CPU feedback MLP strictly on past released telemetry."""
    if epochs < 1 or hidden_dim < 4:
        raise ContractError("epochs >= 1 and hidden_dim >= 4 required")
    x_np, y_np, data_meta = build_prefix_training_samples(
        records,
        cutoff_tick=cutoff_tick,
        history_mode=history_mode,
    )
    if x_np.shape[0] == 0:
        raise ContractError("no released past telemetry samples available before cutoff_tick")

    torch = _import_torch()
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(int(seed))
    nn = torch.nn

    model = nn.Sequential(
        nn.Linear(FEATURE_DIM, int(hidden_dim)),
        nn.Tanh(),
        nn.Linear(int(hidden_dim), 3),
    )
    opt = torch.optim.Adam(model.parameters(), lr=float(lr))
    bce = nn.BCEWithLogitsLoss()
    mse = nn.MSELoss()

    tx = torch.from_numpy(x_np)
    ty_w = torch.from_numpy(y_np[:, 0])
    ty_s = torch.from_numpy(y_np[:, 1])
    ty_r = torch.from_numpy(y_np[:, 2])

    model.train()
    first_loss = 0.0
    final_loss = 0.0
    for ep in range(int(epochs)):
        opt.zero_grad(set_to_none=True)
        out = model(tx)
        loss = bce(out[:, 0], ty_w) + bce(out[:, 1], ty_s) + 0.5 * mse(torch.tanh(out[:, 2]), ty_r)
        loss.backward()
        opt.step()
        val = float(loss.detach().cpu().item())
        if ep == 0:
            first_loss = val
        final_loss = val

    model.eval()
    with torch.no_grad():
        torch_out = model(tx).cpu().numpy().astype(np.float32)

    tensors = {k: v.detach().cpu().numpy().astype(np.float32, copy=True) for k, v in model.state_dict().items()}
    np_out = np.stack([_cpu_mlp_forward_numpy(tensors, row) for row in x_np], axis=0)
    parity_max_diff = float(np.max(np.abs(torch_out - np_out)))

    arch_cfg = {
        "arch": DEFAULT_ARCH_CFG["arch"],
        "in_dim": FEATURE_DIM,
        "hidden_dim": int(hidden_dim),
        "out_dim": 3,
        "history_mode": history_mode,
        "feature_schema": FEATURE_SCHEMA,
    }
    blob = _canonical_weights_bytes(arch_cfg, tensors)
    digest = sha256_bytes(blob)
    param_count = int(sum(v.size for v in tensors.values()))

    meta = {
        "seed": int(seed),
        "epochs": int(epochs),
        "lr": float(lr),
        "hidden_dim": int(hidden_dim),
        "param_count": param_count,
        "tensor_count": len(tensors),
        "weights_sha256": digest,
        "weights_bytes": len(blob),
        "first_loss": round(first_loss, 6),
        "final_loss": round(final_loss, 6),
        "torch_vs_numpy_max_abs_diff": parity_max_diff,
        "training_data": data_meta,
    }
    return arch_cfg, tensors, meta


@dataclass(frozen=True)
class ControllerDecision:
    """Explicit authority-separated output of one CPU feedback controller step."""

    requested_mode: str
    effective_mode: str
    applied_to_search: bool
    bypassed: bool
    bypass_reason: str | None
    advisory_action: str
    effective_action: str
    requested_way: str
    effective_way: str
    requested_iters: int
    effective_iters: int
    withdraw_prob: float
    stop_prob: float
    value_residual: float
    adjusted_root_value: float
    elapsed_us: float
    cpu_budget_us: int
    memo_key_digest: str
    history_steps: int


class WithdrawalLeaseTracker:
    """Tracks withdrawal episodes, wrongful withdrawals, and post-clear return latency."""

    def __init__(self, *, clean_audits_to_return: int = 5):
        self._k_return = _strict_int(clean_audits_to_return, "clean_audits_to_return", minimum=1)
        self.withdrawn = False
        self._consecutive_clean = 0
        self._withdraw_start_tick: int | None = None
        self.withdraw_events = 0
        self.return_latencies: list[float] = []
        self.censored_non_returns = 0

    def reset_episode(self) -> None:
        self.withdrawn = False
        self._consecutive_clean = 0
        self._withdraw_start_tick = None

    def step(self, tick: int, *, withdraw_signal: bool, fault_active: bool, audit_released: bool) -> dict[str, Any]:
        t = _strict_int(tick, "tick", minimum=0)
        entered = False
        returned = False
        wrongful = False
        if not self.withdrawn:
            if withdraw_signal:
                self.withdrawn = True
                self._consecutive_clean = 0
                self._withdraw_start_tick = t
                self.withdraw_events += 1
                entered = True
                wrongful = not fault_active
        else:
            if audit_released:
                if (not fault_active) and (not withdraw_signal):
                    self._consecutive_clean += 1
                    if self._consecutive_clean >= self._k_return:
                        lat = float(t - int(self._withdraw_start_tick))
                        self.return_latencies.append(lat)
                        self.withdrawn = False
                        self._consecutive_clean = 0
                        self._withdraw_start_tick = None
                        returned = True
                else:
                    self._consecutive_clean = 0
        return {
            "withdrawn": self.withdrawn,
            "entered_withdrawal": entered,
            "wrongful_withdrawal": wrongful,
            "returned_to_active": returned,
        }

    def close_episode(self) -> None:
        if self.withdrawn:
            self.censored_non_returns += 1
        self.reset_episode()

    def latency_summary(self, *, coverage: float = 0.95) -> dict[str, Any]:
        samples = list(self.return_latencies) + [math.inf] * self.censored_non_returns
        if not samples:
            return {"n": 0, "censored": 0, "median": None, "lower": None, "upper": None, "achievable": False}
        iv = order_statistic_interval(samples, quantile=0.5, coverage=coverage)
        def _fmt(v: Any) -> float | str | None:
            if v is None:
                return None
            return "inf" if math.isinf(float(v)) else round(float(v), 4)
        return {
            "n": int(iv["n"]),
            "returned": len(self.return_latencies),
            "censored": self.censored_non_returns,
            "median": _fmt(iv["median"]),
            "lower": _fmt(iv["lower"]),
            "upper": _fmt(iv["upper"]),
            "achievable": bool(iv["achievable"]),
            "exact_coverage": None if iv["exact_coverage"] is None else round(float(iv["exact_coverage"]), 6),
        }


class QuartzCpuController:
    """Authority-separated CPU feedback controller with G01 memo partitioning.

    Default ``mode`` is ``"observe_only"``: it scores released telemetry without
    modifying search way, iterations, or returned state value. Active authority
    requires explicit ``mode="active"`` and is automatically revoked when the
    path-dependence safety gate or repeated CPU budget overruns fire.
    """

    def __init__(
        self,
        arch_cfg: Mapping[str, Any],
        tensors: Mapping[str, np.ndarray],
        *,
        mode: str = DEFAULT_AUTHORITY_MODE,
        history_mode: str | None = None,
        cpu_budget_us: int = 2000,
        low_iters: int = 16,
        withdraw_threshold: float = 0.60,
        stop_threshold: float = 0.60,
        max_consecutive_overruns: int = 2,
        enable_memo: bool = True,
        path_keyed_memo: bool = True,
        rng_seed: int = 26040101,
        rule_id: str = "mnk_3x3_3",
        evaluator_id: str = "clipr_quartz_cpu_v1",
        generation: int = 0,
    ):
        if mode not in AUTHORITY_MODES:
            raise ContractError(f"mode must be one of {AUTHORITY_MODES}, got {mode!r}")
        hmode = str(history_mode if history_mode is not None else arch_cfg.get("history_mode", "trajectory"))
        if hmode not in HISTORY_MODES:
            raise ContractError(f"history_mode must be one of {HISTORY_MODES}, got {hmode!r}")
        self.arch_cfg = dict(arch_cfg)
        self.tensors = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in tensors.items()}
        self.weights_sha256 = sha256_bytes(_canonical_weights_bytes(self.arch_cfg, self.tensors))
        self.mode = mode
        self.history_mode = hmode
        self.cpu_budget_us = _strict_int(cpu_budget_us, "cpu_budget_us", minimum=1)
        self.low_iters = _strict_int(low_iters, "low_iters", minimum=1)
        self.withdraw_threshold = _strict_float(withdraw_threshold, "withdraw_threshold")
        self.stop_threshold = _strict_float(stop_threshold, "stop_threshold")
        self.max_consecutive_overruns = _strict_int(max_consecutive_overruns, "max_consecutive_overruns", minimum=1)
        self.path_keyed_memo = bool(path_keyed_memo)
        self.rule_id = str(rule_id)
        self.evaluator_id = str(evaluator_id)
        self.generation = _strict_int(generation, "generation", minimum=0)
        self._rng_seed = int(rng_seed)
        self._rng_key = canonical_rng_key(self._rng_seed, "cpu_controller", self.generation)

        self.authority_restricted = False
        self.restriction_reason: str | None = None
        self.cpu_overrun_count = 0
        self.consecutive_overruns = 0
        self.fallback_to_observe_count = 0
        self.fault_bypass_count = 0
        self.step_count = 0
        self.resets_count = 0
        self._game_id: str | None = None
        self._history = _HistoryState()
        self.ledger = DelayedAuditLedger()
        self._memo = PartitionedGameCache(
            enabled=bool(enable_memo),
            expected_rule_id=self.rule_id,
            expected_weights_sha256=self.weights_sha256,
            expected_generation=self.generation,
            expected_evaluator_id=self.evaluator_id,
        )

    def set_mode(self, mode: str) -> None:
        if mode not in AUTHORITY_MODES:
            raise ContractError(f"mode must be one of {AUTHORITY_MODES}, got {mode!r}")
        if mode == "active" and self.authority_restricted:
            raise ContractError(f"active authority restricted: {self.restriction_reason}")
        self.mode = mode

    def restrict_to_observe_only(self, reason: str) -> None:
        if not isinstance(reason, str) or not reason.strip():
            raise ContractError("restriction reason must be a nonempty string")
        self.authority_restricted = True
        self.restriction_reason = reason
        self.mode = "observe_only"

    def reset_game(self, game_id: str | None = None, *, reset_audit_state: bool = True) -> None:
        """Clear all per-game rolling state so zero cross-game telemetry can leak."""
        self._game_id = game_id
        self._history = _HistoryState()
        self.consecutive_overruns = 0
        self.resets_count += 1
        if reset_audit_state:
            self.ledger = DelayedAuditLedger()
        self._memo.drop_all()

    def history_snapshot(self) -> dict[str, Any]:
        return {
            "game_id": self._game_id,
            "steps": self._history.steps,
            "mean_root_value": round(self._history.mean_root_value, 6),
            "mean_sims_norm": round(self._history.mean_sims_norm, 6),
            "early_stop_rate": round(self._history.early_stop_rate, 6),
            "wall_norm": round(self._history.wall_norm, 6),
            "move_order_ema": round(self._history.move_order_ema, 6),
            "audit_err_ema": round(self.ledger.audit_err_ema, 6),
        }

    def _build_key(self, rec: TelemetryRecord, feat: np.ndarray | None = None) -> GameMemoKey:
        state_str = rec.board_key if rec.board_key else f"ply={rec.ply}|leg={rec.legal_count}|rv={rec.root_value:.6f}"
        is_hist = self.history_mode == "trajectory"
        use_path = self.path_keyed_memo and is_hist
        pkey = canonical_path_key(rec.move_path) if use_path else None
        if feat is None:
            rkey = self._rng_key
        else:
            feat_idx = int.from_bytes(hashlib.blake2b(feat.tobytes(), digest_size=8).digest(), "little")
            rkey = canonical_rng_key(self._rng_seed, "cpu_controller", feat_idx)
        return build_game_memo_key(
            state_key=state_str.encode("utf-8"),
            path_key=pkey,
            rng_key=rkey,
            rule_id=self.rule_id,
            weights_sha256=self.weights_sha256,
            generation=self.generation,
            evaluator_id=self.evaluator_id,
            history_dependent=use_path,
        )

    def _bypass_decision(
        self,
        rec: TelemetryRecord,
        *,
        requested_mode: str,
        requested_way: str,
        elapsed_us: float,
        reason: str,
        memo_digest: str = "",
    ) -> ControllerDecision:
        self.fallback_to_observe_count += 1
        return ControllerDecision(
            requested_mode=requested_mode,
            effective_mode="observe_only",
            applied_to_search=False,
            bypassed=True,
            bypass_reason=reason,
            advisory_action="bypass_to_direct",
            effective_action="observe_only_bypass",
            requested_way=requested_way,
            effective_way=requested_way,
            requested_iters=rec.requested_iters,
            effective_iters=rec.requested_iters,
            withdraw_prob=0.0,
            stop_prob=0.0,
            value_residual=0.0,
            adjusted_root_value=rec.root_value,
            elapsed_us=round(elapsed_us, 3),
            cpu_budget_us=self.cpu_budget_us,
            memo_key_digest=memo_digest,
            history_steps=self._history.steps,
        )

    def step(
        self,
        raw: TelemetryRecord | Mapping[str, Any],
        *,
        requested_way: str = "cpu",
        simulated_overhead_us: float = 0.0,
        inject_fault: str | None = None,
    ) -> ControllerDecision:
        """Process one released search telemetry event and return an authority-separated decision."""
        rec = raw if isinstance(raw, TelemetryRecord) else TelemetryRecord.from_mapping(raw)
        if self._game_id is not None and rec.game_id != self._game_id:
            self.reset_game(rec.game_id, reset_audit_state=False)
        elif self._game_id is None:
            self._game_id = rec.game_id

        req_mode = self.mode
        t0 = time.perf_counter_ns()
        self.ledger.release_ready(rec.issued_tick)
        self.step_count += 1
        obs_path = rec.move_path if (self.history_mode == "trajectory" and rec.move_path) else None
        key_digest = ""

        try:
            if inject_fault == "raise":
                raise RuntimeError("injected controller fault")
            feat = compute_feature_vector(
                rec,
                self._history,
                history_mode=self.history_mode,
                audit_err_ema=self.ledger.audit_err_ema,
            )
            key = self._build_key(rec, feat)
            key_digest = sha256_bytes(key.canonical_bytes())

            def _compute() -> dict[str, float]:
                logits = _cpu_mlp_forward_numpy(self.tensors, feat)
                if inject_fault == "nan":
                    logits = logits.copy()
                    logits[0] = np.float32("nan")
                if not bool(np.all(np.isfinite(logits))):
                    raise ContractError("non_finite_controller_output")
                return {
                    "withdraw_prob": _sigmoid(float(logits[0])),
                    "stop_prob": _sigmoid(float(logits[1])),
                    "value_residual": _tanh(float(logits[2])),
                }

            out = self._memo.evaluate(
                key,
                _compute,
                observed_path=obs_path,
                history_dependent=(self.path_keyed_memo and self.history_mode == "trajectory"),
            )
            w_prob = float(out["withdraw_prob"])
            s_prob = float(out["stop_prob"])
            v_res = float(out["value_residual"])
        except Exception as exc:
            elapsed_us = (time.perf_counter_ns() - t0) / 1000.0 + max(0.0, float(simulated_overhead_us))
            self.fault_bypass_count += 1
            self._history = _advance_history(self._history, rec)
            reason = (
                "non_finite_output"
                if "non_finite" in str(exc)
                else ("path_aliasing_blocked" if "path" in str(exc).lower() and "alias" in str(exc).lower() else "inference_exception")
            )
            return self._bypass_decision(
                rec,
                requested_mode=req_mode,
                requested_way=requested_way,
                elapsed_us=elapsed_us,
                reason=reason,
                memo_digest=key_digest,
            )

        elapsed_us = (time.perf_counter_ns() - t0) / 1000.0 + max(0.0, float(simulated_overhead_us))
        if elapsed_us > float(self.cpu_budget_us):
            self.cpu_overrun_count += 1
            self.consecutive_overruns += 1
            if self.consecutive_overruns >= self.max_consecutive_overruns and not self.authority_restricted:
                self.restrict_to_observe_only("cpu_budget_overrun_limit")
            self._history = _advance_history(self._history, rec)
            return self._bypass_decision(
                rec,
                requested_mode=req_mode,
                requested_way=requested_way,
                elapsed_us=elapsed_us,
                reason="cpu_budget_overrun",
                memo_digest=key_digest,
            )

        self.consecutive_overruns = 0
        if w_prob >= self.withdraw_threshold:
            advisory = "withdraw_to_direct"
        elif s_prob >= self.stop_threshold:
            advisory = "early_stop_low_iters"
        else:
            advisory = "continue_cpu"

        active_allowed = (req_mode == "active") and (not self.authority_restricted)
        if active_allowed:
            eff_mode = "active"
            applied = True
            eff_action = advisory
            eff_way = "direct" if advisory == "withdraw_to_direct" else requested_way
            eff_iters = min(rec.requested_iters, self.low_iters) if advisory == "early_stop_low_iters" else rec.requested_iters
            adj_val = max(-1.0, min(1.0, rec.root_value + 0.25 * v_res))
        else:
            eff_mode = "observe_only"
            applied = False
            eff_action = "observe_only_log"
            eff_way = requested_way
            eff_iters = rec.requested_iters
            adj_val = rec.root_value

        self._history = _advance_history(self._history, rec)
        return ControllerDecision(
            requested_mode=req_mode,
            effective_mode=eff_mode,
            applied_to_search=applied,
            bypassed=False,
            bypass_reason=None,
            advisory_action=advisory,
            effective_action=eff_action,
            requested_way=requested_way,
            effective_way=eff_way,
            requested_iters=rec.requested_iters,
            effective_iters=eff_iters,
            withdraw_prob=round(w_prob, 6),
            stop_prob=round(s_prob, 6),
            value_residual=round(v_res, 6),
            adjusted_root_value=round(adj_val, 6),
            elapsed_us=round(elapsed_us, 3),
            cpu_budget_us=self.cpu_budget_us,
            memo_key_digest=key_digest,
            history_steps=self._history.steps,
        )


def enforce_path_safety_gate(
    controller: QuartzCpuController,
    path_audit: Mapping[str, Any],
    *,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Apply the G04 fail rule: fail closed to ``observe_only`` on contamination or bad audit."""
    tol_f = _strict_float(tol, "tol")
    if tol_f < 0.0:
        raise ContractError(f"tol must be >= 0, got {tol_f}")

    audit_errors: list[str] = []
    if not isinstance(path_audit, Mapping):
        audit_errors.append("path_audit_not_mapping")
        parsed_floats: dict[str, float] = {}
        parsed_ints: dict[str, int] = {}
    else:
        parsed_floats = {}
        for k in ("active_max_score_diff", "active_max_adjusted_value_diff"):
            if k not in path_audit:
                audit_errors.append(f"missing:{k}")
                continue
            v = path_audit[k]
            if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
                audit_errors.append(f"invalid_type:{k}")
                continue
            fv = float(v)
            if not math.isfinite(fv) or fv < 0.0:
                audit_errors.append(f"non_finite_or_negative:{k}")
                continue
            parsed_floats[k] = fv

        parsed_ints = {}
        for k in ("active_decision_flips", "quartz_active_eval_flips"):
            if k not in path_audit:
                audit_errors.append(f"missing:{k}")
                continue
            v = path_audit[k]
            if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
                audit_errors.append(f"invalid_type:{k}")
                continue
            iv = int(v)
            if iv < 0:
                audit_errors.append(f"negative:{k}")
                continue
            parsed_ints[k] = iv

    if audit_errors:
        controller.restrict_to_observe_only("invalid_or_missing_path_audit")
        return {
            "contaminated": True,
            "tolerance": tol_f,
            "authority_restricted": controller.authority_restricted,
            "effective_mode": controller.mode,
            "restriction_reason": controller.restriction_reason,
            "audit_errors": audit_errors,
        }

    max_score_diff = parsed_floats["active_max_score_diff"]
    max_adj_val_diff = parsed_floats["active_max_adjusted_value_diff"]
    decision_flips = parsed_ints["active_decision_flips"]
    quartz_eval_flips = parsed_ints["quartz_active_eval_flips"]
    contaminated = bool(
        max_score_diff > tol_f
        or max_adj_val_diff > tol_f
        or decision_flips > 0
        or quartz_eval_flips > 0
    )
    if contaminated:
        controller.restrict_to_observe_only("path_dependent_evaluation_contamination")
    return {
        "contaminated": contaminated,
        "tolerance": tol_f,
        "authority_restricted": controller.authority_restricted,
        "effective_mode": controller.mode,
        "restriction_reason": controller.restriction_reason,
        "audit_errors": [],
    }
