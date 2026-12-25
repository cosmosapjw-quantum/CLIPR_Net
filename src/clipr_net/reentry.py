"""Opt-in randomized audits of a withdrawn six-bit guard.

Use one long-lived owner and an honest monotone stream clock. Freeze the two
table decisions before each private fair coin. The environment reads only the
returned action, then supplies its bit at the declared delayed tick. For
differing actions the signed statistic (2*T-1)*(2*bit-1) is in [-1, 1].
Conditional on pre-coin history its mean is challenger minus direct reward
if assignment is independent of both potential rewards. Equal actions score
zero. A union bound over epochs e and issued prefixes n spends
alpha/[e(e+1)n(n+1)] on each one-sided Hoeffding bound. Use the longest
complete issuance prefix, never the available-case mean.

Coverage concerns average gain on audited past contexts. A restart is a
fresh trial, not a certificate of future performance. The caller must bind
the actual clock, decision functions and reward-equivalent cost schedule,
maintain this owner across epochs, and keep its design RNG independent of
the environment. There is no persistence or multi-writer guarantee.
"""

from __future__ import annotations

import copy
import fcntl
import hashlib
import json
import math
import os
import tempfile
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np

from .contract import ContractError
from .decision import ARMS

__all__ = [
    "GuardReentry",
    "Trial",
    "WAL_SCHEMA",
    "BUDGET_SCHEMA",
    "K2_KEY_SCHEMA",
    "FAMILY_SCHEMA",
    "DEFAULT_ALPHA_TOT",
    "DEFAULT_TOLERANCE",
    "DEFAULT_LAM",
    "DEFAULT_WINDOW",
    "DEFAULT_ALARM",
    "DEFAULT_PILOT_P0_MAX",
    "DEFAULT_ELOND_MIN_THETA",
    "NO_LICENSE_EXPOSURE",
    "compute_family_id",
    "compute_k2_key",
    "double_index_alpha",
    "global_index_alpha",
    "n_star_for_alpha",
    "kkt_stage_allocation",
    "PipeAlphaBudget",
    "elond_threshold",
    "ELondTracker",
    "bernstein_cusum_threshold",
    "l95_c_le",
    "expected_audits_to_license",
    "robustness_for_l_lo",
    "order_statistic_interval",
    "PersistentErrorBudget",
    "LeaseStateMachine",
]


def _index(x, maximum=None):
    return (isinstance(x, Integral) and not isinstance(x, bool) and x >= 0
            and (maximum is None or x <= maximum))


@dataclass(frozen=True)
class Trial:
    scope: str
    epoch: int
    tick: int
    due: int
    direct: int
    challenger: int
    treatment: int
    action: int
    treatment_probability: float = 0.5

    @property
    def action_probability(self):
        return 1.0 if self.direct == self.challenger else self.treatment_probability


class GuardReentry:
    """Audit contiguous future ticks. Audit calls are outside ordinary Bank calls."""

    def __init__(self, policy, *, seed, alpha=0.05):
        if policy.name != "guard" or not 0 < alpha < 1:
            raise ContractError("need a guard and alpha in (0,1)")
        if getattr(policy, "_audit_owner", None) is not None:
            raise ContractError("retain the original audit owner and its alpha spending")
        self._rng = np.random.default_rng(seed)
        self._policy, self._alpha = policy, float(alpha)
        self._epoch = self._reads = self._calls = 0
        self._charged = 0.0
        self._clock = self._reserved = -1
        self._history = []
        self._open = False
        policy._audit_owner = self

    def begin(self, *, now, start, size, delay, cost, audit_cost=0.0):
        """Reserve the entire interval while withdrawn, including the delay tail.

        cost is incremental future cost per decision. audit_cost is extra cost
        per probe. Both are predeclared in units of a correct answer. The
        conservative restart test deducts both per tick, giving no implicit
        credit for speculative future reuse.
        """
        if self._open or not self._policy.withdrawn:
            raise ContractError("begin only while withdrawn with no open audit")
        if (not all(_index(x) for x in (now, start, size, delay)) or not size or not delay
                or now < self._clock or start <= max(now, self._reserved)):
            raise ContractError("need fresh future ticks, positive size and positive delay")
        if any(not math.isfinite(c) or c < 0 for c in (cost, audit_cost)):
            raise ContractError("costs must be finite and nonnegative")
        self._clock, self._start, self._size, self._delay = map(int, (now, start, size, delay))
        self._reserved = self._start + self._size - 1 + self._delay
        self._cost, self._audit_cost = float(cost), float(audit_cost)
        self._epoch += 1
        self._scope = self._policy.guard_scope
        self._issued, self._bits = [], {}
        self._prefix = self._sum = 0
        self._open = True

    def _check(self):
        if not self._open or not self._policy.withdrawn or self._policy.guard_scope != self._scope:
            raise ContractError("closed or stale audit")

    def issue(self, tick, direct, challenger):
        """Commit both arm choices, then randomize. Return the single arm to read."""
        self._check()
        if (not _index(tick) or tick != self._start + len(self._issued)
                or tick < self._clock or len(self._issued) >= self._size):
            raise ContractError("one issue per reserved tick, in order")
        if not (_index(direct, ARMS) and _index(challenger, ARMS)):
            raise ContractError("invalid arm")
        self._clock, direct, challenger = int(tick), int(direct), int(challenger)
        treatment = int(self._rng.integers(2))
        action = challenger if treatment else direct
        trial = Trial(self._scope, self._epoch, self._clock, self._clock + self._delay,
                      direct, challenger, treatment, action)
        self._issued.append(trial)
        self._calls += 1
        self._reads += 1
        self._charged += self._audit_cost
        return trial

    def observe(self, ticket, tick, bit):
        """Accept one delayed bit for the original issuance, exactly when due."""
        self._check()
        if (not isinstance(ticket, Trial) or not _index(tick)
                or tick < self._clock or tick != ticket.due or not _index(bit, 1)):
            raise ContractError("invalid or mistimed response")
        i = ticket.tick - self._start
        if not 0 <= i < len(self._issued) or ticket is not self._issued[i] or i in self._bits:
            raise ContractError("stale, foreign or duplicate response")
        self._clock = int(tick)
        self._bits[i] = int(bit)
        while self._prefix in self._bits:
            t = self._issued[self._prefix]
            if t.direct != t.challenger:
                self._sum += (2 * t.treatment - 1) * (2 * self._bits[self._prefix] - 1)
            self._prefix += 1

    def evidence(self):
        """Running lower confidence bound. Only finish can authorize a reset."""
        self._check()
        n, e = self._prefix, self._epoch
        spend = self._alpha / (e * (e + 1))
        gain = self._sum / n if n else None
        radius = math.sqrt(2 * math.log(n * (n + 1) / spend) / n) if n else None
        lower = gain - radius - self._cost - self._audit_cost if n else None
        return dict(scope=self._scope, epoch=e, epoch_alpha=spend, start=self._start,
                    size=self._size, delay=self._delay, cost=self._cost, audit_cost=self._audit_cost,
                    issued=len(self._issued), responses=len(self._bits), prefix=n,
                    gain=gain, radius=radius, lower_net=lower)

    def finish(self):
        """Close all prespecified ticks or refuse. No early successful stopping.

        A complete epoch with a positive net lower bound opens the first unused
        scope audit-{epoch}-{start}[.k]; a refused reset is recorded under
        `refused`.
        """
        result = self.evidence()
        if self._prefix != self._size:
            raise ContractError("incomplete interval, wait for all bits or abort")
        result["reset"] = result["lower_net"] > 0
        result["next_scope"] = None
        result["refused"] = None
        if result["reset"]:
            base = f"audit-{self._epoch}-{self._start}"
            name = base
            suffix = 1
            while name in self._policy._scopes:
                name = f"{base}.{suffix}"
                suffix += 1
            try:
                self._policy.reset_guard(scope=name)
            except ContractError as exc:
                result["reset"] = False
                result["refused"] = str(exc)
            else:
                result["next_scope"] = name
        return self._close(result)

    def abort(self):
        """Censor without a restart. Both the interval and epoch alpha remain spent."""
        if not self._open:
            raise ContractError("no open audit")
        return self._close(dict(scope=self._scope, epoch=self._epoch, start=self._start,
                                size=self._size, delay=self._delay, cost=self._cost,
                                audit_cost=self._audit_cost, reset=False, aborted=True,
                                epoch_alpha=self._alpha / (self._epoch * (self._epoch + 1))))

    def _close(self, result):
        log = tuple((t, self._bits.get(i)) for i, t in enumerate(self._issued))
        self._history.append((result.copy(), log))
        self._open = False
        return result

    @property
    def history(self):
        return tuple((result.copy(), log) for result, log in self._history)

    @property
    def counters(self):
        return dict(audit_challenger_calls=self._calls, audit_reads_issued=self._reads,
                    audit_cost=self._charged, alpha_spent=self._alpha * self._epoch / (self._epoch + 1))


# ---------------------------------------------------------------------------
# Research-only lease, persistence, error-budget, and robustness helpers
# (v1.1.0.dev0; unused by the default direct/mlp path and GuardReentry).
# ---------------------------------------------------------------------------

WAL_SCHEMA = "clipr-reentry-wal/1"
BUDGET_SCHEMA = "clipr-reentry-budget/1"
K2_KEY_SCHEMA = "clipr-reentry-k2/1"
FAMILY_SCHEMA = "clipr-reentry-family/1"

DEFAULT_ALPHA_TOT = 0.05
DEFAULT_TOLERANCE = 0.10
DEFAULT_LAM = 0.4
DEFAULT_WINDOW = 32
DEFAULT_ALARM = 7
DEFAULT_PILOT_P0_MAX = 0.01
DEFAULT_ELOND_MIN_THETA = 20.0
NO_LICENSE_EXPOSURE = "NO_LICENSE_EXPOSURE"

_GENESIS_SHA = "0" * 64
_ALPHA_EPS = 1e-15
_REQUIRED_FAMILY_DESIGN_KEYS = frozenset({
    "tau",
    "lam",
    "window",
    "alarm",
    "alpha_f",
    "spending_seq",
    "q",
    "u",
    "back_off",
    "rho_0",
})
_FORBIDDEN_TRUTH_KEYS = frozenset({
    "p0",
    "p1",
    "p_0",
    "p_1",
    "true_mask",
    "true_support",
    "support_truth",
    "taus",
    "tau1",
    "tau2",
    "change_points",
    "regime",
    "regime_label",
    "context_law",
    "generator_id",
    "gen_id",
    "world",
    "oracle",
    "potential_rewards",
    "unselected_outcome",
    "future_outcomes",
    "truth",
})


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256_hex(data: str | bytes) -> str:
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def _strict_pos_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < 1:
        raise ContractError(f"{name} must be a positive integer")
    return int(value)


def _strict_nonneg_int_val(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < 0:
        raise ContractError(f"{name} must be a non-negative integer")
    return int(value)


def _strict_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, Fraction, np.floating, np.integer)):
        raise ContractError(f"{name} must be a finite real number")
    out = float(value)
    if not math.isfinite(out):
        raise ContractError(f"{name} must be finite")
    return out


def _strict_nonempty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{name} must be a nonempty string")
    return value.strip()


def _reject_forbidden_keys(obj: Any, path: str = "") -> None:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            ks = str(k)
            if ks in _FORBIDDEN_TRUTH_KEYS or ks.lower() in _FORBIDDEN_TRUTH_KEYS:
                raise ContractError(f"forbidden generator-truth field at {path or 'root'}.{ks}")
            _reject_forbidden_keys(v, f"{path}.{ks}" if path else ks)
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _reject_forbidden_keys(item, f"{path}[{idx}]")


def _fsync_dir(directory: Path) -> None:
    fd = os.open(str(directory), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> str:
    encoded = _canonical_json(payload).encode("utf-8") + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
        _fsync_dir(path.parent)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return _sha256_hex(encoded)


def compute_family_id(
    study_id: str,
    stream_task_id: str,
    controller_design: Mapping[str, Any],
) -> tuple[str, dict[str, Any]]:
    """Compute canonical family ID ``F`` from declared design parameters only."""
    sid = _strict_nonempty_str(study_id, "study_id")
    tid = _strict_nonempty_str(stream_task_id, "stream_task_id")
    if not isinstance(controller_design, Mapping):
        raise ContractError("controller_design must be a mapping")
    _reject_forbidden_keys(controller_design, "controller_design")
    missing = sorted(_REQUIRED_FAMILY_DESIGN_KEYS - set(controller_design.keys()))
    if missing:
        raise ContractError(f"controller_design missing required fields: {missing}")
    design_norm = {str(k): controller_design[k] for k in sorted(controller_design.keys())}
    spec = {
        "schema": FAMILY_SCHEMA,
        "study_id": sid,
        "stream_task_id": tid,
        "controller_design": design_norm,
    }
    return _sha256_hex(_canonical_json(spec)), spec


def compute_k2_key(
    ordered_observed_coord_indices: Sequence[int],
    grammar_func_id: str,
    estimated_sign_and_role: Mapping[str, Any] | str,
    reconstructor_version_hash: str,
) -> tuple[str, dict[str, Any]]:
    """Compute fine ``K2`` relation key ``kappa`` with zero generator-truth fields."""
    if isinstance(ordered_observed_coord_indices, (str, bytes)) or not isinstance(
        ordered_observed_coord_indices, Sequence
    ):
        raise ContractError("ordered_observed_coord_indices must be a sequence of ints")
    coords = [_strict_nonneg_int_val(c, "coord_index") for c in ordered_observed_coord_indices]
    if not coords:
        raise ContractError("ordered_observed_coord_indices must be nonempty")
    if len(set(coords)) != len(coords):
        raise ContractError("ordered_observed_coord_indices must not contain duplicates")
    gid = _strict_nonempty_str(grammar_func_id, "grammar_func_id")
    rhash = _strict_nonempty_str(reconstructor_version_hash, "reconstructor_version_hash")
    if isinstance(estimated_sign_and_role, Mapping):
        _reject_forbidden_keys(estimated_sign_and_role, "estimated_sign_and_role")
        sign_role: Any = {str(k): estimated_sign_and_role[k] for k in sorted(estimated_sign_and_role.keys())}
    else:
        sign_role = _strict_nonempty_str(estimated_sign_and_role, "estimated_sign_and_role")
    spec = {
        "schema": K2_KEY_SCHEMA,
        "ordered_observed_coord_indices": coords,
        "grammar_func_id": gid,
        "estimated_sign_and_role": sign_role,
        "reconstructor_version_hash": rhash,
    }
    return _sha256_hex(_canonical_json(spec)), spec


def double_index_alpha(alpha_f: float, j: int, e: int) -> float:
    """Return ``alpha_F / (j * (j + 1) * e * (e + 1))``."""
    af = _strict_finite_float(alpha_f, "alpha_f")
    if not 0.0 < af < 1.0:
        raise ContractError("alpha_f must lie in (0, 1)")
    jj = _strict_pos_int(j, "j")
    ee = _strict_pos_int(e, "e")
    return af / (jj * (jj + 1) * ee * (ee + 1))


def global_index_alpha(alpha_f: float, m: int) -> float:
    """Return ``alpha_F / (m * (m + 1))``."""
    af = _strict_finite_float(alpha_f, "alpha_f")
    if not 0.0 < af < 1.0:
        raise ContractError("alpha_f must lie in (0, 1)")
    mm = _strict_pos_int(m, "m")
    return af / (mm * (mm + 1))


def n_star_for_alpha(
    alpha_e: float,
    *,
    lam: float = DEFAULT_LAM,
    tolerance: float = DEFAULT_TOLERANCE,
) -> int:
    """Minimum clean audits ``n*_e`` so the time-uniform upper bound is <= ``tolerance``."""
    ae = _strict_finite_float(alpha_e, "alpha_e")
    lv = _strict_finite_float(lam, "lam")
    tv = _strict_finite_float(tolerance, "tolerance")
    if not (0.0 < ae < 1.0 and 0.0 < lv <= 8.0 and 0.0 < tv < 1.0):
        raise ContractError("alpha_e in (0,1), lam in (0,8], tolerance in (0,1)")
    margin = tv - lv / 8.0
    if margin <= 0.0:
        raise ContractError("tolerance must exceed lam / 8")
    denom = lv * margin
    if abs(lv - 0.4) == 0.0 and abs(tv - 0.10) == 0.0:
        return math.ceil(50.0 * math.log(1.0 / ae))
    return math.ceil(math.log(1.0 / ae) / denom)


def kkt_stage_allocation(alpha_tot: float, weights: Mapping[str, float]) -> dict[str, float]:
    """Closed-form KKT cross-stage allocation ``alpha_i* = alpha_tot * c_i / sum c_k``."""
    at = _strict_finite_float(alpha_tot, "alpha_tot")
    if not 0.0 < at < 1.0:
        raise ContractError("alpha_tot must lie in (0, 1)")
    if not isinstance(weights, Mapping) or not weights:
        raise ContractError("weights must be a nonempty mapping")
    cleaned: dict[str, float] = {}
    for k, v in weights.items():
        ks = _strict_nonempty_str(str(k), "stage_name")
        wv = _strict_finite_float(v, f"weight[{ks}]")
        if wv <= 0.0:
            raise ContractError(f"weight[{ks}] must be strictly positive")
        cleaned[ks] = wv
    total_w = math.fsum(cleaned.values())
    return {k: at * w / total_w for k, w in sorted(cleaned.items())}


class PipeAlphaBudget:
    """Cumulative P-pipe alpha budget (default ``alpha_tot=0.05``) across pipeline stages."""

    def __init__(self, alpha_tot: float = DEFAULT_ALPHA_TOT) -> None:
        at = _strict_finite_float(alpha_tot, "alpha_tot")
        if not 0.0 < at < 1.0:
            raise ContractError("alpha_tot must lie in (0, 1)")
        self.alpha_tot = at
        self._allocations: dict[str, float] = {}

    @property
    def allocated(self) -> float:
        return math.fsum(self._allocations.values())

    @property
    def remaining(self) -> float:
        return max(0.0, self.alpha_tot - self.allocated)

    def reserve(self, stage: str, alpha_stage: float) -> float:
        name = _strict_nonempty_str(stage, "stage")
        val = _strict_finite_float(alpha_stage, "alpha_stage")
        if val <= 0.0:
            raise ContractError("alpha_stage must be strictly positive")
        if name in self._allocations:
            raise ContractError(f"stage {name!r} already reserved")
        if self.allocated + val > self.alpha_tot + _ALPHA_EPS:
            raise ContractError("P-pipe alpha_tot exceeded")
        self._allocations[name] = val
        return val

    def snapshot(self) -> dict[str, Any]:
        return {
            "alpha_tot": self.alpha_tot,
            "allocated": self.allocated,
            "remaining": self.remaining,
            "stages": dict(sorted(self._allocations.items())),
        }


def elond_threshold(
    alpha: float,
    gamma_je: float,
    d_lock: int,
    *,
    min_theta: float = DEFAULT_ELOND_MIN_THETA,
) -> float:
    """Cumulative online e-LOND threshold clamped to preserve the 150-audit floor."""
    af = _strict_finite_float(alpha, "alpha")
    gj = _strict_finite_float(gamma_je, "gamma_je")
    dl = _strict_nonneg_int_val(d_lock, "d_lock")
    mt = _strict_finite_float(min_theta, "min_theta")
    if not (0.0 < af < 1.0 and gj > 0.0 and mt >= DEFAULT_ELOND_MIN_THETA):
        raise ContractError("need alpha in (0,1), gamma_je > 0, and min_theta >= 20.0")
    raw = 1.0 / (af * gj * (1 + dl))
    return max(mt, raw)


class ELondTracker:
    """Research-only cumulative epoch-level e-LOND with ``F_begin``-locked ``D_lock``.

    Uses ``theta_{j,e} = max(min_theta, 1 / (alpha * gamma_{j,e} * (1 + D_lock)))``
    with ``min_theta >= 20.0`` so clean audit requirements never drop below 150.
    Active-set post-withdrawal FDR is intentionally unsupported.
    """

    def __init__(self, alpha: float = DEFAULT_ALPHA_TOT, *, min_theta: float = DEFAULT_ELOND_MIN_THETA) -> None:
        af = _strict_finite_float(alpha, "alpha")
        mt = _strict_finite_float(min_theta, "min_theta")
        if not 0.0 < af < 1.0 or mt < DEFAULT_ELOND_MIN_THETA:
            raise ContractError("need alpha in (0,1) and min_theta >= 20.0")
        self.alpha = af
        self.min_theta = mt
        self._discoveries = 0
        self._gamma_spent = 0.0
        self._epochs: dict[tuple[int, int], dict[str, Any]] = {}

    def begin_epoch(self, j: int, e: int, *, gamma_je: float | None = None) -> dict[str, Any]:
        jj = _strict_pos_int(j, "j")
        ee = _strict_pos_int(e, "e")
        key = (jj, ee)
        if key in self._epochs:
            raise ContractError(f"duplicate e-LOND epoch {key}")
        gj = (1.0 / (jj * (jj + 1) * ee * (ee + 1))) if gamma_je is None else _strict_finite_float(gamma_je, "gamma_je")
        if gj <= 0.0 or self._gamma_spent + gj > 1.0 + _ALPHA_EPS:
            raise ContractError("invalid gamma_je or gamma sum > 1")
        d_lock = self._discoveries
        theta = elond_threshold(self.alpha, gj, d_lock, min_theta=self.min_theta)
        n_star = n_star_for_alpha(1.0 / theta)
        self._gamma_spent += gj
        rec = {
            "j": jj,
            "e": ee,
            "gamma_je": gj,
            "d_lock": d_lock,
            "theta": theta,
            "alpha_eff": 1.0 / theta,
            "n_star": n_star,
            "clamped": theta == self.min_theta and (1.0 / (self.alpha * gj * (1 + d_lock))) < self.min_theta,
            "discovered": None,
        }
        self._epochs[key] = rec
        return dict(rec)

    def close_epoch(self, j: int, e: int, *, discovered: bool) -> dict[str, Any]:
        key = (_strict_pos_int(j, "j"), _strict_pos_int(e, "e"))
        if key not in self._epochs:
            raise ContractError(f"unknown e-LOND epoch {key}")
        rec = self._epochs[key]
        if rec["discovered"] is not None:
            raise ContractError(f"e-LOND epoch {key} already closed")
        rec["discovered"] = bool(discovered)
        if rec["discovered"]:
            self._discoveries += 1
        return dict(rec)

    @property
    def discoveries(self) -> int:
        return self._discoveries


def bernstein_cusum_threshold(
    pi: float,
    h_reg: int,
    alpha: float = DEFAULT_ALPHA_TOT,
    *,
    k: float = 0.05,
    c: float = 0.5,
) -> dict[str, float]:
    """Fixed-centering (``c=1/2``) Bernstein horizon-corrected CUSUM threshold ``h_B``."""
    pv = _strict_finite_float(pi, "pi")
    hr = _strict_pos_int(h_reg, "h_reg")
    av = _strict_finite_float(alpha, "alpha")
    kv = _strict_finite_float(k, "k")
    cv = _strict_finite_float(c, "c")
    if cv != 0.5:
        raise ContractError("conservative default requires fixed centering c=0.5")
    if not (0.0 < pv < 1.0 and 0.0 < av < 1.0 and kv > 0.0):
        raise ContractError("need pi in (0,1), alpha in (0,1), k > 0")
    w_pi = 1.0 / pv + 1.0 / (1.0 - pv)
    v_pi = w_pi / 4.0
    m_pi = 1.0 / (2.0 * min(pv, 1.0 - pv))
    lam_b = (2.0 * kv) / (v_pi + (2.0 / 3.0) * m_pi * kv)
    h_b = math.log(hr / av) / lam_b
    return {"pi": pv, "h_reg": float(hr), "alpha": av, "k": kv, "c": cv, "lambda_b": lam_b, "h_b": h_b}


def l95_c_le(q: float, k_req: int, *, confidence: float = 0.95) -> int:
    """Exact ``C_<=`` quantile: ``min{L >= k_req : P(Bin(L, q) >= k_req) >= confidence}``."""
    qv = _strict_finite_float(q, "q")
    kr = _strict_pos_int(k_req, "k_req")
    cf = _strict_finite_float(confidence, "confidence")
    if not (0.0 < qv <= 1.0 and 0.0 < cf < 1.0):
        raise ContractError("need q in (0,1] and confidence in (0,1)")
    if qv == 1.0:
        return kr
    log_q = math.log(qv)
    log_1mq = math.log1p(-qv)
    lg_k = math.lgamma(kr)
    cdf = 0.0
    f = 0
    while True:
        log_pmf = math.lgamma(kr + f) - lg_k - math.lgamma(f + 1) + kr * log_q + f * log_1mq
        cdf += math.exp(log_pmf)
        if cdf >= cf:
            return kr + f
        f += 1
        if f > 5_000_000:
            raise ContractError("l95_c_le iteration cap exceeded")


def expected_audits_to_license(n_star: int, p0: float) -> dict[str, Any]:
    """Wald drift expectation ``n* / (1 - 20 * p0)`` and pilot ``p0 <= 0.01`` check."""
    ns = _strict_pos_int(n_star, "n_star")
    pv = _strict_finite_float(p0, "p0")
    if not 0.0 <= pv <= 1.0:
        raise ContractError("p0 must lie in [0, 1]")
    drift = 1.0 - 20.0 * pv
    if drift <= 0.0:
        return {
            "n_star": ns,
            "p0": pv,
            "drift_per_audit": drift,
            "wald_mean_audits": math.inf,
            "exposure_increase_ratio": math.inf,
            "pilot_ok": False,
        }
    return {
        "n_star": ns,
        "p0": pv,
        "drift_per_audit": drift,
        "wald_mean_audits": ns / drift,
        "exposure_increase_ratio": 1.0 / drift,
        "pilot_ok": pv <= DEFAULT_PILOT_P0_MAX,
    }


def robustness_for_l_lo(
    n_star: int,
    l_lo: int,
    candidate_qs: Sequence[float],
    *,
    pilot_p0: float,
    d_max: int = 100,
    c_a: float = 1.0,
    g: float = 0.0,
    pilot_p0_max: float = DEFAULT_PILOT_P0_MAX,
) -> dict[str, Any]:
    """Evaluate audit rate feasibility against pre-declared ``L_lo`` without lowering ``n_star``."""
    ns = _strict_pos_int(n_star, "n_star")
    ll = _strict_pos_int(l_lo, "l_lo")
    dm = _strict_nonneg_int_val(d_max, "d_max")
    p0 = _strict_finite_float(pilot_p0, "pilot_p0")
    pmax = _strict_finite_float(pilot_p0_max, "pilot_p0_max")
    ca = _strict_finite_float(c_a, "c_a")
    gv = _strict_finite_float(g, "g")
    if not (0.0 <= p0 <= 1.0 and 0.0 <= pmax < 0.05):
        raise ContractError("pilot_p0 in [0,1] and pilot_p0_max in [0, 0.05)")
    qs = sorted({_strict_finite_float(q, "q") for q in candidate_qs})
    if not qs or any(not 0.0 < q <= 1.0 for q in qs):
        raise ContractError("candidate_qs must be nonempty values in (0, 1]")
    pilot_ok = p0 <= pmax
    rows: list[dict[str, Any]] = []
    feasible_q: float | None = None
    for q in qs:
        l95 = l95_c_le(q, ns)
        l95_with_delay = l95 + dm
        mean_calls = ns / q
        ok = pilot_ok and l95 <= ll
        if ok and feasible_q is None:
            feasible_q = q
        rows.append({
            "q": q,
            "l95_c_le": l95,
            "l95_c_lt": l95 + 1,
            "l95_plus_d_max": l95_with_delay,
            "mean_calls_p0_0": mean_calls,
            "net_audit_cost": ca - gv,
            "active_fraction_l_lo": max(0.0, (ll - l95) / ll),
            "feasible": ok,
        })
    status = "FEASIBLE" if feasible_q is not None else NO_LICENSE_EXPOSURE
    return {
        "n_star": ns,
        "l_lo": ll,
        "d_max": dm,
        "pilot_p0": p0,
        "pilot_ok": pilot_ok,
        "status": status,
        "selected_q": feasible_q,
        "net_audit_cost": ca - gv,
        "rows": rows,
    }


def _binom_pmf_table(n: int, p: float) -> list[float]:
    log_p = math.log(p)
    log_q = math.log1p(-p)
    lg_n1 = math.lgamma(n + 1)
    return [
        math.exp(lg_n1 - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * log_p + (n - k) * log_q)
        for k in range(n + 1)
    ]


def order_statistic_interval(
    values: Sequence[float],
    *,
    quantile: float = 0.5,
    coverage: float = 0.95,
) -> dict[str, Any]:
    """Distribution-free order-statistic CI ``[X_(j), X_(k)]`` for ``quantile`` (1-indexed)."""
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise ContractError("values must be a sequence of real numbers")
    r = len(values)
    if r < 1:
        raise ContractError("values must be nonempty")
    qv = _strict_finite_float(quantile, "quantile")
    cv = _strict_finite_float(coverage, "coverage")
    if not (0.0 < qv < 1.0 and 0.0 < cv < 1.0):
        raise ContractError("quantile and coverage must lie in (0, 1)")
    parsed: list[float] = []
    for x in values:
        if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
            raise ContractError("values must contain numbers (or +inf for right-censored)")
        fx = float(x)
        if math.isnan(fx):
            raise ContractError("NaN not allowed in order_statistic_interval")
        parsed.append(fx)
    ordered = sorted(parsed)
    pmf = _binom_pmf_table(r, qv)
    prefix = [0.0] * (r + 2)
    for idx in range(r + 1):
        prefix[idx + 1] = prefix[idx] + pmf[idx]
    best_pair: tuple[int, int, float] | None = None
    best_key: tuple[int, float, int] | None = None
    for j in range(1, r + 1):
        for k in range(j, r + 1):
            cov = prefix[k] - prefix[j]
            if cov >= cv:
                key = (k - j, -cov, j)
                if best_key is None or key < best_key:
                    best_key = key
                    best_pair = (j, k, cov)
                break
    if best_pair is None:
        return {
            "n": r,
            "quantile": qv,
            "target_coverage": cv,
            "achievable": False,
            "j": None,
            "k": None,
            "exact_coverage": None,
            "median": ordered[(r - 1) // 2],
            "lower": None,
            "upper": None,
        }
    j_idx, k_idx, exact_cov = best_pair
    lo_val = ordered[j_idx - 1]
    hi_val = ordered[k_idx - 1]
    mid_idx = r // 2
    med = ordered[mid_idx] if r % 2 == 1 else 0.5 * (ordered[mid_idx - 1] + ordered[mid_idx])
    return {
        "n": r,
        "quantile": qv,
        "target_coverage": cv,
        "achievable": True,
        "j": j_idx,
        "k": k_idx,
        "exact_coverage": round(exact_cov, 8),
        "median": None if math.isinf(med) else med,
        "lower": None if math.isinf(lo_val) else lo_val,
        "upper": None if math.isinf(hi_val) else hi_val,
        "upper_censored": bool(math.isinf(hi_val)),
        "lower_censored": bool(math.isinf(lo_val)),
    }


def _empty_budget_state(family_id: str, alpha_f: float) -> dict[str, Any]:
    return {
        "schema": BUDGET_SCHEMA,
        "family_id": family_id,
        "alpha_f": float(alpha_f),
        "generation": 0,
        "clock": -1,
        "alpha_spent": 0.0,
        "next_j": 1,
        "next_global_m": 1,
        "relations": {},
        "epochs": {},
        "used_seed_commits": [],
        "wal_len": 0,
        "wal_head_sha256": _GENESIS_SHA,
    }


def _apply_wal_op(state: dict[str, Any], op: str, payload: Mapping[str, Any], generation: int) -> None:
    if generation != state["generation"] + 1:
        raise ContractError(f"F3: WAL generation discontinuity ({generation} != {state['generation'] + 1})")
    state["generation"] = generation
    now = payload.get("now")
    if now is not None:
        nv = _strict_nonneg_int_val(now, "now")
        if nv < state["clock"]:
            raise ContractError(f"F6: clock rollback ({nv} < {state['clock']})")
        state["clock"] = nv

    if op == "register":
        kappa = _strict_nonempty_str(payload["kappa"], "kappa")
        spec = payload["spec"]
        j = _strict_pos_int(payload["j"], "j")
        if kappa in state["relations"]:
            existing = state["relations"][kappa]
            if _canonical_json(existing["spec"]) != _canonical_json(spec):
                raise ContractError(f"F7: K2 key collision for {kappa}")
            if existing["j"] != j:
                raise ContractError(f"F7: inconsistent relation index for {kappa}")
        else:
            if j != state["next_j"]:
                raise ContractError("F4: non-contiguous relation index j in WAL")
            state["relations"][kappa] = {"j": j, "spec": copy.deepcopy(dict(spec))}
            state["next_j"] = j + 1
    elif op == "begin":
        kappa = _strict_nonempty_str(payload["kappa"], "kappa")
        if kappa not in state["relations"]:
            raise ContractError(f"F4: begin for unregistered K2 key {kappa}")
        j = _strict_pos_int(payload["j"], "j")
        e = _strict_pos_int(payload["e"], "e")
        ekey = f"{kappa}:{j}:{e}"
        if ekey in state["epochs"]:
            raise ContractError(f"F1/F2: duplicate epoch {ekey}")
        seed_commit = _strict_nonempty_str(payload["seed_commit"], "seed_commit")
        if seed_commit in state["used_seed_commits"]:
            raise ContractError("F5: duplicate seed_commit replay")
        alpha_je = _strict_finite_float(payload["alpha_je"], "alpha_je")
        if alpha_je <= 0.0 or state["alpha_spent"] + alpha_je > state["alpha_f"] + _ALPHA_EPS:
            raise ContractError("alpha_f budget exhausted or invalid spend")
        mode = _strict_nonempty_str(payload["mode"], "mode")
        if mode == "global_index":
            m_val = _strict_pos_int(payload["global_m"], "global_m")
            if m_val != state["next_global_m"]:
                raise ContractError("F4: non-contiguous global index m in WAL")
            state["next_global_m"] = m_val + 1
        state["alpha_spent"] = math.fsum([state["alpha_spent"], alpha_je])
        state["used_seed_commits"].append(seed_commit)
        state["epochs"][ekey] = {
            "kappa": kappa,
            "j": j,
            "e": e,
            "mode": mode,
            "global_m": payload.get("global_m"),
            "alpha_je": alpha_je,
            "seed_commit": seed_commit,
            "start": _strict_nonneg_int_val(payload["start"], "start"),
            "q": _strict_finite_float(payload["q"], "q"),
            "n_star_e": _strict_pos_int(payload["n_star_e"], "n_star_e"),
            "status": "open",
            "audits": {},
            "bits": {},
            "outcome": None,
            "abort_reason": None,
        }
    elif op == "audit":
        ekey = f"{payload['kappa']}:{payload['j']}:{payload['e']}"
        epoch = state["epochs"].get(ekey)
        if epoch is None or epoch["status"] != "open":
            raise ContractError(f"F2: audit on missing or closed epoch {ekey}")
        issue = _strict_nonneg_int_val(payload["issue"], "issue")
        coin = _strict_nonneg_int_val(payload["coin"], "coin")
        due = _strict_nonneg_int_val(payload["due"], "due")
        if coin not in (0, 1) or due < issue:
            raise ContractError("invalid audit coin or due tick")
        ik = str(issue)
        if ik in epoch["audits"]:
            raise ContractError(f"F2: duplicate audit issue {issue}")
        epoch["audits"][ik] = {"issue": issue, "coin": coin, "due": due}
    elif op == "bit":
        ekey = f"{payload['kappa']}:{payload['j']}:{payload['e']}"
        epoch = state["epochs"].get(ekey)
        if epoch is None or epoch["status"] != "open":
            raise ContractError(f"F2: bit on missing or closed epoch {ekey}")
        issue = _strict_nonneg_int_val(payload["issue"], "issue")
        value = _strict_nonneg_int_val(payload["value"], "value")
        ik = str(issue)
        if ik not in epoch["audits"] or value not in (0, 1) or ik in epoch["bits"]:
            raise ContractError(f"F2: invalid or duplicate bit for issue {issue}")
        epoch["bits"][ik] = value
    elif op == "close":
        ekey = f"{payload['kappa']}:{payload['j']}:{payload['e']}"
        epoch = state["epochs"].get(ekey)
        if epoch is None or epoch["status"] != "open":
            raise ContractError(f"F2: close on missing or closed epoch {ekey}")
        epoch["status"] = "closed"
        epoch["outcome"] = _strict_nonempty_str(payload["outcome"], "outcome")
    elif op == "abort":
        ekey = f"{payload['kappa']}:{payload['j']}:{payload['e']}"
        epoch = state["epochs"].get(ekey)
        if epoch is None or epoch["status"] != "open":
            raise ContractError(f"F2: abort on missing or closed epoch {ekey}")
        epoch["status"] = "aborted"
        epoch["abort_reason"] = _strict_nonempty_str(payload["reason"], "reason")
    else:
        raise ContractError(f"F4: unknown WAL op {op!r}")


class PersistentErrorBudget:
    """Atomic, hash-chained WAL error budget keyed by ``(F, K2, j, e)`` with F1-F7 guards."""

    def __init__(
        self,
        state_path: str | Path,
        *,
        family_id: str,
        alpha_f: float = DEFAULT_ALPHA_TOT,
        expected_generation: int | None = None,
        lock: bool = True,
        _state: dict[str, Any] | None = None,
        _lock_fd: int | None = None,
    ) -> None:
        self.state_path = Path(state_path)
        self.wal_path = self.state_path.with_name(self.state_path.name + ".wal")
        self.lock_path = self.state_path.with_name(self.state_path.name + ".lock")
        self._lock_fd = _lock_fd
        self._closed = False
        self.withdrawn = False
        if _state is not None:
            self._state = _state
        else:
            af = _strict_finite_float(alpha_f, "alpha_f")
            if not 0.0 < af < 1.0:
                raise ContractError("alpha_f must lie in (0, 1)")
            fid = _strict_nonempty_str(family_id, "family_id")
            if expected_generation not in (None, 0):
                raise ContractError("F3: initial generation must be 0")
            self._state = _empty_budget_state(fid, af)
            if self._lock_fd is None and lock:
                self._lock_fd = self._acquire_lock(self.lock_path)
            self._persist_snapshot()

    @staticmethod
    def _acquire_lock(lock_path: Path) -> int:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(fd)
            raise ContractError("F3: single-writer lock already held") from exc
        except Exception:
            os.close(fd)
            raise
        return fd

    @classmethod
    def open(
        cls,
        state_path: str | Path,
        *,
        family_id: str | None = None,
        expected_generation: int | None = None,
        lock: bool = True,
    ) -> "PersistentErrorBudget":
        sp = Path(state_path)
        wp = sp.with_name(sp.name + ".wal")
        lp = sp.with_name(sp.name + ".lock")
        lock_fd: int | None = None
        if lock:
            lock_fd = cls._acquire_lock(lp)
        try:
            if not sp.exists():
                raise ContractError("F4: missing budget snapshot")
            try:
                raw_snap = json.loads(sp.read_text(encoding="utf-8"))
            except Exception as exc:
                raise ContractError(f"F4: corrupt or truncated budget snapshot: {exc}") from exc
            if not isinstance(raw_snap, dict) or "state" not in raw_snap or "state_sha256" not in raw_snap:
                raise ContractError("F4: malformed budget snapshot envelope")
            snap_state = raw_snap["state"]
            if not isinstance(snap_state, dict) or snap_state.get("schema") != BUDGET_SCHEMA:
                raise ContractError("F4: invalid budget schema")
            actual_sha = _sha256_hex(_canonical_json(snap_state))
            if actual_sha != raw_snap["state_sha256"]:
                raise ContractError("F4: budget snapshot digest mismatch")
            if family_id is not None and snap_state.get("family_id") != family_id:
                raise ContractError("F4: family_id mismatch on reload")
            replayed = _empty_budget_state(snap_state["family_id"], snap_state["alpha_f"])
            if wp.exists():
                try:
                    wal_text = wp.read_text(encoding="utf-8")
                except Exception as exc:
                    raise ContractError(f"F4: unreadable WAL: {exc}") from exc
                if wal_text and not wal_text.endswith("\n"):
                    raise ContractError("F4: truncated WAL tail (missing newline)")
                lines = wal_text.splitlines()
                prev = _GENESIS_SHA
                for idx, line in enumerate(lines, start=1):
                    try:
                        entry = json.loads(line)
                    except Exception as exc:
                        raise ContractError(f"F4: corrupt WAL entry at line {idx}: {exc}") from exc
                    if not isinstance(entry, dict) or entry.get("schema") != WAL_SCHEMA:
                        raise ContractError(f"F4: malformed WAL entry at line {idx}")
                    if entry.get("seq") != idx or entry.get("prev_sha256") != prev:
                        raise ContractError(f"F4: WAL hash chain break at line {idx}")
                    body = {
                        "schema": entry["schema"],
                        "seq": entry["seq"],
                        "prev_sha256": entry["prev_sha256"],
                        "generation": entry["generation"],
                        "op": entry["op"],
                        "payload": entry["payload"],
                    }
                    ehash = _sha256_hex(_canonical_json(body))
                    if ehash != entry.get("entry_sha256"):
                        raise ContractError(f"F4: WAL digest mismatch at line {idx}")
                    _apply_wal_op(replayed, entry["op"], entry["payload"], entry["generation"])
                    prev = ehash
                    replayed["wal_len"] = idx
                    replayed["wal_head_sha256"] = prev
            elif snap_state.get("wal_len", 0) != 0:
                raise ContractError("F4: WAL file missing for non-empty budget")
            if _canonical_json(replayed) != _canonical_json(snap_state):
                raise ContractError("F4: snapshot does not match replayed WAL")
            if expected_generation is not None and snap_state["generation"] != expected_generation:
                raise ContractError(
                    f"F3: stale or forked generation ({snap_state['generation']} != {expected_generation})"
                )
            return cls(
                sp,
                family_id=snap_state["family_id"],
                alpha_f=snap_state["alpha_f"],
                lock=False,
                _state=replayed,
                _lock_fd=lock_fd,
            )
        except Exception:
            if lock_fd is not None:
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                finally:
                    os.close(lock_fd)
            raise

    @staticmethod
    def load_or_fail_withdrawn(
        state_path: str | Path,
        *,
        family_id: str | None = None,
        expected_generation: int | None = None,
        lock: bool = True,
    ) -> tuple["PersistentErrorBudget | None", dict[str, Any]]:
        """Fail-closed reload helper returning ``(None, withdrawn_info)`` on any fault."""
        try:
            bud = PersistentErrorBudget.open(
                state_path,
                family_id=family_id,
                expected_generation=expected_generation,
                lock=lock,
            )
            return bud, {"ok": True, "withdrawn": False, "error": None}
        except ContractError as exc:
            return None, {"ok": False, "withdrawn": True, "error": str(exc)}

    def _ensure_open_handle(self) -> None:
        if self._closed:
            raise ContractError("budget handle is closed")

    def _persist_snapshot(self) -> None:
        envelope = {
            "state": self._state,
            "state_sha256": _sha256_hex(_canonical_json(self._state)),
        }
        _atomic_write_json(self.state_path, envelope)

    def _commit(self, op: str, payload: dict[str, Any]) -> dict[str, Any]:
        self._ensure_open_handle()
        next_gen = self._state["generation"] + 1
        candidate = copy.deepcopy(self._state)
        _apply_wal_op(candidate, op, payload, next_gen)
        seq = self._state["wal_len"] + 1
        body = {
            "schema": WAL_SCHEMA,
            "seq": seq,
            "prev_sha256": self._state["wal_head_sha256"],
            "generation": next_gen,
            "op": op,
            "payload": payload,
        }
        ehash = _sha256_hex(_canonical_json(body))
        entry = dict(body, entry_sha256=ehash)
        self.wal_path.parent.mkdir(parents=True, exist_ok=True)
        line = (_canonical_json(entry) + "\n").encode("utf-8")
        with open(self.wal_path, "ab") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
        _fsync_dir(self.wal_path.parent)
        candidate["wal_len"] = seq
        candidate["wal_head_sha256"] = ehash
        self._state = candidate
        self._persist_snapshot()
        return entry

    def register(
        self,
        kappa: str,
        spec: Mapping[str, Any],
        *,
        now: int | None = None,
    ) -> int:
        self._ensure_open_handle()
        ks = _strict_nonempty_str(kappa, "kappa")
        if not isinstance(spec, Mapping):
            raise ContractError("spec must be a mapping")
        _reject_forbidden_keys(spec, "k2_spec")
        spec_norm = {str(k): spec[k] for k in sorted(spec.keys())}
        if _sha256_hex(_canonical_json(spec_norm)) != ks:
            raise ContractError("F7: kappa does not match canonical SHA-256 of spec")
        if ks in self._state["relations"]:
            existing = self._state["relations"][ks]
            if _canonical_json(existing["spec"]) != _canonical_json(spec_norm):
                raise ContractError(f"F7: K2 key collision for {ks}")
            return int(existing["j"])
        j = int(self._state["next_j"])
        payload: dict[str, Any] = {"kappa": ks, "spec": spec_norm, "j": j}
        if now is not None:
            payload["now"] = _strict_nonneg_int_val(now, "now")
        self._commit("register", payload)
        return j

    def begin(
        self,
        kappa: str,
        e: int,
        *,
        seed_commit: str,
        start: int,
        q: float,
        n_star_e: int,
        now: int,
        mode: str = "double_index",
    ) -> dict[str, Any]:
        self._ensure_open_handle()
        ks = _strict_nonempty_str(kappa, "kappa")
        if ks not in self._state["relations"]:
            raise ContractError(f"unregistered K2 key {ks}")
        j = int(self._state["relations"][ks]["j"])
        ee = _strict_pos_int(e, "e")
        sc = _strict_nonempty_str(seed_commit, "seed_commit")
        st = _strict_nonneg_int_val(start, "start")
        qv = _strict_finite_float(q, "q")
        ns = _strict_pos_int(n_star_e, "n_star_e")
        nv = _strict_nonneg_int_val(now, "now")
        if not 0.0 < qv <= 1.0:
            raise ContractError("q must lie in (0, 1]")
        global_m: int | None = None
        if mode == "double_index":
            alpha_je = double_index_alpha(self._state["alpha_f"], j, ee)
        elif mode == "global_index":
            global_m = int(self._state["next_global_m"])
            alpha_je = global_index_alpha(self._state["alpha_f"], global_m)
        else:
            raise ContractError(f"unsupported spending mode {mode!r}")
        min_n_star = n_star_for_alpha(alpha_je)
        if ns < min_n_star:
            raise ContractError(f"cannot lower criterion: n_star_e={ns} < required {min_n_star}")
        payload = {
            "kappa": ks,
            "j": j,
            "e": ee,
            "mode": mode,
            "global_m": global_m,
            "alpha_je": alpha_je,
            "seed_commit": sc,
            "start": st,
            "q": qv,
            "n_star_e": ns,
            "now": nv,
        }
        self._commit("begin", payload)
        return copy.deepcopy(self._state["epochs"][f"{ks}:{j}:{ee}"])

    def audit(self, kappa: str, j: int, e: int, issue: int, coin: int, due: int, *, now: int) -> None:
        self._commit("audit", {
            "kappa": _strict_nonempty_str(kappa, "kappa"),
            "j": _strict_pos_int(j, "j"),
            "e": _strict_pos_int(e, "e"),
            "issue": _strict_nonneg_int_val(issue, "issue"),
            "coin": _strict_nonneg_int_val(coin, "coin"),
            "due": _strict_nonneg_int_val(due, "due"),
            "now": _strict_nonneg_int_val(now, "now"),
        })

    def bit(self, kappa: str, j: int, e: int, issue: int, value: int, *, now: int) -> None:
        self._commit("bit", {
            "kappa": _strict_nonempty_str(kappa, "kappa"),
            "j": _strict_pos_int(j, "j"),
            "e": _strict_pos_int(e, "e"),
            "issue": _strict_nonneg_int_val(issue, "issue"),
            "value": _strict_nonneg_int_val(value, "value"),
            "now": _strict_nonneg_int_val(now, "now"),
        })

    def close_epoch(self, kappa: str, j: int, e: int, outcome: str, *, now: int) -> None:
        self._commit("close", {
            "kappa": _strict_nonempty_str(kappa, "kappa"),
            "j": _strict_pos_int(j, "j"),
            "e": _strict_pos_int(e, "e"),
            "outcome": _strict_nonempty_str(outcome, "outcome"),
            "now": _strict_nonneg_int_val(now, "now"),
        })

    def abort_epoch(self, kappa: str, j: int, e: int, reason: str, *, now: int) -> None:
        self._commit("abort", {
            "kappa": _strict_nonempty_str(kappa, "kappa"),
            "j": _strict_pos_int(j, "j"),
            "e": _strict_pos_int(e, "e"),
            "reason": _strict_nonempty_str(reason, "reason"),
            "now": _strict_nonneg_int_val(now, "now"),
        })

    def snapshot(self) -> dict[str, Any]:
        return copy.deepcopy(self._state)

    @property
    def generation(self) -> int:
        return int(self._state["generation"])

    @property
    def alpha_spent(self) -> float:
        return float(self._state["alpha_spent"])

    @property
    def clock(self) -> int:
        return int(self._state["clock"])

    def close_handle(self) -> None:
        if not self._closed:
            self._closed = True
            if self._lock_fd is not None:
                fd = self._lock_fd
                self._lock_fd = None
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                finally:
                    os.close(fd)

    def __enter__(self) -> "PersistentErrorBudget":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close_handle()


class LeaseStateMachine:
    """D1 state machine separating ordinary calls, randomized re-audits, and reactivation.

    Guarantees ZERO ordinary paid calls while withdrawn or re-auditing, requires
    pilot ``p0 <= pilot_p0_max`` before starting a lease epoch, and grants a
    license only when the exact clean-audit integer boundary passes and the
    rolling alarm window stays strictly below ``alarm``.
    """

    def __init__(
        self,
        *,
        tolerance: float = DEFAULT_TOLERANCE,
        lam: float = DEFAULT_LAM,
        window: int = DEFAULT_WINDOW,
        alarm: int = DEFAULT_ALARM,
        pilot_p0_max: float = DEFAULT_PILOT_P0_MAX,
        initial_n_star: int | None = None,
        initial_alpha: float = DEFAULT_ALPHA_TOT,
    ) -> None:
        self.tolerance = _strict_finite_float(tolerance, "tolerance")
        self.lam = _strict_finite_float(lam, "lam")
        self.window = _strict_pos_int(window, "window")
        self.alarm = _strict_pos_int(alarm, "alarm")
        self.pilot_p0_max = _strict_finite_float(pilot_p0_max, "pilot_p0_max")
        self.state = "withdrawn"
        self.epoch = 0
        self.n_star_e = (
            n_star_for_alpha(initial_alpha, lam=self.lam, tolerance=self.tolerance)
            if initial_n_star is None
            else _strict_pos_int(initial_n_star, "initial_n_star")
        )
        self.alpha_e = _strict_finite_float(initial_alpha, "initial_alpha")
        self.n = 0
        self.mismatches = 0
        self.recent: deque[int] = deque(maxlen=self.window)
        self.ordinary_direct_calls = 0
        self.ordinary_reused_calls = 0
        self.ordinary_paid_calls_while_withdrawn = 0
        self.audit_calls_probation = 0
        self.audit_calls_licensed = 0
        self.audit_calls_reaudit = 0
        self.post_license_harm_steps = 0
        self.post_license_harm_regret = 0.0
        self.wrongful_withdrawals = 0
        self.transitions: list[dict[str, Any]] = []
        self._exact_default = (self.lam == DEFAULT_LAM and self.tolerance == DEFAULT_TOLERANCE)

    @property
    def is_withdrawn(self) -> bool:
        return self.state in ("withdrawn", "reauditing")

    @property
    def licensed(self) -> bool:
        return self.state == "licensed"

    @property
    def ordinary_paid_allowed(self) -> bool:
        return self.state == "licensed"

    @property
    def y_stat(self) -> int:
        if self._exact_default:
            return self.n - 20 * self.mismatches
        return int(math.floor(self.n - self.mismatches / (self.tolerance - self.lam / 8.0)))

    def upper(self) -> float:
        if self.n == 0:
            return 1.0
        slack = math.log(1.0 / self.alpha_e) / (self.lam * self.n) + self.lam / 8.0
        return min(1.0, self.mismatches / self.n + slack)

    def _qualifies(self) -> bool:
        if self.n == 0 or sum(self.recent) >= self.alarm:
            return False
        if self._exact_default:
            return self.y_stat >= self.n_star_e
        return self.upper() <= self.tolerance

    def _log(self, tick: int, frm: str, to: str, reason: str) -> None:
        self.transitions.append({
            "tick": int(tick),
            "epoch": self.epoch,
            "from": frm,
            "to": to,
            "reason": reason,
            "n": self.n,
            "mismatches": self.mismatches,
            "y_stat": self.y_stat,
            "n_star_e": self.n_star_e,
            "recent_sum": int(sum(self.recent)),
        })

    def begin_epoch(
        self,
        *,
        tick: int,
        n_star_e: int,
        alpha_e: float,
        pilot_p0: float,
        is_reactivation: bool = False,
    ) -> dict[str, Any]:
        tv = _strict_nonneg_int_val(tick, "tick")
        ns = _strict_pos_int(n_star_e, "n_star_e")
        ae = _strict_finite_float(alpha_e, "alpha_e")
        p0 = _strict_finite_float(pilot_p0, "pilot_p0")
        if self.state not in ("withdrawn",):
            raise ContractError(f"cannot begin epoch from state {self.state!r}")
        if not 0.0 < ae < 1.0:
            raise ContractError("alpha_e must lie in (0, 1)")
        req = n_star_for_alpha(ae, lam=self.lam, tolerance=self.tolerance)
        if ns < req:
            raise ContractError(f"cannot lower criterion: n_star_e={ns} < {req}")
        if p0 > self.pilot_p0_max:
            self._log(tv, self.state, "withdrawn", NO_LICENSE_EXPOSURE)
            return {"started": False, "status": NO_LICENSE_EXPOSURE, "state": self.state}
        self.epoch += 1
        self.n_star_e = ns
        self.alpha_e = ae
        self.n = 0
        self.mismatches = 0
        self.recent.clear()
        frm = self.state
        self.state = "reauditing" if is_reactivation else "probation"
        self._log(tv, frm, self.state, "begin_epoch")
        return {"started": True, "status": self.state, "epoch": self.epoch, "n_star_e": ns}

    def ordinary_decision(
        self,
        *,
        tick: int,
        paid: bool = False,
        stale_harm: float = 0.0,
    ) -> str:
        """Process one ordinary request; strictly forbids paid reuse while withdrawn."""
        _strict_nonneg_int_val(tick, "tick")
        hv = _strict_finite_float(stale_harm, "stale_harm")
        if hv < 0.0:
            raise ContractError("stale_harm must be nonnegative")
        if paid and self.is_withdrawn:
            raise ContractError("D1: ordinary paid calls are forbidden while withdrawn")
        if self.state == "licensed" and paid:
            self.ordinary_reused_calls += 1
            if hv > 0.0:
                self.post_license_harm_steps += 1
                self.post_license_harm_regret += hv
            return "reused"
        self.ordinary_direct_calls += 1
        return "direct"

    def observe_audit(
        self,
        mismatch: bool,
        *,
        tick: int,
        regime_is_clean: bool | None = None,
    ) -> str:
        """Apply one resolved audit bit; alarm is absorbing withdrawal until a new epoch."""
        tv = _strict_nonneg_int_val(tick, "tick")
        if self.state == "withdrawn":
            raise ContractError("audit bit received while withdrawn without active re-audit epoch")
        mm = bool(mismatch)
        if self.state == "probation":
            self.audit_calls_probation += 1
        elif self.state == "licensed":
            self.audit_calls_licensed += 1
        elif self.state == "reauditing":
            self.audit_calls_reaudit += 1
        self.n += 1
        self.mismatches += int(mm)
        self.recent.append(int(mm))
        frm = self.state
        if sum(self.recent) >= self.alarm:
            self.state = "withdrawn"
            if frm == "licensed" and regime_is_clean is True:
                self.wrongful_withdrawals += 1
            self._log(tv, frm, "withdrawn", "alarm")
            return self.state
        if self._qualifies():
            if frm in ("probation", "reauditing"):
                self.state = "licensed"
                self._log(tv, frm, "licensed", "qualified")
        elif frm == "licensed":
            self.state = "withdrawn"
            if regime_is_clean is True:
                self.wrongful_withdrawals += 1
            self._log(tv, frm, "withdrawn", "upper_exceeded")
        return self.state

    @property
    def counters(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "epoch": self.epoch,
            "n_star_e": self.n_star_e,
            "n_audits_in_epoch": self.n,
            "mismatches_in_epoch": self.mismatches,
            "ordinary_direct_calls": self.ordinary_direct_calls,
            "ordinary_reused_calls": self.ordinary_reused_calls,
            "ordinary_paid_calls_while_withdrawn": self.ordinary_paid_calls_while_withdrawn,
            "audit_calls_probation": self.audit_calls_probation,
            "audit_calls_licensed": self.audit_calls_licensed,
            "audit_calls_reaudit": self.audit_calls_reaudit,
            "total_audit_calls": (
                self.audit_calls_probation + self.audit_calls_licensed + self.audit_calls_reaudit
            ),
            "post_license_harm_steps": self.post_license_harm_steps,
            "post_license_harm_regret": round(self.post_license_harm_regret, 6),
            "wrongful_withdrawals": self.wrongful_withdrawals,
        }
