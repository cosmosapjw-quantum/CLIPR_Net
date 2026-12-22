"""Observation contract for single reads with delayed correctness.

Three roles are kept apart.

environment
    Owns contexts, legal sets and the response law. ``read`` returns one bit for
    the selected action only. Nothing else leaves it during a stream.
controller
    Chooses one action per tick from the current context, the legal set and the
    feedback already released. It commits a propensity with every choice.
auditor
    Runs after the stream on the :class:`StreamLog`. It may use truth and
    counterfactuals. Nothing it computes is reachable from the controller.

Time axis. A tick is a nonnegative integer. A read issued at tick ``t`` is
released at ``t + delay`` and is delivered before the controller acts at any
tick ``s >= t + delay``. The current bit therefore never reaches the decision
that produced it. A zero-delay read is first observable at the next decision.
The driver isolates the arrays it passes to callbacks. It assumes separate,
trusted owners of the tapes and controller, without side channels.
"""

from __future__ import annotations

import hashlib
import math
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Protocol

import numpy as np

__all__ = [
    "Choice",
    "ContractError",
    "Controller",
    "Environment",
    "Feedback",
    "LeakError",
    "StreamContract",
    "StreamLog",
    "TapeEnvironment",
    "leak_check",
    "run_stream",
]


class ContractError(ValueError):
    """An input, legal set, action or propensity violates the declared contract."""


class LeakError(AssertionError):
    """A decision changed under a perturbation the controller could not have seen."""


_SEPARATOR = "\x1f"  # joins populations in the decision hash, so a population must not contain it


def _finite_inverse(p):
    q = float(p)
    return q > 0 and math.isfinite(1.0 / q)


def _one_bit(value):
    """A read result is accepted only as a 0-dimensional value equal to 0 or 1."""
    try:
        return bool(np.ndim(value) == 0 and value in (0, 1))
    except Exception:  # a value that cannot even be compared is not a bit
        return False


@dataclass(frozen=True)
class StreamContract:
    """Declared action space, input encoding and time axis of one stream.

    actions        number of selectable actions, indexed ``0 .. actions - 1``
    delay          ticks between issue and release of a correctness bit
    input_shape    shape of one context, without a batch axis
    input_dtype    NumPy dtype name of a context
    input_low/high inclusive normalization range, or ``None`` for unchecked
    default_action action whose mean is known without reading, or ``None``
    default_mean   that known mean in [0, 1]
    """

    actions: int
    delay: int
    input_shape: tuple
    input_dtype: str = "float32"
    input_low: float | None = -1.0
    input_high: float | None = 1.0
    default_action: int | None = None
    default_mean: float | None = None

    def __post_init__(self):
        shape = tuple(int(s) for s in self.input_shape)
        object.__setattr__(self, "input_shape", shape)
        if isinstance(self.actions, bool) or not (isinstance(self.actions, int) and self.actions >= 1):
            raise ContractError("actions must be a positive integer")
        if isinstance(self.delay, bool) or not (isinstance(self.delay, int) and self.delay >= 0):
            raise ContractError("delay must be a nonnegative integer")
        if not shape or any(s < 1 for s in shape):
            raise ContractError("input_shape needs positive sizes")
        if np.dtype(self.input_dtype).kind not in "biuf":
            raise ContractError("contexts must contain real numbers or booleans")
        if (self.input_low is None) != (self.input_high is None):
            raise ContractError("give both ends of the input range or neither")
        if self.input_low is not None and not self.input_low < self.input_high:
            raise ContractError("empty input range")
        if (self.default_action is None) != (self.default_mean is None):
            raise ContractError("default_action and default_mean come together")
        if self.default_action is not None:
            if not 0 <= self.default_action < self.actions:
                raise ContractError("default_action outside the action space")
            if not 0.0 <= self.default_mean <= 1.0:
                raise ContractError("default_mean must be a probability")

    def check_context(self, context):
        x = np.asarray(context)
        if x.shape != self.input_shape:
            raise ContractError(f"context shape {x.shape} != {self.input_shape}")
        if x.dtype != np.dtype(self.input_dtype):
            raise ContractError(f"context dtype {x.dtype} != {self.input_dtype}")
        if x.dtype.kind == "f" and not np.isfinite(x).all():
            raise ContractError("context has a non-finite entry")
        if self.input_low is not None and x.size:
            if x.min() < self.input_low or x.max() > self.input_high:
                raise ContractError("context outside the declared range")
        return x

    def check_legal(self, legal):
        mask = np.asarray(legal)
        if mask.shape != (self.actions,) or mask.dtype != np.bool_:
            raise ContractError("legal set must be a boolean vector over actions")
        if not mask.any():
            raise ContractError("empty legal set")
        return mask

    def check_choice(self, choice, legal):
        a, p = choice.action, choice.propensity
        if isinstance(a, (bool, np.bool_)) or not isinstance(a, (int, np.integer)):
            raise ContractError("action must be an integer")
        if not 0 <= a < self.actions:
            raise ContractError("action outside the action space")
        if not legal[a]:
            raise ContractError(f"illegal action {int(a)}")
        # The inverse is taken in float64, as the ledger does, so both refuse the same propensities.
        if not (isinstance(p, (float, np.floating)) and math.isfinite(p) and 0 < p <= 1 and _finite_inverse(p)):
            raise ContractError("propensity must be a float in (0, 1] with a finite inverse")
        # The decision hash joins populations with U+001F; refusing it keeps the join injective.
        if not isinstance(choice.population, str) or not choice.population or _SEPARATOR in choice.population:
            raise ContractError("population must be a nonempty string without U+001F")
        if choice.key is not None and not isinstance(choice.key, str):
            raise ContractError("key must be a string or None")

    def describe(self):
        """JSON-ready description for records and shape documentation."""
        out = asdict(self)
        out["input_shape"] = list(self.input_shape)
        return out


@dataclass(frozen=True)
class Choice:
    """One committed read. ``propensity`` is the probability, under the randomization
    committed before the tick, of issuing this action in this population."""

    action: int
    propensity: float = 1.0
    population: str = "deploy"
    key: str | None = None


@dataclass(frozen=True)
class Feedback:
    """The only information a controller ever receives about an outcome."""

    issue: int
    tick: int
    release: int
    action: int
    propensity: float
    population: str
    bit: int
    key: str | None = None


class Environment(Protocol):
    contract: StreamContract

    def context(self, tick: int): ...

    def read(self, tick: int, action: int) -> int: ...


class Controller(Protocol):
    def act(self, tick: int, context, legal) -> Choice: ...

    def observe(self, feedback: Feedback) -> None: ...

    def digest(self) -> str: ...


@dataclass
class StreamLog:
    """Auditor-side record of a stream. Never pass it to a controller."""

    contract: StreamContract
    action: np.ndarray
    propensity: np.ndarray
    bit: np.ndarray
    population: list
    digests: dict = field(default_factory=dict)
    keys: list = field(default_factory=list)

    def hits(self):
        return int(self.bit.sum())

    def decision_hash(self, upto=None):
        """SHA-256 over committed actions, propensities and populations.

        Populations are joined with U+001F, so a population that is not a string or contains U+001F is
        refused: two different logs must never share a hash.
        """
        n = len(self.action) if upto is None else upto
        names = self.population[:n]
        if any(not isinstance(name, str) or _SEPARATOR in name for name in names):
            raise ContractError("population must be a string without U+001F")
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(self.action[:n]).tobytes())
        h.update(np.ascontiguousarray(self.propensity[:n]).tobytes())
        h.update(_SEPARATOR.join(names).encode())
        return h.hexdigest()


def run_stream(env, controller, ticks, *, checkpoints=(), on_issue=None, on_release=None):
    """Run ``ticks`` reads and enforce the information boundary.

    ``checkpoints`` are ticks at which the controller digest is stored after it
    has acted. ``on_issue(issue, tick, choice)`` and ``on_release(feedback)`` are
    record hooks; they receive nothing the controller did not commit or receive.
    ``on_issue`` runs after the choice passed the checks and before the read.
    ``on_release`` runs before the controller observes the feedback, so a
    feedback whose record failed is never observed: the exception propagates
    and the controller never runs ahead of the record. A read must return a
    single bit, a 0-dimensional value equal to 0 or 1.

    Once a stream has read from a TapeEnvironment, the environment is ended
    when run_stream returns or raises; context, read and run_stream then raise
    ContractError. A stream that returns or fails before its first read leaves
    it unread and reusable.
    """
    contract = env.contract
    if isinstance(ticks, bool) or not isinstance(ticks, int) or ticks < 0:
        raise ContractError("ticks must be a nonnegative integer")
    tape = isinstance(env, TapeEnvironment)
    if tape and env._ended:
        raise ContractError("contexts are served once, in order")
    try:
        marks = set(int(c) for c in checkpoints)
        action = np.zeros(ticks, dtype=np.int64)
        propensity = np.ones(ticks, dtype=np.float64)
        bit = np.zeros(ticks, dtype=np.int8)
        population = []
        pending = deque()
        log = StreamLog(contract, action, propensity, bit, population)
        for tick in range(ticks):
            while pending and pending[0].release <= tick:
                fb = pending.popleft()
                if on_release is not None:
                    on_release(fb)  # record first: a failed record is never observed
                controller.observe(fb)
            context, legal = env.context(tick)
            context = contract.check_context(context)
            # A custom environment can expose a view of a whole tape. Retain a
            # separate legal snapshot even if a controller overwrites its argument.
            legal = contract.check_legal(legal).copy()
            choice = controller.act(tick, context.copy(), legal.copy())
            contract.check_choice(choice, legal)
            if on_issue is not None:
                on_issue(tick, tick, choice)
            outcome = env.read(tick, int(choice.action))
            if not _one_bit(outcome):
                raise ContractError("a read must return one bit")
            action[tick] = choice.action
            propensity[tick] = choice.propensity
            bit[tick] = outcome
            population.append(choice.population)
            log.keys.append(choice.key)
            pending.append(
                Feedback(
                    issue=tick,
                    tick=tick,
                    release=tick + contract.delay,
                    action=int(choice.action),
                    propensity=float(choice.propensity),
                    population=choice.population,
                    bit=int(outcome),
                    key=choice.key,
                )
            )
            if tick in marks:
                log.digests[tick] = controller.digest()
        return log
    finally:
        # A read consumed tape state: the stream cannot be resumed outside this
        # driver and its record hooks. An unread environment is left untouched.
        if tape and env._next > 0:
            env._ended = True


class TapeEnvironment:
    """Exogenous tapes: contexts, legal sets, one uniform per tick and a response law.

    ``probability[t, a]`` is the success probability of action ``a`` at tick
    ``t``. The bit of the selected action is ``uniform[t] < probability[t, a]``.
    Outcomes of other actions are never materialized.

    Once a stream has read from a TapeEnvironment, the environment is ended
    when run_stream returns or raises; context, read and run_stream then raise
    ContractError. A stream that returns or fails before its first read leaves
    it unread and reusable.
    """

    def __init__(self, contract, contexts, uniform, probability, legal=None):
        contexts = np.asarray(contexts)
        uniform = np.asarray(uniform, dtype=np.float64)
        probability = np.asarray(probability, dtype=np.float64)
        if uniform.ndim != 1:
            raise ContractError("uniform tape must be one-dimensional")
        n = len(uniform)
        if contexts.shape != (n, *contract.input_shape):
            raise ContractError("contexts tape does not match the contract")
        if probability.shape != (n, contract.actions):
            raise ContractError("probability tape must be ticks x actions")
        if not np.isfinite(uniform).all() or ((uniform < 0) | (uniform >= 1)).any():
            raise ContractError("uniform tape outside [0, 1)")
        if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
            raise ContractError("probability tape outside [0, 1]")
        if legal is None:
            legal = np.ones((n, contract.actions), dtype=bool)
        legal = np.asarray(legal)
        if legal.shape != (n, contract.actions) or legal.dtype != np.bool_:
            raise ContractError("legal tape must be boolean ticks x actions")
        self.contract = contract
        self._contexts, self._uniform = contexts.copy(), uniform.copy()
        self._probability, self._legal = probability.copy(), legal.copy()
        self._next = 0
        self._ended = False  # set only by run_stream, after a stream that read from this environment

    def __len__(self):
        return len(self._uniform)

    def context(self, tick):
        if self._ended or tick != self._next or tick >= len(self):
            raise ContractError("contexts are served once, in order")
        return self._contexts[tick].copy(), self._legal[tick].copy()

    def read(self, tick, action):
        if self._ended or tick != self._next or tick >= len(self):
            raise ContractError("one read per tick, in order")
        self.contract.check_choice(Choice(action), self._legal[tick])
        bit = int(self._uniform[tick] < self._probability[tick, action])
        self._next += 1
        return bit

    def expected(self, actions):
        """Auditor only: mean success of an action sequence under the law."""
        actions = np.asarray(actions)
        return self._probability[np.arange(len(actions)), actions]


def _endpoints(x, contract):
    """Ends of the declared input range that the dtype of ``x`` can hold."""
    lo, hi = contract.input_low, contract.input_high
    if lo is None:
        lo, hi = (0 if x.dtype.kind in "bu" else -1), 1
    if x.dtype.kind in "biu":
        a, b = (0, 1) if x.dtype.kind == "b" else (np.iinfo(x.dtype).min, np.iinfo(x.dtype).max)
        lo, hi = math.ceil(max(a, lo)), math.floor(min(b, hi))
    else:
        lim = np.finfo(x.dtype).max
        lo, hi = max(-lim, lo), min(lim, hi)
    return lo, hi


def _perturb_future(x, legal, contract):
    """Fixed flip: every remaining context entry to an end of the declared domain, legal rows complemented."""
    if x.size:
        lo, hi = _endpoints(x, contract)
        if lo <= hi:
            x[:] = np.where(x == lo, hi, lo)
    if legal.shape[1] > 1:
        # Complement when possible. For an all-legal set retain just one action.
        legal[:] = ~legal
        legal[~legal.any(axis=1), 0] = True


def _redraw_future(x, legal, contract, rng):
    """Independent random redraw of the same entries, in place. Every remaining row changes.

    The fixed flip is an involution, so any dependence it leaves unchanged would pass it: the parity of the
    +1 entries, an absolute sum, a product of two entries, the XOR of two legal entries. Each context entry
    becomes a random end of the domain and each legal row a random nonempty set. A row that came out equal to
    its original gets one entry flipped; a legal row emptied by that flip gets another action. The draws are
    vectorized and made in this order, so a seed fixes the result.
    """
    if x.size:
        lo, hi = _endpoints(x, contract)
        if lo < hi:
            low, high = x.dtype.type(lo), x.dtype.type(hi)
            orig = x.copy()
            new = np.where(rng.random(x.shape) < 0.5, high, low).astype(x.dtype)
            rows = new.reshape(len(x), -1)
            same = np.flatnonzero((rows == orig.reshape(len(x), -1)).all(axis=1))
            js = rng.integers(rows.shape[1], size=same.size)
            rows[same, js] = np.where(rows[same, js] == low, high, low)
            x[:] = new
    actions = legal.shape[1]
    if actions > 1 and len(legal):
        orig = legal.copy()
        new = rng.random(legal.shape) < 0.5
        empty = np.flatnonzero(~new.any(axis=1))
        new[empty, rng.integers(actions, size=empty.size)] = True
        same = np.flatnonzero((new == orig).all(axis=1))
        js = rng.integers(actions, size=same.size)
        new[same, js] = ~new[same, js]
        emptied = ~new[same].any(axis=1)
        rows = same[emptied]
        new[rows, (js[emptied] + 1 + rng.integers(actions - 1, size=rows.size)) % actions] = True
        legal[:] = new


def _compare(base, alt, t):
    """Raise :class:`LeakError` if the rerun ``alt`` differs from ``base`` up to and including tick ``t``."""
    if not np.array_equal(alt.action[: t + 1], base.action[: t + 1]):
        first = int(np.flatnonzero(alt.action[: t + 1] != base.action[: t + 1])[0])
        raise LeakError(f"decision at tick {first} depends on hidden data (t={t})")
    if not np.array_equal(alt.propensity[: t + 1], base.propensity[: t + 1]):
        raise LeakError(f"propensity before tick {t} depends on hidden data")
    if alt.population[: t + 1] != base.population[: t + 1]:
        raise LeakError(f"population before tick {t} depends on hidden data")
    if alt.keys != base.keys[: t + 1]:
        raise LeakError(f"key before tick {t} depends on hidden data")
    if alt.digests[t] != base.digests[t]:
        raise LeakError(f"controller state at tick {t} depends on hidden data")


def leak_check(
    make_env: Callable[[], TapeEnvironment],
    make_controller: Callable[[], Controller],
    ticks: int,
    checkpoints: Sequence[int],
    seed: int = 0,
):
    """Counterfactual test of the information boundary.

    For each checkpoint ``t`` rebuild the environment with three perturbations
    the controller cannot have observed by ``t``:

    * the uniform of every read not yet released at ``t`` and of every later tick,
    * the law at unreleased ticks and of unselected actions at released ticks,
    * every context and legal set after ``t``.

    Each checkpoint is rerun twice on the same entries: once with a fixed flip
    of the later contexts and legal sets, and once with an independent random
    redraw of every perturbed entry. A dependence that the fixed flip leaves
    unchanged, such as the parity of the positive entries of a later context,
    is caught by the redraw. The decisions up to and including ``t`` and the
    controller digest at ``t`` must be unchanged in both reruns. Returns the
    number of entries perturbed in one rerun per checkpoint. Raises
    :class:`LeakError` otherwise. A passing perturbation test cannot exclude
    all side channels.
    """
    checkpoints = tuple(checkpoints)
    base_env = make_env()
    delay = base_env.contract.delay
    base = run_stream(base_env, make_controller(), ticks, checkpoints=checkpoints)
    report = {}
    for t in sorted(set(int(c) for c in checkpoints)):
        if not 0 <= t < ticks:
            raise ContractError("checkpoint outside the stream")
        # Pass A: the fixed flip of the future.
        rng = np.random.default_rng([seed, t])
        env = make_env()
        u, p = env._uniform.copy(), env._probability.copy()
        x, legal = env._contexts.copy(), env._legal.copy()
        # The bit at t is also hidden from that decision at delay zero.
        hidden = np.arange(len(u)) + max(1, delay) > t
        u[hidden] = rng.random(int(hidden.sum()))
        # 2. Protect only cells whose chosen response has already been seen.
        chosen = np.zeros_like(p, dtype=bool)
        chosen[np.arange(t + 1), base.action[: t + 1]] = True
        other = (~chosen) | hidden[:, None]
        p[other] = rng.random(int(other.sum()))
        # 3. Replace the suffix, including rows beyond the requested run. Every
        # entry moves to an end of its domain and every legal set is complemented.
        _perturb_future(x[t + 1 :], legal[t + 1 :], env.contract)
        env._uniform, env._probability = u, p
        env._contexts, env._legal = x, legal
        _compare(base, run_stream(env, make_controller(), t + 1, checkpoints=[t]), t)
        # Pass B: an independent random redraw of the same entries.
        rng = np.random.default_rng([seed, t, 1])
        env = make_env()
        u, p = env._uniform.copy(), env._probability.copy()
        x, legal = env._contexts.copy(), env._legal.copy()
        u[hidden] = rng.random(int(hidden.sum()))
        p[other] = rng.random(int(other.sum()))
        _redraw_future(x[t + 1 :], legal[t + 1 :], env.contract, rng)
        env._uniform, env._probability = u, p
        env._contexts, env._legal = x, legal
        _compare(base, run_stream(env, make_controller(), t + 1, checkpoints=[t]), t)
        report[t] = int(hidden.sum() + other.sum() + max(0, len(u) - t - 1))
    return report
