# Interfaces, types and shapes

Development release candidate 1.3.0rc2 (held before public `v1.3.0` tag). Default policy stays
`direct`/`mlp`; active CPU controller and `cpu_plus_gpu` stay OFF by default.
Historical G05 used mixed timing regimes and invalid CPU labels. Do not infer device superiority or equivalence. The corrected CPU fit is research-only.
Every module is
imported as `clipr_net.<name>`. `import clipr_net`
loads NumPy only; modules that fit or evaluate a network import PyTorch when
they are used. Errors of use raise `clipr_net.contract.ContractError`, a
`ValueError`.

Notation: `n` rows of a batch, `A` actions, `C x H x W` an input of `C` planes
on an `H` by `W` board.

## contract: the stream and its information boundary

| Object | Type and shape |
|---|---|
| `StreamContract(actions, delay, input_shape, input_dtype="float32", input_low=-1.0, input_high=1.0, default_action=None, default_mean=None)` | frozen description of a stream: `A`, the delay of feedback in ticks, the shape and range of a context. `actions` and `delay` refuse `bool` (`ContractError`) |
| `Choice(action, propensity=1.0, population="deploy", key=None)` | what a controller commits at one tick. `propensity` is a finite float in `(0, 1]` with a finite float64 inverse (`1.0 / float(p)`), matching the ledger; `population` is a nonempty `str` without `U+001F` (else `ContractError`) |
| `Feedback(issue, tick, release, action, propensity, population, bit, key)` | the single bit of the chosen action, delivered at tick `release = tick + delay` |
| `Environment` | `context(tick) -> (context, legal)` with `context` of `input_shape` and `legal` a boolean vector of length `A`; `read(tick, action) -> 0 or 1` (custom environments should re-check legality in `read`; duck-typed choices are outside the contract) |
| `Controller` | `act(tick, context, legal) -> Choice`; `observe(feedback)`; `digest() -> str`, a hash of everything the controller has learned |
| `run_stream(env, controller, ticks, checkpoints=(), on_issue=None, on_release=None) -> StreamLog` | the only driver. It validates `ticks` (non-bool integer `>= 0`), every context, legal set and choice, runs `on_issue` after the checks and before `read`, requires a 0-dimensional bit (`0` or `1`) from `read`, and calls `on_release(fb)` before `controller.observe(fb)` (if `on_release` raises, the controller never sees that feedback). Errors of use raise `ContractError` |
| `StreamLog` | `action` (ticks, int64), `propensity` (ticks, float64), `bit` (ticks, int8), `population` (list of str), `digests` (tick to controller digest); `hits()`; `decision_hash(upto=None)` (refuses non-`str` or `U+001F` populations with `ContractError`) |
| `TapeEnvironment(contract, contexts, uniform, probability, legal=None)` | exogenous tapes: `contexts` (ticks x input_shape), `uniform` (ticks), `probability` (ticks x A), `legal` (ticks x A, bool). A read is `uniform[t] < probability[t, a]` |
| `leak_check(make_env, make_controller, ticks, checkpoints, seed=0) -> dict` | reruns each checkpoint twice on the same perturbation set (unreleased uniforms, laws of unselected actions and unreleased ticks, future contexts and future legal sets): once with the fixed endpoint flip and once with an independent random redraw. The law and uniform of a released selected cell are kept; an empty checkpoint list tests nothing and returns `{}`. Decisions, propensities, populations, keys and the controller digest up to each checkpoint must not move in either rerun. Raises `LeakError` |

A controller receives nothing but `context`, `legal` and released `Feedback`.
The log, the tapes and the response law belong to the auditor. A stream that
returns or fails before its first read leaves a `TapeEnvironment` unread and
reusable; once a stream has read from it, the `TapeEnvironment` is ended when
`run_stream` returns or raises, and `context`, `read` and a new `run_stream`
then raise `ContractError`. Custom `Environment` objects are untouched by this
rule, and no public `end()` or `close()` method is added.

## sixbit: the archived simulator on that interface

`CONTRACT` (5 actions, delay 8, context in {-1, +1}^6, default action 0 with
mean 0.60). `environment(seed, kind, blocks=16) -> (TapeEnvironment, slots)`
with `slots` of shape blocks x 4 x 128, the probe positions inside each block;
`seed` is a non-bool integer `>= 0` and `blocks` a non-bool integer `>= 1` (else
`ContractError`). `BlockTableController(learner, slots)` commits one table per
block; `learner(x, y)` receives the released probes of the finished block, both
of shape 4 x 128 (`x` context indices 0..63, `y` bits), and returns a table of
64 integer actions in 0..4 (validated at the block boundary, else
`ContractError`, and stored as a private `int64` copy). `decode(context) -> int`
maps a context to its index.

## ledger: exactly-once feedback

`Ledger(scope, lifetime, capacity=65536, journal=None, sync=False, limit=200000)`

| Call | Result |
|---|---|
| `issue(tick, action, propensity=1.0, population="deploy", key=None, model="", delay=0) -> Receipt` | records the read; the response is due at `tick + delay` |
| `resolve(receipt, bit, tick) -> (outcome, Feedback or None)` | `outcome` is `applied`, or the reason for refusing: `duplicate`, `closed`, `early`, `late`, `stale` (issued before a reset), `foreign` (another scope), `unknown`, `cancelled` |
| `cancel(receipt, tick)`, `sweep(tick)`, `reset(tick)` | withdraw an issue, censor what has expired, start a new generation |
| `check()`, `state()`, `digest()` | conservation `issued == open + applied + withdrawn + censored` (`check()` uses explicit checks that hold under `python -O` and raises `LedgerCorrupt` instead of `AssertionError`); counters; hash of the state |
| `compact()`, `close()`, `Ledger.recover(journal)` | bound the journal (resolving symlinks to their target and preserving permission bits); recover after a crash. A torn last line is cut and `torn` is set; earlier damage, unknown ops (outside `issue`, `resolve`, `cancel`, `sweep`, `reset`, `snapshot`) and malformed state raise `LedgerCorrupt` before the journal is modified (legacy record fields are not re-validated) |

A due tick must be representable. The last admissible tick is capped at 2**63 − 1. Complex propensities are rejected before mutation.

A late or missing response is censored by the time rule alone, never counted
as a wrong answer. `issue` raises `LedgerFull` when `capacity` issues are
unresolved. Ledger integers (`tick`, `delay`, `action`, receipt `generation` and
`issue`, `lifetime`, `capacity`) are non-bool integers below `2**63`
(`ContractError`; `capacity >= 1`). `population` must be a nonempty `str`,
`model` a `str`, and `resolve`'s `bit` a non-bool integer `0` or `1` (bool,
float and arrays raise `ContractError`). Unserializable records raise
`ContractError` before any state change without setting the writer failed. Use
one writer, string keys and one unique `scope` per live ledger (a `Receipt` is
`(scope, generation, issue)`). Journal handles are unbuffered (`buffering=0`),
so a failed or closed handle and garbage collection never write; after a journal
error or close the writer is terminal. A failed constructor removes only the
file it created (existing paths still raise `FileExistsError`). There is no
receipt status query: recover on disk and inspect `state()`. An issue index in
`open` (string key) is still open and may be resolved; one below `next` that is
not in `open` is closed, so retrying returns `closed` or `duplicate` without
`Feedback`. A compaction failure after a committed record raises even though
the record is applied, and with `sync=False` an acknowledged tail can be lost
and its receipt numbers issued again after recovery. After a failure the stream
ends; the recovered ledger is the record and the learner may lag behind it,
never run ahead. The state of an external optimizer needs its own durable
transaction. Observation arrays and legal masks are isolated from the
simulator. A counterfactual check cannot rule out arbitrary external references.

## board: direct path and skippable relational branch

`BoardConfig(in_channels, height, width, outputs, hidden=12, roles=4, trunk="cnn", residual=True, relational=True, wiring="dag", votes=True, binding=True, alin=True, neighbors="top2", hr=True, crs=True, lc=True, bound=None, seed=17)`.
Each switch removes one component. `BoardConfig.legacy(in_channels, height,
width, outputs, style)` gives the configuration of a research style (`mlp`, `cnn`, `plain`, `full`, `chain`,
`flat`, `unbound`, `nohr`); for those, parameters, outputs and gradients equal
`clipr_net.model.CliprBoard`.

`RelationalBoard(config)` is a `torch.nn.Module`.

| Call | Shapes |
|---|---|
| `forward(x, select=None, *, legal=None, default_logit=None, details=False, meter=NULL, dense_above=None)` | `x`: n x C x H x W float on the model's parameter device and dtype (mismatch raises `ContractError`). Returns logits n x outputs, and with `details=True` also a dictionary with `base` (non-aliased direct logits, n x outputs), `rows` (selected rows) and the intermediate tensors of the branch |
| `select` | `None`: every row. Row indices (1-D int, each at most once; 2-D arrays raise `ContractError` on both relational and non-relational models) or a boolean mask of length n: only those rows pay for the branch; the others keep their direct logits. `"certified"`: the rows returned by `uncertain` |
| `uncertain(base, legal=None, default_logit=None)` | needs `bound`. Rows whose winning output could change under an update in [-bound, bound]. `legal`: n x outputs bool. `default_logit`: a fixed alternative that receives no update |
| `paid()` | the modules that belong to the branch only |
| `fallbacks` | count of rows whose non-finite update was replaced by the direct logits (isolated per row; distinct rows counted once across retries) |

A non-finite logit on the direct path raises `NumericalError`. `decide(logits,
legal=None, default_logit=None)` returns the chosen index per row; with a
default, index 0 is the default and ties go to it. `sfl_loss(logits, aux,
index, label, grid=None, base_weight=0.25, hr_weight=0.10)` is the fit loss on
read addresses: `index` (outputs x m) holds the row of each read and `label`
its bit.

Guarantees: ordered full selection is bitwise the dense pass; on CUDA, gradient
identity with `CliprBoard` requires `torch.use_deterministic_algorithms(True)`
(`torch.backends.cudnn.deterministic = True` alone is insufficient for ALIN
`gather` backward atomics; set `CUBLAS_WORKSPACE_CONFIG=:4096:8` for general
GEMMs). An empty selection calls no module of the branch; with `bound`, the
certificate applies to skipped rows. Gathered computation can round differently
from a full batch. Near-tie retry is a heuristic, charged as both passes. Use
`select="strict"` in deterministic evaluation for a full reference whenever any
row is uncertain. All-certain batches still skip. `rows` describes the request,
`executed_rows` the final evaluation, `hr_rows` the reconstruction targets when
present. None denotes full input order. `dense_retry` records re-execution.
Training a subset changes the update. A dense fallback aligns targets to the
actual prediction rows. `clipr_net.model.squash` uses a unit-scaled autograd
backward finite for norms up to `1e19`. Both `CliprBoard` and `RelationalBoard`
are verified across batch sizes `1, 7, 32` in FP32 and FP64 (with exact `0.0`
FP64 parity across all eight `LEGACY` styles), `state_dict` round-trips
(`weights_only=True`), CPU/CUDA device transitions, and CPU/CUDA
`torch.amp.autocast` (`bfloat16`/`float16`, including `bound=0.5`,
`select="certified"`). Because `seed` selects the static `parents` DAG
topology (not stored in `state_dict`), instantiate checkpoints with the
matching `seed`. Without autocast, mismatched input dtype or device
raises `ContractError` on `RelationalBoard` (`RuntimeError` on `CliprBoard`).
In `A04`, legacy `held_out` was verified to be an exact affine leave-one-out
mean (`demoted_static`); use `clipr_net.capsule` for zero-leakage masked
cross-reconstruction experiments.

## gate: exact decision-value arithmetic

All functions accept `fractions.Fraction` and return exact values for exact
inputs.

| Function | Meaning |
|---|---|
| `pregate(delta, z, weight=None)` | value of deciding from the full record, value of the best rule that reads only `z`, and their difference, the regret of the cheap rule |
| `information_value(delta, z, w, weight=None)` | the most a reader of `z` should pay to also read `w` |
| `plan(intervals)` | choice among plans from prior intervals of their net value, or `None` when they are not separated, with a regret bound per plan |
| `call_probability(gain, price, temperature)` | logistic call rule with its limits at temperature 0 and infinity |
| `backward(kernels, payoff)` | value of a sequence of commands under reference kernels; validates support lengths, row stochasticity (tolerance `1e-12` for float, exact for `Fraction`) and finiteness (`ContractError`) |
| `transport_radius(eps, values)`, `transport_verdict(estimate, radius)` | the radius under bounded deviation, and the verdict `reuse`, `direct` or `undetermined` |
| `hoeffding_radius(n, tests, alpha=0.05, pending=0)`, `safe_horizon(net, drift, mass, cap=64)` | simultaneous radius for predeclared means; steps a gain survives under a stated drift bound |
| `MismatchMonitor(tolerance, alpha=0.05, lam=None, window=32, alarm=None)` | licence to reuse decisions: `add(mismatch)`, `upper()`, `state` in `probation`, `licensed`, `withdrawn`. When `alarm is None`, requires a non-`bool` integer `window` (converted to Python `int` `w` before arithmetic); reads `Fraction` arguments exactly and other numbers via `Fraction(repr(float(x)))` (decimal values, e.g. `0.1 = 1/10`), re-checks `(0, 1)`, and computes the exact integer upper-tail count iff `w * q.bit_length() <= 131072` (where `tolerance = p/q` in lowest terms) and the reduced `alpha` denominator has at most `131072` bits; otherwise raises `ContractError` asking for an explicit `alarm` (which is unrestricted). Defaults `(0.10, 0.05, 32)` keep `alarm = 7` and `149` `probation` / `150` `licensed` clean audits |

In `clipr_net.decision`, `radius(mass, n, alpha=0.05)` rejects NaN or infinite
`n` (`ValueError`). `recover(network, masks)` is unchecked (expects shape
`(arms, 64)` and masks in `0..63`). `action(values)` is unchecked (NaN not
handled) and evaluates ties against `BASE = 0.60` in `float64` because
`np.vstack` promotes lower-precision inputs (e.g. `np.float32(0.6)` becomes
`0.6000000238418579 > 0.6` and beats arm 0, while `np.float64(0.6)` ties and
picks arm 0).

## cache: identical outputs and licensed reuse

`state_key(*parts) -> bytes` builds a canonical key from arrays, bytes, strings
and integers; shape and dtype are part of it. Unsupported types/dtypes (such as
`bfloat16`) raise `ContractError`.

`ExactMemo(capacity=65536, verify=0.0, seed=0, digest=None, same=_same, *, device=None, dtype=None, precision=None)`:
`evaluate(version, keys, compute, *, device=None, dtype=None, precision=None) -> list`.
`compute(rows)` is called at most once per call with the positions of the
distinct keys that are not stored. The full key is stored, so two keys with the
same `digest` never share an output. With `verify`, that share of hits is
recomputed; `_same` compares NaNs part-wise and returns `False` on cross-device
tensors (never raising `RuntimeError`); a mismatch empties the memo and raises
`CacheCorrupt`. `version` (with optional `device`, `dtype` and `precision`
tags) is the model's identity: weights changed in place under the same version
return stale entries, so use a new version or `drop(version=None)` after any
change. Bound memos reject conflicting tags (`ContractError`); unbound memos
separate slots per tag tuple.

`stats` adds up over calls: `requests` counts the keys asked for, `unique` the
distinct keys within each call (a key asked for in two calls counts twice),
`hits` and `computed` the distinct keys of a call that were found or computed,
`verified` the hits recomputed for checking, `collisions` the digest collisions
and `evictions` the entries dropped for capacity. `QuartzMemo.stats` is the same
dictionary (and stays `0` on timed calls, which bypass the memo).

`TransferReuse(monitor=None, consent=False, audit_rate=0.1, seed=0, capacity=65536, relicense="never")`:
`decide(key, tick, version, compute, lifetime) -> (decision, how)` with `how` in
`paid`, `same`, `transfer`, `audit`. Reuse across versions is a transplant, not
a memo: it is off without `consent`, needs a licence from audits on the
selected population and is withdrawn on an alarm. State mutations (`_version`,
`monitor.reset()`, eviction) are deferred until `compute` and `_same` succeed,
so a failing call leaves the object unchanged.

## cost: phase meter

`Meter(device=None, keep=100000, *, deadline_ms=None)`:
`with meter.phase(name, rows=0): ...`; `summary(deadline_ms=None)` returns per
phase calls, rows (nonnegative integer, else `ValueError`), wall and CPU time,
p50, p95, p99, maximum and, with a deadline, the overruns. Spans must exit LIFO
and be entered once in a single thread without yield/await (unsupported misuse
is not detected). Device strings (`"cpu"`, `"cuda"`, `"cuda:<n>"`) are validated
eagerly (`ValueError`; `int`, `bool`, uppercase or whitespace strings are
rejected). On a CUDA device `Meter` synchronizes at phase boundaries, charges
that to `sync`, and includes the closing sync in the phase's wall time and
deadline overrun count. `NULL` is a meter that does nothing. Totals cover all
calls; percentiles (`percentile(sorted_values, q)`, `q` in `(0, 100]`) use the
first `keep` samples. Use `exclusive_wall_ms` and `exclusive_cpu_ms` to add
nested phases and register `deadline_ms` at construction for exact overrun
counts after truncation. Inclusive totals overlap.

`EventMeter(device="cuda", keep=100000, *, sync_top_level_entry=True, deadline_ms=None)`:
stream-scoped CUDA Event meter with top-level-only entry drain (`entry_sync`).
`with em.phase(name, rows=0, *, kind="compute", stream=None, reset_peak=False): ...`
validates `kind` in `("compute", "transfer_h2d", "transfer_d2h", "cpu", "overhead")`
and enforces LIFO / single-entry (`RuntimeError`). `summary(deadline_ms=None)`
reports `gpu_event_ms`, `excl_gpu_event_ms`, `cpu_submit_ms`, `cpu_sync_ms`,
`sync_entry_ms`, `sync_exit_ms`, `wall_ms`, `excl_wall_ms`, `overlap_ms`,
quantiles, and distinct `wall_over` / `gpu_over` when a deadline is set.
`equal_compute_totals()` returns `compute_gpu_ms`, `transfer_h2d_gpu_ms`,
`transfer_d2h_gpu_ms`, `cpu_submit_ms`, `cpu_sync_spin_ms`, `sync_entry_ms`,
`sync_exit_ms` and `total_excl_wall_ms` (summing non-`entry_sync` exclusive wall
time in integer nanoseconds so it telescopes to top-level `wall_ms`).
`calibrate_overhead(device="cuda", reps=200, warm=20)` measures
`sync_empty_ms`, `event_pair_record_ms`, `event_pair_sync_ms` and
`tiny_launch_ms`. `peak_memory(device=None)` validates `device` eagerly and
reports high-water RSS bytes (and `cuda_bytes` when CUDA is requested), or
`None` on platforms without `resource`.

## policies and stream: the six-bit stream with the release default

`policies.DEFAULT == "direct"`, `policies.DEFAULT_STYLE == "mlp"`,
`policies.RESEARCH`: the nine other policies. `Policy(name, seed).table(scores,
x, y, t) -> (table, diagnostics)` with `scores` of shape 4 x 64 (estimated
means of the four arms on the 64 contexts) and `x`, `y` as in `sixbit`.

`stream.run(seed, kind="mixed", policy="direct", style="mlp", steps=12, blocks=16, research=False, strict=False, chooser=None) -> dict`
with `hits`, `score` (100 x hits / reads - 0.25), `block_hits`, `tables` (hex,
one per block), `fallbacks` and `decisions` (hash of the committed stream).
`seed` is a non-bool integer in `0..18446744073709551` (`stream.MAX_SEED`), and
`steps` (in `stream.learner`) and `blocks` (in `stream.run`) refuse `bool`
(`ContractError`). Anything but the default needs `research=True`. `chooser` is a policy of the
caller with the same `table` method. A failing policy leaves the direct table
and a failing fit the default action, each with an entry in `fallbacks`;
`strict=True` raises instead.

Withdrawal in `guard` stops ordinary paid calls from the triggering block.
In `Policy.table` for `guard`, `advantage` and `boundary` run before `total`
or `mass` are updated; a `ValueError` (including `ContractError`) from
`boundary` raises `ContractError("guard probe block: ...")` and leaves
`total`, `mass`, `withdrawn`, `previous` and `guard_scope` unchanged (and
running totals commit only after `bank.apply` returns or upon withdrawal).
A manual `reset_guard(*, scope)` starts a new evidence scope (rejecting
non-`str`, blank, or previously used scopes with `ContractError`); callers
must substantiate the reset. By contrast, `licensed` revokes only the
cross-version transfer licence in `TransferReuse`: once withdrawn, live
entries are blocked and each request runs fresh paid reconstruction via
`compute()` (no fallback to the direct table; with `relicense="never"` the
withdrawn state is absorbing). The default stays `direct`. Supported stream
kinds are `mixed`, `mux` and `reverse`. Memoized arrays preserve rank, shape
and dtype. Use plain numeric arrays and deterministic evaluators with
explicit identities.

## reentry: opt-in randomized audits of a withdrawn guard

Experimental owner for auditing a withdrawn `guard` over contiguous future
ticks without mixing audit reads into ordinary `Bank` calls. The `150`
clean-audit licence bound belongs to `MismatchMonitor`, not to `GuardReentry`.

| Call / property | Contract |
|---|---|
| `Trial` | frozen record `(scope, epoch, tick, due, direct, challenger, treatment, action, treatment_probability=0.5)` with `action_probability` (`1.0` when `direct == challenger`, else `0.5`) |
| `GuardReentry(policy, *, seed, alpha=0.05)` | attaches as the sole `_audit_owner` of a `guard` policy with `alpha` in `(0, 1)`; keep the design `seed` unknown to the environment and retain one owner across epochs |
| `begin(*, now, start, size, delay, cost, audit_cost=0.0)` | reserves `[start, start + size - 1]` plus the delay tail up to `start + size - 1 + delay` while withdrawn with no open audit. Requires non-bool nonnegative integers, `size > 0`, `delay > 0`, `now >= clock`, `start > max(now, reserved)`, and finite nonnegative `cost`/`audit_cost` in units of a correct answer |
| `issue(tick, direct, challenger) -> Trial` | commits both arms in `0..ARMS` before flipping a private fair coin; one issue per reserved tick in order |
| `observe(ticket, tick, bit)` | accepts the exact `Trial` object at `tick == ticket.due` with integer `bit` `0` or `1` (`bool` rejected). Stale, foreign, late, early, or duplicate responses raise `ContractError` without changing state |
| `evidence() -> dict` | running lower confidence bound over the longest complete issuance prefix `n` (`epoch_alpha = alpha / (e(e+1))`, Hoeffding radius `sqrt(2 log(n(n+1)/epoch_alpha) / n)`, `lower_net = gain - radius - cost - audit_cost`). Only `finish()` may authorize a reset |
| `finish() -> dict` | requires `prefix == size` (else raises `ContractError` and leaves the epoch open). Always adds `next_scope` and `refused` (default `None`). When `lower_net > 0`, selects the first unused scope in `audit-{epoch}-{start}`, `audit-{epoch}-{start}.1`, ...; if `reset_guard` raises `ContractError`, records `reset=False` and `refused=str(exc)` without re-raising. Always closes the epoch exactly once |
| `abort() -> dict` | closes an open epoch with `reset=False`, `aborted=True`, and `epoch_alpha`; returns no `gain`, `radius`, `lower_net`, `next_scope`, or `refused`. Interval and `epoch_alpha` remain spent |
| `history`, `counters` | immutable tuple of `(result, ((trial, bit_or_None), ...))` per closed epoch; `audit_challenger_calls`, `audit_reads_issued`, `audit_cost`, and `alpha_spent = alpha * e / (e + 1)` |

A missing or late bit leaves the epoch incomplete, so `finish()` refuses and
only `abort()` closes it (spending `epoch_alpha`). There is no persistence or
multi-writer guarantee; controller restarts, forks, or raw `reset_guard` calls
bypass cumulative error-budget guarantees.

### Research-only lease, persistence, and error-budget extensions (`J04`)

Unused by the default `direct`/`mlp` path and by `GuardReentry`.

| Object / function | Contract |
|---|---|
| `PipeAlphaBudget(alpha_tot=0.05)` | stage-level alpha allocation (`reserve`, `snapshot`) |
| `ELondTracker(alpha=0.05, *, min_theta=20.0)` | online e-LOND threshold tracker (`begin_epoch`, `close_epoch`) |
| `PersistentErrorBudget(state_path, *, family_id, alpha_f=0.05, expected_generation=None, lock=True)` | atomic, hash-chained WAL (`WAL_SCHEMA`, `BUDGET_SCHEMA`, `K2_KEY_SCHEMA`, `FAMILY_SCHEMA`) with single-writer file lock and fail-closed F1–F7 fault guards (`begin`, `audit`, `bit`, `close_epoch`, `abort_epoch`, `register`, `snapshot`, `load_or_fail_withdrawn`, `close_handle`) |
| `LeaseStateMachine(*, tolerance=0.1, lam=0.4, window=32, alarm=7, pilot_p0_max=0.01, initial_n_star=None, initial_alpha=0.05)` | separates ordinary calls, randomized re-audits, and reactivation (`begin_epoch`, `observe_audit`, `ordinary_decision`, `upper`); enforces zero ordinary paid calls while withdrawn or re-auditing and the exact `149`/`150` clean-audit boundary under default parameters |
| Helpers | `compute_family_id`, `compute_k2_key`, `double_index_alpha`, `global_index_alpha`, `n_star_for_alpha`, `kkt_stage_allocation`, `elond_threshold`, `bernstein_cusum_threshold`, `l95_c_le`, `expected_audits_to_license`, `robustness_for_l_lo`, `order_statistic_interval` |

## joint (research-only)

Research-only two-arm observation DTOs, commitments, delayed-feedback ledger,
MEI design helpers, and streaming/screening utilities (`J01`–`J03`, `J07`).
Nothing in the default `direct`/`mlp` path imports or enables this module;
all validators fail closed with `ContractError`, and experimental stream
policies remain gated by `research=True`. On the locked `J07` confirmation
(`underpowered_exploratory` lock, `128` CPU + `32` CUDA seeds),
`joint_discovery_reentry` beat `best_unary` (`+1.7101 pp`) but lost to
`direct_reinvest_steps` (`-1.1309 pp`) and `cheap_proxy` (`-1.6763 pp`), so
`policies.DEFAULT` remains `"direct"` and `policies.DEFAULT_STYLE` remains
`"mlp"`.

| Object / constant | Contract |
|---|---|
| `TwoArmProbeDTO(tick, context_bits, chosen_arm, propensity)` | strict issued-probe record; forbids latent/oracle fields (`FORBIDDEN_PROPOSER_KEYS`) |
| `TwoArmReleaseDTO(tick, reward_bit)` | strict released-reward record accepted only in ascending issue order |
| `PropensityCommitment(scope, generation, tick, digest)` | SHA-256 commitment over `(scope, generation, tick, propensity)` using IEEE-754 hex float encoding (`PROPENSITY_COMMIT_SCHEMA`) |
| `TwoArmStreamGuard(scope, generation=0, *, min_propensity=1e-6, require_fixed_pi=True)` | enforces probe/release boundary (`issue`, `release`) and strict `FIXED_PI = 0.5` positivity without clipping |
| `ScoreCommitment(scope, generation, tick, model_tag, digest)`, `FrozenScoreDecision(commitment, selected_index, selected_sign, policy_hash)` | pre-readout frozen score commitments (`SCORE_COMMIT_SCHEMA`) |
| `DelayedFeedbackLedger(scope, generation=0, *, min_propensity=1e-6, require_fixed_pi=True)` | 8-state issue-order delayed ledger with `worst`-only interim statistics (`issue`, `receive`, `cancel`, `sweep`, `complete_prefix`, `issue_order_resolved`, `interim_worst_case_stats`, `censoring_stats`) |
| `NoFeedbackTwinEnv(scope, generation=0, *, require_fixed_pi=True)` | matched no-feedback control twin (`issue`, `advance_and_censor`) |
| `PUBLIC_DESIGN_FIELDS`, `RESOURCE_LIMITS` | public MEI whitelist `['C0', 'H', 'M', 'd', 'delta_fa', 'delta_miss', 'lam_tau', 'r_bar']`; caps `max_ram_bytes = 268435456` (256 MiB), `max_d_order3 = 64`, `max_d_order2 = 128`, `max_wall_seconds = 120.0` |
| Helpers | validation (`validate_*`, `verify_*`, `check_*`, `enforce_streaming_caps`), IPW/SN-IPW/Hajek/cross-prediction (`estimate_ipw_d3`, `estimate_snipw_d3`, `hajek_cell_difference`, `centered_ht_pseudo_outcome`, `prequential_cross_predict`, `cross_fitted_bayes_value_r1_r2`), exact-binomial tests and MEI (`compute_mei`, `exact_binomial_*`, `weighted_bonferroni_sample_size`, `s1res_test`, `s1two_exact_test`, `s1phi_test`), and allocation/support checks (`allocate_minimax_budget`, `equal_compute_proposer_comparison`, `classify_propensity_support`, `support_lower_tail_check`, `ope_censoring_interval`, `compare_with_no_feedback_twin`, `compare_delay_modes_diagnostic`) |

## capsule (research-only, lazy-imported)

Content × role low-rank Conceptual Field with iterative dynamic routing,
Gram/adjoint unbinding, and zero-leakage masked decoding (`A02`, `A04`, `A05`,
`A06`). Not imported by `import clipr_net`, unused by the default `direct`/`mlp`
path, and not promoted over `direct`/`mlp`.

| Object / function | Contract |
|---|---|
| `CapsuleConfig(content_dim, role_dim, rank, capsules=4, routing_iters=3, outputs=2, n_queries=None, ridge=1e-2, unbinding="gram", binding=True, residual_feedback=True, seed=220201)` | validates positive integer dimensions (`content_dim`, `role_dim`, `capsules >= 2`), `unbinding` in `("gram", "adjoint")`, and finite positive `ridge` (`ContractError`) |
| `CapsuleConceptualField(config).forward(raw, roles, mask=None, query_roles=None, *, details=False)` | `raw` `(B, N, C)`, `roles` `(B, N, R)`, optional bool `mask` `(B, N)` (at least one observed slot per row), optional `query_roles` `(B, Q, R)` when `n_queries` is set. Replaces `raw[mask]` with zeros prior to encoding (`0.0` forward and autograd leak from masked slots) |
| `MeanDecoderControl`, `count_parameters`, `effective_rank`, `estimate_capsule_macs`, `estimate_mean_control_macs`, `match_mean_control_hidden`, `mean_offdiag_cosine` | equal-parameter/MAC mean-decoder controls and spectral/geometry diagnostics |

Precision and device contract (`tests/test_arch_api.py`): verified for batch
sizes `1, 7, 32`, `state_dict` round-trips (`weights_only=True`), FP32 and FP64
forward/backward, and CPU/CUDA transitions. Mismatched input/parameter dtype
raises `RuntimeError`. Under `torch.amp.autocast`, CPU `bfloat16`/`float16`
complete with finite outputs; on CUDA, `unbinding="gram"` raises `RuntimeError`
(`linalg.solve` dtype mismatch) under `float16`/`bfloat16`, while
`unbinding="adjoint"` completes with finite outputs. Use FP32 or FP64 for
`unbinding="gram"` on CUDA.

Evidence calibration (`A02`, `A04`, `A05`): exact slot-permutation and `O(R)`
role-rotation symmetry (`<=3.01e-14` / `<=2.80e-14` in FP64). Beats
equal-parameter/MAC mean controls under role rotations/swaps (`A02` Regime A
`0.9359`/`0.6144 R^2`, Regime B mux `0.8234`; `A05` `rf_reduced`
`0.909`/`0.99 R^2`), but loses to `mean_hr` on mean-sufficient tasks (`A02`
Regime C `0.6219` vs `0.9266`), to `cnn_matched` on order-dependent sequences
(`A05` `0.516` vs `0.806`), and to `direct` on `stat_sufficient` tasks (`A05`
`0.932` vs `0.977` at 9x CPU retrain time). Routing `T=3`, residual feedback,
and Gram vs adjoint show no gain on clean orthonormal roles.

## alin (research-only, lazy-imported)

Decoupled latent relation GNN `G_latent(x)` and computation wiring graph
`G_comp` (`fixed_chain`, `fixed_resnet`, `randwire_ws`, `randwire_dag`) with
forward-hook sparse kernel execution audit (`A03`, `A04`, `A05`, `A06`). Not
imported by `import clipr_net`, unused by the default `direct`/`mlp` path, and
not promoted over `direct`/`mlp`.

| Object / function | Contract |
|---|---|
| `ALINConfig(in_channels, height, width, outputs, hidden=24, msg_hidden=24, local_encoder="resnet", comp_wiring="randwire_ws", comp_nodes=6, comp_ws_k=2, comp_ws_p=0.5, latent_mode="dynamic_topk", top_k=2, latent_iters=2, rewire_each_step=True, allow_self=False, seed=220301, comp_seed=220311)` | independent switches for `G_latent(x)` (`dynamic_topk`, `fixed_ring`, `fixed_random`, `fixed_pairs`, `fixed_all`, `self_attention`, `none`) and `G_comp` |
| `ALINModel(config).forward(x, *, intervention=None, return_stats=False, record_trace=False)` | `x` `(B, C, H, W)` float; optional `InterventionSpec(row_mask=...)` (bool or 1-D unique int). Unselected edges and pruned rows are excluded before message/node/stage kernels (`dense_mask_bypass=False` verified by hooks; `router_scores_computed` reported separately) |
| `CompGraphSpec`, `ExecutionStats`, `InterventionSpec`, `build_comp_graph`, `build_fixed_latent_edges`, `count_parameters`, `detect_dense_mask_bypass`, `verify_no_dense_mask_bypass` | DAG builders, intervention specs, and hook-based bypass verification |

Precision and device contract (`tests/test_arch_api.py`): verified for batch
sizes `1, 7, 32`, `state_dict` round-trips (`weights_only=True`), FP32 and FP64
forward/backward, and CPU/CUDA transitions. Mismatched input/parameter dtype
raises `RuntimeError`. **Not AMP-supported**: `torch.amp.autocast` raises
`RuntimeError` under both CPU and CUDA (`bfloat16`: `index_add_`/`index_copy_`
dtype mismatch; `float16`: `-1e9` mask overflow). Use FP32 or FP64.

Evidence calibration (`A03`, `A04`, `A05`): fixed graphs suffice on
local/static tasks (`local_fixed_sufficient` `0.7930` vs dynamic `0.5938`;
`static_longrange_fixed` `0.9753` at 20% edges vs dynamic `0.6458`). On
`cond_2hop_dynamic`, dense uniform (`0.9609`) outperforms hard top-2 (`0.8151`),
and `randwire_ws` shows no gain over `fixed_chain`. In `A05`, `rf_full`
(`ALIN+SFL+CRS+LC+binding+HR`, `1,940` params, `10,708` MACs) is strictly
Pareto-dominated by `rf_reduced` (`binding+HR`, `888` params, `5,220` MACs).

## game_contract (research-only, lazy-imported)

Formal observation contracts and strict 7-identifier memo partitioning (`G01`,
`G02`). Not imported by `import clipr_net`, torch-free, and unused by default
`direct`/`mlp`.

| Object / function | Contract |
|---|---|
| `SingleReadoutContract`, `SelfPlayContract`, `default_game_contract_registry()` | separate registries for delayed single-bit bandit/stream signals (logged positive propensity, no unread outcomes or trajectory targets) vs policy/value game trajectories (legal-masked policy summing to 1, terminal/delayed outcome, no unread outcomes or unobserved sibling-branch rewards) |
| `GameMemoKey`, `build_game_memo_key(...)`, `KEY_FIELDS` | partitions strictly on `(state_key, path_key, rng_key, rule_id, weights_sha256, generation, evaluator_id)`; `path_key=None` allowed only for strictly Markov evaluation |
| `PartitionedGameCache`, `SiblingBranchGuard`, `GuardedGameEvaluator` | fail-closed cache (`CachePartitionError`, `UnobservedBranchError`) rejecting missing/mismatched identifiers, path-dependent state aliasing, forbidden signal fields (incl. nested containers and structured `np.void`), and unobserved sibling-branch rewards; `cache=None` or `enabled=False` falls back to pure evaluator |

## quartz_gpu (research-only, lazy torch import)

CLIPR PyTorch GPU pattern-network worker speaking the QUARTZ `QZ173`
`bin_io_fast_unix` protocol (`QZ173B01` / `QZ173R01`) over a short `AF_UNIX`
socket (`<108 B`) to `mcts_demo --server` (`G03`, `G05`). Importing `clipr_net`
or `clipr_net.quartz_gpu` does not import `torch`. Never loads external QUARTZ
Gen2 checkpoints (`is_clipr_model=false`).

| Object / function | Contract |
|---|---|
| `build_clipr_quartz_net`, `train_clipr_quartz_weights`, `save_canonical_weights`, `load_canonical_weights`, `weights_digest_from_sha256` | canonical timestamp-free `CLPRW01` weights (`54,262` params) with deterministic SHA-256 identity |
| `QuartzGpuWorker`, `paired_quartz_gpu_server`, `make_short_sock_path`, `qz173_roundtrip` | tracks live forward-hook telemetry (`live_rpc_calls`, `live_gpu_forwards`, `live_forward_hook_calls`) separately from warm server cache hits; optional `fast_unchecked` mode cuts GPU-CPU syncs `4->1`; fails closed on weight swaps and deadlines |
| `encode_tictactoe_planes`, `encode_mnk_tictactoe_planes`, `eval_reference_cpu`, `configure_deterministic_runtime` | deterministic plane encoding and CPU FP32 parity reference (`<=1.19e-7` policy / `<=3.43e-7` value in `G03`) |

## quartz_cpu (research-only, lazy torch import)

Lightweight CPU feedback controller trained strictly on past released QUARTZ
search/audit telemetry (`G04`, `G05`). Importing `clipr_net` or
`clipr_net.quartz_cpu` does not import `torch`. Reuses `game_contract`
forbidden fields, `SingleReadoutContract`, and 7-identifier memo partitioning.

| Object / function | Contract |
|---|---|
| `DEFAULT_AUTHORITY_MODE = "observe_only"`, `AUTHORITY_MODES = ("observe_only", "active")`, `enforce_path_safety_gate(...)` | separates authority explicitly; path-dependence contamination locks effective default mode to `observe_only` and refuses promotion to `active` (`active` and `cpu_plus_gpu` stay OFF by default after `G04`/`G05`) |
| `QuartzCpuController`, `ControllerDecision`, `TelemetryRecord`, `DelayedAuditLedger`, `WithdrawalLeaseTracker` | delayed-receipt censoring, new-game reset isolation, and fail-safe bypass to `observe_only` on CPU budget overrun, inference error, or non-finite output |
| `build_prefix_training_samples`, `train_cpu_controller`, `save_controller_weights`, `load_controller_weights` | strict prefix-only training (`CLPRCPU01`, `387` params) excluding pending/future/missing records and unfinished games |

## games and search

A game provides `actions`, `shape`, `initial()`, `legal(state) -> bool vector`,
`play(state, action) -> state`, `outcome(state)` (`None`, or +1, 0, -1 for the
player to move), `encode(state) -> float32 C x H x W` from the mover's point of
view, and `key(state) -> bytes`. States are immutable and hashable.
`MNK(rows=3, cols=3, k=3)` and `Ring(sites=8)` implement it. `solve(game)`
returns exact values by exhaustive search. `play_game(game, first, second, state=None, limit=10000)` returns the result
for the first player and the moves. An action must be an integer (`int` or
NumPy integer scalar, not `bool`; 0-d arrays and tensor scalars are refused) in
range and legal, else `ContractError` without coercion.

Cache lookup includes the encoded array shape, dtype and content, game information and device. Encoding is charged even on a hit. Signed conversion precedes negation.

An evaluator maps a state to `(prior over actions, value)`.
`NetEvaluator(game, net, version, memo=None, device=None, meter=NULL)` wraps a
network whose output is 1 x (actions + 1): policy logits, then one value logit.
`device=None` (default) follows the network's first parameter device, falling
back to `"cpu"` when parameterless. The memo trusts `version`: weights changed
in place under the same version, or a network sampled in training mode, are
served from the memo; give new weights a new version. Network evaluation splits
`"network"` and `"d2h"` meter phases. Illegal actions get prior 0; a non-finite
output is replaced by the uniform legal prior and value 0 and counted in
`fallbacks`. `Search(game, evaluator, c_puct=1.5, clock=time.perf_counter).run(state, simulations=None, seconds=None, prior=None)
-> Result` with `action`, `visits`, `value`, `simulations`, `evaluations`.
Invalid `c_puct`, `seconds`, priors (including text/buffer/non-real objects) or
evaluator values raise `ContractError` without changing counters. The search
counts root evaluation within a soft deadline. A running evaluator may overrun
it. A zero simulation request is invalid. When time expires before a completed
simulation, the highest legal prior wins. The search is deterministic for a
positive simulation count with deterministic evaluation; ties go to the lowest
action. `Search.player(...)` and `greedy(evaluator)` give players for
`play_game`; `TableEvaluator(prior, value, index)` reads priors and values from
tables.

## quartz: client of the QUARTZ server

`QuartzServer(binary, *, args=("--server",), env=None, cwd=None, timeout=30.0)`
starts the server as a child process and checks that it speaks API 1.x. Relative
and bare `binary` paths are resolved against the caller's working directory at
creation (not `cwd`, not `PATH`). Unreadable binaries (e.g. mode `0o111`) fail
pre-spawn with `no_binary`. `timeout` must be a finite real in
`(0, threading.TIMEOUT_MAX]`, else `ContractError` before launching a child.

| Call | Meaning |
|---|---|
| `move(game, *, way="direct", board=None, player=None, moves=None, fallback=False, retries=0, **control) -> dict` | the server's response plus `clipr_way`, `clipr_retries` and, after a fallback, `clipr_fallback_from`. Sets `controller_mode` (`baseline` for `direct`, default `quartz_prod` otherwise) and `require_evaluator`, sends remaining allowance as `budget_us`, and drops budget fields, `require_evaluator` and `evaluator` on fallback; other control fields pass through. Only `budget_us`, `budget_scope`, `budget_reserve_us` and `hard_budget` make a call timed, and each requires `budget_us` |
| `way` / `observed_way(response)` | `direct`: baseline search. `cpu`: production controller, no GPU evaluator. `gpu`: GPU evaluator, no neural CPU observer. `both`: evaluator and observer. `observed_way` returns `None` when a response does not state its way (raising `QuartzError("way_mismatch")`). `"gpu"` and `"both"` attest lane configuration (`evaluator_loaded`, `observer_sha256`), not a live GPU worker RPC: warm server cache hits still report `evaluator_loaded=True` and `gpu_blocks=1` after a worker exits |
| `configure(lane, **fields)` | `configure_prod` of the server. On 1.3.0, omitted fields or `None` preserve the existing attachment; only `gpu_spec=""`/`"none"` detaches the evaluator and only `observer_path=""` detaches the observer; `require_evaluator` stays sticky `True` until explicitly set `False`. The reply echoes the request rather than effective lane state, so verify attachment with a move probe |
| `request(message) -> dict` | one JSON object in, one out |
| `identity` | name, version, API and SHA-256 of the binary as started (immutable across later replacements or symlink repoints) |

`TRANSPORT_SLACK_NS = 5_000_000` (5 ms). For timed moves, the outer wall
deadline covers the full `budget_us` plus `TRANSPORT_SLACK_NS` (needed even when
`budget_reserve_us == 0`); `budget_reserve_us` is server time inside
`budget_us` and is neither subtracted from the deadline nor added back on
retries. A budget too large for a floating-point outer deadline raises
`ContractError`. On a stalled GPU worker, QUARTZ waits through
`MANDATORY_ROOT_POLL_GRACE_NS173` (78.25 ms) before returning typed
`evaluator_call_failed`; if that exceeds the outer deadline (or `timeout` for
untimed calls), the server is stopped with `QuartzUnavailable` and
`retries`/`fallback` do not run.

`QuartzError(code, message)` carries the server's `error_code`.
`budget_exhausted` is a `QuartzError` when no time is left or a reply arrives
late (server stays up), and a `QuartzUnavailable` when the deadline passes while
waiting (server stopped). `QuartzUnavailable` means no usable server:
`no_binary`, `binary_changed` (replaced while starting), `no_handshake`,
`api_mismatch`, `timeout`, `server_exited`, `bad_response` (including any output
beyond one line per request). After a timeout or malformed response the process
is stopped, so a late answer cannot be read as the answer to a later request.

`QuartzMemo(server, capacity=65536, verify=0.0, seed=0, digest=None, retries=0).move(game, *, way="direct", board, player, **control) -> (move, response or None)`
memoizes answers to raw-board requests under the full request (including live
server configuration and `weights_digest`) and the identity of the binary.
`retries` belong strictly to `QuartzMemo` (passing `retries` to `memo.move` or
to a memo-backed `QuartzPlayer` raises `ContractError`). Timed calls bypass the
memo and leave `memo.stats` at `0`. After an out-of-band worker swap,
`verify=0` serves stale entries; `verify=1` re-queries the server, whose own
cache can still serve pre-swap roots without raising `CacheCorrupt` (uncached
roots fail closed on digest mismatch). Call `configure()` (ideally with
`clear_cache=True`) on deployment swaps. `QuartzPlayer(server, mapping, *, way="direct", fallback=False, retries=0, memo=None, **control)`
is a player for `play_game`; an answer that is illegal in the CLIPR rules
raises. `TicTacToe()` maps `MNK(3, 3, 3)` to the lane `tictactoe`. The client
reads the server's pipe with `select` and needs a POSIX system.

## release and selfcheck

`release.describe() -> dict`: version (`1.3.0rc2`), defaults (`direct`/`mlp`),
`supported`, `research`, `module_status` (all 28 modules under `clipr_net`
tagged with `stability` in `stable`/`research_only` and honest
`evidence_level` in `PROVED_WITHIN_ASSUMPTIONS`/`IMPLEMENTATION_VERIFIED`/
`NUMERICALLY_CHECKED`/`NEGATIVE_RESULT`, citing `P0`–`P11`, `R01`–`R05`,
`J01`–`J08`, `A01`–`A06`, and `G01`–`G07`), `not_supported` (including
non-claims for `G02` equal-wall-time AlphaZero, `G03`/`G05` Gen2 separation,
and `G04`/`G05`/`G06` default-OFF active CPU / `cpu_plus_gpu`), and the running
environment. `selfcheck.run(names=None) -> list` of `{name, ok, detail,
seconds}`; `ok` is `None` for a check that cannot run here. Unset `QUARTZ_BIN`
skips `'quartz client'` cleanly; an explicitly invalid `QUARTZ_BIN` fails
closed with `QuartzUnavailable: no_binary` while `clipr stream` stays
`direct`/`mlp` on CPU.

## Command line

```text
clipr stream [--policy direct] [--style mlp] [--kind mixed] [--seed 9200] [--steps 12] [--blocks 16]
             [--research] [--strict] [--tables]
clipr info
clipr check
clipr demo | study | locked | reuse        research commands of the 0.x releases
```
