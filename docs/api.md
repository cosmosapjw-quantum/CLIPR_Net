# Interfaces, types and shapes

Release 1.0.0. Every module is imported as `clipr_net.<name>`. `import clipr_net`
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
| `forward(x, select=None, legal=None, default_logit=None, details=False, meter=NULL, dense_above=None)` | `x`: n x C x H x W float. Returns logits n x outputs, and with `details=True` also a dictionary with `base` (direct logits, n x outputs), `rows` (selected rows) and the intermediate tensors of the branch |
| `select` | `None`: every row. Row indices (int, each at most once) or a boolean mask of length n: only those rows pay for the branch; the others keep their direct logits. `"certified"`: the rows returned by `uncertain` |
| `uncertain(base, legal=None, default_logit=None)` | needs `bound`. Rows whose winning output could change under an update in [-bound, bound]. `legal`: n x outputs bool. `default_logit`: a fixed alternative that receives no update |
| `paid()` | the modules that belong to the branch only |
| `fallbacks` | count of rows whose non-finite update was replaced by the direct logits |

A non-finite logit on the direct path raises `NumericalError`. `decide(logits,
legal=None, default_logit=None)` returns the chosen index per row; with a
default, index 0 is the default and ties go to it. `sfl_loss(logits, aux,
index, label, grid=None, base_weight=0.25, hr_weight=0.10)` is the fit loss on
read addresses: `index` (outputs x m) holds the row of each read and `label`
its bit.

Guarantees: ordered full selection is bitwise the dense pass; an empty
selection calls no module of the branch; with `bound`, the certificate applies to skipped rows.
Gathered computation can round differently from a full batch. Near-tie retry
is a heuristic, charged as both passes. Use `select="strict"` in deterministic
evaluation for a full reference whenever any row is uncertain. All-certain
batches still skip. `rows` describes the request, `executed_rows` the final
evaluation, `hr_rows` the reconstruction targets when present. None denotes
full input order. `dense_retry` records re-execution. Training a subset changes
the update. A dense fallback aligns targets to the actual prediction rows.

## gate: exact decision-value arithmetic

All functions accept `fractions.Fraction` and return exact values for exact
inputs.

| Function | Meaning |
|---|---|
| `pregate(delta, z, weight=None)` | value of deciding from the full record, value of the best rule that reads only `z`, and their difference, the regret of the cheap rule |
| `information_value(delta, z, w, weight=None)` | the most a reader of `z` should pay to also read `w` |
| `plan(intervals)` | choice among plans from prior intervals of their net value, or `None` when they are not separated, with a regret bound per plan |
| `call_probability(gain, price, temperature)` | logistic call rule with its limits at temperature 0 and infinity |
| `backward(kernels, payoff)`, `transport_radius(eps, values)`, `transport_verdict(estimate, radius)` | value of a sequence of commands under reference kernels, the radius under bounded deviation, and the verdict `reuse`, `direct` or `undetermined` |
| `hoeffding_radius(n, tests, alpha=0.05, pending=0)`, `safe_horizon(net, drift, mass, cap=64)` | simultaneous radius for predeclared means; steps a gain survives under a stated drift bound |
| `MismatchMonitor(tolerance, alpha=0.05, lam=None, window=32, alarm=None)` | licence to reuse decisions: `add(mismatch)`, `upper()`, `state` in `probation`, `licensed`, `withdrawn` |

## cache: identical outputs and licensed reuse

`state_key(*parts) -> bytes` builds a canonical key from arrays, bytes, strings
and integers; shape and dtype are part of it.

`ExactMemo(capacity=65536, verify=0.0, seed=0, digest=None, same=...)`:
`evaluate(version, keys, compute) -> list`. `compute(rows)` is called at most
once per call with the positions of the distinct keys that are not stored. The
full key is stored, so two keys with the same `digest` never share an output.
With `verify`, that share of hits is recomputed; a difference empties the memo
and raises `CacheCorrupt`. A hit is the output of the same version on the same
input: decisions with and without the memo are the same.

`stats` adds up over calls: `requests` counts the keys asked for, `unique` the
distinct keys within each call (a key asked for in two calls counts twice),
`hits` and `computed` the distinct keys of a call that were found or computed,
`verified` the hits recomputed for checking, `collisions` the digest collisions
and `evictions` the entries dropped for capacity. `QuartzMemo.stats` is the same
dictionary.

`TransferReuse(monitor=None, consent=False, audit_rate=0.1, seed=0, capacity=65536, relicense="never")`:
`decide(key, tick, version, compute, lifetime) -> (decision, how)` with `how` in
`paid`, `same`, `transfer`, `audit`. Reuse across versions is a transplant, not
a memo: it is off without `consent`, needs a licence from audits on the
selected population and is withdrawn on an alarm.

## cost: phase meter

`Meter(device=None, keep=100000)`: `with meter.phase(name, rows): ...`;
`summary(deadline_ms=None)` returns per phase calls, rows, wall and CPU time,
p50, p95, p99, maximum and, with a deadline, the overruns. On a CUDA device it
synchronizes at phase boundaries and charges that to the phase `sync`. `NULL`
is a meter that does nothing. Totals cover all calls. Percentiles use the
first `keep` samples. Use `exclusive_wall_ms` and `exclusive_cpu_ms` to add
nested phases and register a deadline at construction for exact overrun counts
after truncation. Inclusive totals overlap. Measure whole runs separately. `peak_memory(device=None)` reports the high-water
resident set in bytes, or `None` on a platform without the `resource` module.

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
A manual `reset_guard(scope=...)` starts a new evidence scope. Callers must
substantiate the reset. The default stays direct. Supported stream kinds are
mixed, mux and reverse. Memoized arrays preserve rank, shape and dtype. Use
plain numeric arrays and deterministic evaluators with explicit identities.

## games and search

A game provides `actions`, `shape`, `initial()`, `legal(state) -> bool vector`,
`play(state, action) -> state`, `outcome(state)` (`None`, or +1, 0, -1 for the
player to move), `encode(state) -> float32 C x H x W` from the mover's point of
view, and `key(state) -> bytes`. States are immutable and hashable.
`MNK(rows=3, cols=3, k=3)` and `Ring(sites=8)` implement it. `solve(game)`
returns exact values by exhaustive search. `play_game(game, first, second,
state=None)` returns the result for the first player and the moves; an illegal
move raises.

An evaluator maps a state to `(prior over actions, value)`.
`NetEvaluator(game, net, version, memo=None, device="cpu", meter=NULL)` wraps a network
whose output is 1 x (actions + 1): policy logits, then one value logit. Illegal
actions get prior 0; a non-finite output is replaced by the uniform legal prior
and value 0 and counted in `fallbacks`. `Search(game, evaluator, c_puct=1.5,
clock=time.perf_counter).run(state, simulations=None, seconds=None, prior=None)
-> Result` with `action`, `visits`, `value`, `simulations`, `evaluations`. The
search counts root evaluation within a soft deadline. A running evaluator may
overrun it. A zero simulation request is invalid. When time expires before a
completed simulation, the highest legal prior wins. The search is deterministic
for a positive simulation count with deterministic evaluation; ties go to the lowest action.
`Search.player(...)` and `greedy(evaluator)` give players for `play_game`;
`TableEvaluator(prior, value, index)` reads priors and values from tables.

## quartz: client of the QUARTZ server

`QuartzServer(binary, args=("--server",), env=None, cwd=None, timeout=30.0)`
starts the server as a child process and checks that it speaks API 1.x.

| Call | Meaning |
|---|---|
| `move(game, way="direct", board=None, player=None, moves=None, fallback=False, retries=0, **control) -> dict` | the server's response plus `clipr_way`, `clipr_retries` and, after a fallback, `clipr_fallback_from`. `control` passes contract fields such as `iters`, `seed`, `budget_us` |
| `way` | `direct`: baseline search. `cpu`: production controller, no GPU evaluator. `gpu`: GPU evaluator, no neural CPU observer. `both`: evaluator and observer. A response that the server reports as another way raises `QuartzError("way_mismatch")` |
| `configure(lane, **fields)` | `configure_prod` of the server |
| `request(message) -> dict` | one JSON object in, one out |
| `identity` | name, version, API and SHA-256 of the binary |

`QuartzError(code, message)` carries the server's `error_code`.
`QuartzUnavailable` means no usable server: `no_binary`, `no_handshake`,
`api_mismatch`, `timeout`, `server_exited`, `bad_response`. After a timeout or a
malformed response the process is stopped, so a late answer cannot be read as
the answer to a later request.

`QuartzMemo(server, ..., retries=0).move(game, way, board, player, **control) ->
(move, response or None)` memoizes answers to raw-board requests under the full
request and the identity of the binary. `QuartzPlayer(server, mapping, way,
fallback, retries, memo, **control)` is a player for `play_game`; an answer that
is illegal in the CLIPR rules raises. `TicTacToe()` maps `MNK(3, 3, 3)` to the
lane `tictactoe`. The client reads the server's pipe with `select` and needs a
POSIX system. The wall budget includes retries and fallback. Hard requests
that cannot preserve the contract fail closed. Timed calls bypass the memo.
Server configuration changes invalidate prior entries. Use fixed seeds and
immutable workers. Reconfigure or verify every lookup after out-of-band changes.

## release and selfcheck

`release.describe() -> dict`: version, defaults, the support table and the
running environment. `selfcheck.run(names=None) -> list` of `{name, ok, detail,
seconds}`; `ok` is `None` for a check that cannot run here.

## Command line

```text
clipr stream [--policy direct] [--style mlp] [--kind mixed] [--seed 9200] [--steps 12] [--blocks 16]
             [--research] [--strict] [--tables]
clipr info
clipr check
clipr demo | study | locked | reuse        research commands of the 0.x releases
```
