# Changelog

## Unreleased (1.0.1rc2 candidate)

Observation boundary and delayed-ledger hardening (R02). Package version stays
`1.0.1rc1` and the default policy stays `direct`/`mlp` until the `1.0.1rc2`
rebuild (R05).

* `leak_check` reruns each checkpoint twice on the same perturbation set: the
  existing fixed endpoint flip and an independent random redraw (also
  perturbing future legal sets), catching invariant future dependencies such
  as parity of `+1` entries or `|sum|` (D1-01).
* Refuse populations that are empty, non-`str`, or contain `U+001F` in
  `check_choice`, and non-`str` or `U+001F` populations in
  `StreamLog.decision_hash` (`ContractError`), keeping valid decision hashes
  unchanged (D1-03).
* `BlockTableController` validates learner output at the block boundary (shape
  `(64,)`, integer dtype excluding bool, entries in `0..4`, else
  `ContractError`) and stores a private `int64` copy to prevent post-return
  mutation aliasing (D1-05).
* Raise `ContractError` for bool flags (`StreamContract.actions`,
  `StreamContract.delay`, `run_stream.ticks`, `stream.learner.steps`,
  `stream.run.blocks`), non-integer/bool or out-of-range `sixbit` `seed` (`>= 0`)
  and `blocks` (`>= 1`), non-0-d or invalid `read` outcomes, and oversized
  stream seeds above `MAX_SEED = 18446744073709551` (D1-06).
* Require nonempty `str` for `Ledger.issue(population=...)` and `str` for
  `model` without `str()` coercion (D1-10).
* Cap ledger integers (`tick`, `delay`, `action`, receipt `generation`/`issue`,
  `lifetime`, `capacity`) below `2**63` (`ContractError`) and serialize records
  before any state change so caller errors raise `ContractError` without
  marking the writer failed (D2-01).
* Use unbuffered binary journal handles (`buffering=0`) with single checked
  writes (`OSError("short journal write")`) so failed or closed handles and
  garbage collection never write over a recovered journal (D2-03).
* Require finite float64 inverse propensity (`math.isfinite(1.0 / float(p))`) in
  `check_choice` (refusing subnormal propensities such as `1e-310` and `5e-324`),
  and invoke `on_release(fb)` before `controller.observe(fb)` in `run_stream`
  (D2-05).
* **Breaking exception change:** `Ledger.check()` replaces `assert` with
  explicit invariant checks that also run under `python -O`, raising
  `LedgerCorrupt` instead of `AssertionError`; `Ledger.recover` checks state
  before truncating a torn tail (D2-07).
* Whitelist journal ops in `Ledger.recover` and `Ledger._apply` (`issue`,
  `resolve`, `cancel`, `sweep`, `reset`, `snapshot`) and convert any parse,
  verification, or replay exception into `LedgerCorrupt` without modifying the
  journal (D2-08).
* `Ledger.compact()` resolves symlinks to their target path, preserves
  permission bits, replaces the target atomically, and reopens the link path
  unbuffered (D2-09).
* Refuse bool, float, `np.bool_`, `Decimal`, and array values for `bit` in
  `Ledger.resolve` (`ContractError`, accepting non-bool `Integral` `0` or `1`)
  and refuse bool `lifetime`/`capacity` in `Ledger` (D2-10).
* Validate `Ledger` constructor arguments before opening the journal file, and
  remove only the file that constructor created if header write or fsync fails
  (pre-existing paths still raise `FileExistsError` untouched) (D2-11).
* End a `TapeEnvironment` when `run_stream` returns or raises after at least one
  read (`context`, `read`, and a new `run_stream`, including 0 ticks, then raise
  `ContractError` with read count unchanged); a stream ending or failing before
  its first read leaves it unread and reusable (F1).
* See `docs/corrections_ko.md` for R02 errata, documentation decisions, and
  deferred items; verification evidence is recorded in
  `production/evidence/R02/replay.json`.

## 1.0.1rc1 (unreleased)

* Repair stream isolation, journal failures, dense reconstruction loss and near-tie behavior.
* Isolate memo entries, account for configuration changes, enforce legal search and shared request budgets.
* Preserve full timing totals and correct study provenance, timing, counting and release text.
* Stop paid work on withdrawal. Add opt-in randomized audit epochs and an isolated research screen.
* See `docs/corrections_ko.md` for assumptions and regression commands.

## 1.0.0 (2026-12-21)

First production release. It adds a tested interface around the research code
of 0.3.0 and fixes the defaults by a registered comparison. The research code
itself is unchanged: every archived record still replays.

### Default behaviour

* The production entry points, `clipr stream` and `clipr_net.stream.run`, use
  the direct table of the multilayer perceptron. The registered comparison
  (seeds 9001 to 9128) did not show the selective gate ahead of the strongest
  simple control on the primary task and showed it behind the direct table on
  the second task. See `studies/production/README.md`.
* Every other stream policy and network style is a research feature. It runs
  only with `research=True` (`--research`).

### Added

* `clipr_net.contract`: tick stream with an enforced information boundary,
  `run_stream`, and `leak_check`, a counterfactual test that a controller reads
  nothing it was not given.
* `clipr_net.sixbit`: the archived simulator on that tick interface.
* `clipr_net.ledger`: exactly-once feedback ledger with expiry, cancellation,
  reset generations, a hash-chained journal and crash recovery.
* `clipr_net.board`: `RelationalBoard`, a board model with a direct path and a
  relational branch that can be skipped per row, with one switch per component
  and certified selection that keeps every decision of the dense pass.
* `clipr_net.gate`: decision-value arithmetic as exact functions (regret before
  a gate, value of information, order of commands, priced signals, simultaneous
  radius), and `MismatchMonitor` for licensed reuse.
* `clipr_net.cache`: `ExactMemo` for identical outputs and `TransferReuse` for
  decisions carried across model versions under an audit licence.
* `clipr_net.cost`: phase meter for selective execution.
* `clipr_net.policies`, `clipr_net.stream`: block policies and the stream
  runner with the release default and a safe path. A failing policy leaves the
  direct table; a failing fit leaves the default action; both are recorded.
* `clipr_net.games`, `clipr_net.search`: game interface, tic-tac-toe family,
  the ring game and a deterministic PUCT search with memoized evaluation.
* `clipr_net.quartz`: client of the QUARTZ server (API 1.x) with four declared
  ways of asking, bounded retries and a declared fallback to the direct search.
* `clipr_net.release`, `clipr_net.selfcheck`; commands `clipr stream`,
  `clipr info` and `clipr check`.
* `production/nodes`: one machine-readable record per development node with
  inputs, commands, versions, seeds, hashes and results.
* `studies/production`: cost measurements, the registered comparison with its
  protocol and raw records, the search study and the QUARTZ check, and in
  `studies/production/audit` an independent recomputation of the release's
  numbers from the raw records.
* `examples/`: four short programs that check themselves. `docs/api.md`,
  `docs/migration.md` and `docs/release_1.0.0.md` with a Korean summary.

### Unchanged

* `clipr demo`, `clipr study`, `clipr locked`, `clipr reuse` and the modules
  `decision`, `world`, `experiment`, `locked`, `reuse`, `model`. No line of
  these modules changed, and the six names exported by `clipr_net` are the same.

### Not included

* No package was published to a package registry.
* No claim of playing strength, and no claim that selective recovery improves
  a learner in general. The release documents state the negative results.

## 0.3.0

Research release: pre-dispatch checks, retention of paid answers and
compute-budget experiments. See `docs/reuse_ko.md`.

## 0.2.0, 0.1.0

Research releases. See `docs/locked_ko.md` and `docs/results_ko.md`.
