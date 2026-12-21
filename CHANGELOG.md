# Changelog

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
