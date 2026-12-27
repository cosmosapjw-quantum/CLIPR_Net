# Changelog

## 1.3.0rc2 (2026-12-27)

Release candidate `1.3.0rc2` (held before tag; no GitHub Release implied).
Defaults remain locked to `policies.DEFAULT='direct'`, `DEFAULT_STYLE='mlp'`,
`quartz_cpu='observe_only'`, active CPU controller `OFF`, and
`cpu_plus_gpu='OFF'`.

* Bump package version from `1.3.0rc2.dev0` to `1.3.0rc2` in `pyproject.toml`,
  `src/clipr_net/__init__.py`, `src/clipr_net/release.py`, `tests/test_cli.py`,
  `studies/games/rc_audit.py` (`EXPECTED_VERSION`), `README.md`, `docs/api.md`,
  and `ARCHITECTURE.md`.
* Update `src/clipr_net/release.py` (`NOT_SUPPORTED` and `MODULE_STATUS`) with
  honest RC2 D1 status: 22 audited claims with `recount_mismatches=0` and
  `exaggeration_violations=0`; exact reductions (`tr(Q_ca S)` GL(4) gauge
  reduction and 4th-moment counterexample), negative results keeping
  `direct`/`mlp` default, unestimated zero-exposure strata (`R5`: 22, `J2`: 16),
  underpowered/time-unmatched `Q1` CPU equal-wall results, deferred external-GPU
  slices (`B1`, `A1`, `Q1`), and live `QUARTZ_BIN` (`mcts_demo`) binary drift
  relative to the historical pilot binary (no cross-binary pooling allowed).
* Add shipped `CLIPR_TEST_INSTALLED=1`-safe `tests/test_rc2_validation.py`
  covering version/defaults, torch-free and research-free bare import,
  `quartz_cpu` `observe_only` default, exact NumPy float64 quadratic/GL(4)
  reduction and 4th-moment counterexample checks, and checkout-only D1
  `findings.json` summary assertions.
* **Tag / GitHub Release hold:** `1.3.0rc2` remains held before tagging pending
  deferred CUDA/GPU runs, independent restore verification, and final review.

## 1.3.0rc1 (2026-12-26)

Release candidate consolidating game observation contracts, self-play/equal-wall
evaluation, CLIPR GPU/CPU QUARTZ adapters, matched 2x2 device factorial, and
integrated RC audit (`G01`–`G07`). `policies.DEFAULT` remains `direct` and
`DEFAULT_STYLE` remains `mlp`; active CPU controller and `cpu_plus_gpu` stay
OFF by default; all `v1.0.x`, `v1.1.0rc1`, and `v1.2.0rc1` interfaces remain
backwards compatible.

* Bump package version from `1.3.0.dev0` to `1.3.0rc1` in `pyproject.toml`,
  `src/clipr_net/__init__.py`, and `tests/test_cli.py` (with `known_nodes`
  extended to `G01`–`G07` and `MODULE_STATUS` count pinned at `28`).
* `G01`: add research-only lazy-imported `src/clipr_net/game_contract.py`
  (`import clipr_net` remains torch-free) registering two distinct formal
  contracts — `SingleReadoutContract` (single delayed bit, logged propensity,
  no unread outcomes) and `SelfPlayContract` (policy/value trajectory,
  terminal/delayed outcome, legal mask) — with strict 7-identifier
  `GameMemoKey` partitioning `(state_key, path_key, rng_key, rule_id,
  weights_sha256, generation, evaluator_id)`, fail-closed
  `PartitionedGameCache`, `SiblingBranchGuard`, `GuardedGameEvaluator` (with
  pure-evaluator fallback when exact memo is disabled), `tests/test_game_contract.py`,
  and deterministic `production/evidence/G01/game_contract.json`.
* `G02`: add `studies/games/az_general.py` and `tests/test_az_general.py`
  (12,002-param `GeneralAZNet`, `2,568` replayed games in
  `production/evidence/G02/games.xz`, `arena.json`, `selfplay_lock.json`).
  Fixed `sims=32` beats `uniform_puct` on all 5 games, lags `heuristic_ab` on
  MNK, and loses/ties equal-wall-time baselines once training cost (`13.76 s`
  CPU, `36.75 s` CUDA) is included; held-out MNK value miscalibration disclosed
  and `3x3` minimax kept strictly `diagnostic_only`.
* `G03`: add research-only lazy-torch `src/clipr_net/quartz_gpu.py`
  (`CliprQuartzPatternNet`, canonical `CLPRW01`, `QZ173` `bin_io_fast_unix`
  worker with live forward-hook telemetry, optional `fast_unchecked` mode, and
  `7/7` fault checks; `production/evidence/G03/{weights,gpu_trace}.json`).
  Never loads external QUARTZ Gen2 checkpoints.
* `G04`: add research-only lazy-torch `src/clipr_net/quartz_cpu.py`
  (`CLPRCPU01`, `387` params trained strictly on past released QUARTZ
  telemetry; `production/evidence/G04/{controller,cpu_trace}.json`). Active
  path-dependence audit detected contamination (`3/12` flips), locking
  `effective_default_mode=observe_only` with fail-safe overrun/NaN bypass.
* `G05`: run matched 2x2 factorial (`direct`, `cpu_only`, `gpu_only`,
  `cpu_plus_gpu`) plus separate external `quartz_gen2_ref`
  (`is_clipr_model=false`) in `studies/games/quartz_2x2.py`
  (`production/evidence/G05/{four_way.csv,parity.json}`). All paired 95% CIs
  cross `0`; `direct` vs `quartz_prod` confound disclosed explicitly; active
  CPU controller and `cpu_plus_gpu` remain OFF by default.
* `G06`: run independent integrated RC audit in `studies/games/rc_audit.py`
  (`production/evidence/G06/{audit.json,rollback.log}`): `34` nodes / `161`
  evidence entries recounted with `0` mismatches, `0` false capability claims,
  `0` hygiene hits, 20-episode soak, real `SIGTERM` mid-WAL exact resume, `6/6`
  wheel progression including rollback to `v1.0.0`, cost break-even table, and
  graceful missing-engine/CPU fallback checks.
* `G07`:
  * Update `src/clipr_net/release.py` (`1.3.0rc1`, honest `G01`–`G07` citations
    across `RESEARCH` and `MODULE_STATUS`, and `G02`/`G05`/`G06` limits in
    `NOT_SUPPORTED`), `README.md`, `docs/api.md`, `ARCHITECTURE.md`, and
    `production/README.md`.
  * Update `studies/games/rc_audit.py` line 59 `EXPECTED_VERSION` to
    `1.3.0rc1` for live RC audit tests (leaving `production/nodes/G06.json`
    and `production/evidence/G06/*` untouched).
  * Record `production/release-1.3.0.json` (`status='held_before_tag'`) and
    `production/nodes/G07.json` (`status='blocked'`,
    `verdict_class='IMPLEMENTATION_VERIFIED'`), with `packages/v1.3.0rc1` built
    reproducibly from Commit A in Commit B.
* **Tag / GitHub Release hold:** public `v1.3.0rc1` / `v1.3.0` tag and GitHub
  Release are held before tagging pending publication approval and second-host
  backup restore verification.

## 1.2.0rc1 (2026-12-26)

Release candidate consolidating representation-sufficiency and architecture
studies (`A01`–`A06`). `policies.DEFAULT` remains `direct` and `DEFAULT_STYLE`
remains `mlp`; all `v1.0.x` and `v1.1.0rc1` interfaces remain backwards
compatible. Research-only modules `capsule`, `alin`, `joint`, and `reentry`
remain lazy-imported or gated and are not promoted over `direct`/`mlp`.

* Bump package version from `1.2.0.dev0` to `1.2.0rc1` in `pyproject.toml`,
  `src/clipr_net/__init__.py`, `tests/test_cli.py`, `README.md`, and
  `docs/api.md`.
* `A01`: add research-only `studies/arch/witness.py`,
  `tests/test_arch_sufficiency.py`, and deterministic
  `production/evidence/A01/witness.json` providing exhaustive exact-enumeration
  `Fraction` witnesses (cross-checked in NumPy and against
  `clipr_net.decision.recover`/`action`) of both insufficient summary-statistic
  pairs under role exchange (positive exact Bayes regret lower bound strictly
  scoped to the declared summary statistics — no universal lower bound over all
  GNNs or MLPs) and sufficient relational-statistic controls (exact Bayes
  regret lower bound `0`).
* `A02`: add lazy-imported research-only `src/clipr_net/capsule.py`
  (`CapsuleConceptualField`, `MeanDecoderControl`), `studies/arch/binding.py`,
  `tests/test_binding.py`, and 2x byte-identical
  `production/evidence/A02/intervention.json` (`float64` permutation symmetry
  `<=3.01e-14`, `O(R)` role rotation `<=2.80e-14`, `0.0` forward/autograd
  held-out leak). Beats equal-parameter/MAC mean controls on Regime A
  (`0.9359`/`0.6144 R^2`) and Regime B mux (`0.8234`), loses to `mean_hr` on
  Regime C mean-sufficient (`0.6219` vs `0.9266`).
* `A03`: add lazy-imported research-only `src/clipr_net/alin.py` decoupling
  `G_latent(x)` and `G_comp` (`fixed_chain`, `fixed_resnet`, `randwire_ws`,
  `randwire_dag`) with hook-verified sparse kernel execution
  (`dense_mask_bypass=False` across all 183 rows of
  `production/evidence/A03/ablation.csv` and `graph_trace.json`). Fixed graphs
  suffice on local/static tasks; dense uniform (`0.9609`) beats hard top-2
  (`0.8151`) on `cond_2hop_dynamic`; `randwire_ws` shows no gain over
  `fixed_chain`.
* `A04`: add `studies/arch/operators.py`, `tests/test_operators.py`, and 2x
  byte-identical `production/evidence/A04/{operator_io.json,role_reversal.csv}`
  auditing SFL, CRS, LC, and HR. Legacy `held_out` proved exact affine
  leave-one-out mean (`demoted_static`); role-field barrier gives exact `0.0`
  leak; content-role binding (`rf_binding`) and HR reconstruction (`rf_hr`,
  recon-only) survive while single-operator SFL/CRS/LC/ALIN show `<=0.02` gain
  (`demoted_no_gain`).
* `A05`: lock protocol and disjoint `2205xxxx` seeds in
  `production/evidence/A05/architecture_lock.json` and run 420-row CPU +
  deterministic CUDA `EventMeter` frontier benchmarks
  (`production/evidence/A05/frontier.csv`). On `role_transport`, `rf_reduced`
  (`0.909`/`0.99 R^2`, `888` params, `5,220` MACs) strictly Pareto-dominates
  `rf_full` (`0.850`/`0.98 R^2`, `1,940` params, `10,708` MACs). Honest
  negative regimes: `cnn_matched` wins `order_dependent` (`0.806` vs
  `0.484`–`0.516`) and `direct` wins `stat_sufficient` (`0.977` vs `0.932`–`0.976`
  at `152 ms` vs `1,403`–`3,057 ms` CPU retraining).
* `A06`:
  * Add `tests/test_arch_api.py` (CPU + CUDA-gated) verifying `state_dict`
    round-trips (`weights_only=True`), batch sizes `(1, 7, 32)`, FP32/FP64/AMP
    precision contracts, CPU/CUDA device transitions, v1.0/v1.1 backwards
    compatibility (`CliprBoard`, `RelationalBoard`, `joint`, `reentry`), and
    lazy-import hygiene.
  * Update `src/clipr_net/release.py` with `MODULE_STATUS` (per-module
    `stability` and honest `evidence_level` across all 25 modules), `capsule`
    and `alin` entries under `RESEARCH`, and AMP/scope caveats in
    `NOT_SUPPORTED`; update `docs/api.md`, `README.md`, and
    `production/README.md`.
  * Record `production/release-1.2.0.json` (`status='held_before_tag'`) and
    `production/nodes/A06.json` (`status='blocked'`,
    `verdict_class='IMPLEMENTATION_VERIFIED'`), with `packages/v1.2.0rc1` built
    reproducibly from Commit A in Commit B.
* **Tag / GitHub Release hold:** public `v1.2.0rc1` / `v1.2.0` tag and GitHub
  Release are held before tagging pending publication approval and second-host
  backup restore verification.

## 1.1.0rc1 (2026-12-26)

Release candidate consolidating joint weak-term discovery work (`J01`–`J08`).
The default policy remains `direct`/`mlp` and all existing `v1.0.x` stable
interfaces remain unchanged; `joint` and `reentry` extensions stay
research-only, and experimental stream policies remain gated by `research=True`.

* Bump package version from `1.1.0.dev0` to `1.1.0rc1` in `pyproject.toml`,
  `src/clipr_net/__init__.py`, `tests/test_cli.py`, `README.md`, and
  `docs/api.md`.
* Document research-only `joint` and `reentry` APIs in `docs/api.md` and
  `src/clipr_net/release.py` (`tests/test_cli.py` record whitelist updated for
  `R01`–`R06` and `J01`–`J08`).
* `J01` (`1.1.0.dev0`): add research-only `src/clipr_net/joint.py` defining
  strict `TwoArmProbeDTO(tick, context_bits, chosen_arm, propensity)`,
  `TwoArmReleaseDTO(tick, reward_bit)` released in issue order,
  `(scope, generation, tick)` propensity commitment hashing, fail-closed
  validators, pure-Python exact-binomial MEI design helpers (public whitelist
  only), resource-limit guards (`256 MiB`, 3rd-order `d<=64`, 2nd-order
  `d<=128`, `120 s`), `studies/joint/generators.py` (9 generator families,
  matched controls `P1`–`P5`, `RC-0`–`RC-4` leak audit), disjoint `C0`–`C6`
  seed protocol (`production/evidence/J01/protocol.json`), and
  `tests/test_joint_generators.py`.
* `J02`: add D3 rank-sum/energy screening, post-stratification, signed/Count-Sketch
  streaming (`d<=128` order-2, `d<=64` order-3), minimax budget allocation,
  and equal-compute proposer interface (`production/evidence/J02/{support.csv,scaling.json}`).
* `J03`: add pre-readout frozen score/propensity commitments, strict `pi=0.5`
  positivity rejection, IPW/SN-IPW, chronological prefix-only prequential
  cross-prediction, paired R1+R2 Bayes value, 8-state issue-order
  `DelayedFeedbackLedger`, `NoFeedbackTwinEnv`, and `R=40,000` null coverage
  (`production/evidence/J03/{action_log.json,null_coverage.json}`).
* `J04`: add backwards-compatible research-only `reentry.py` extensions
  (`PipeAlphaBudget`, `ELondTracker`, `PersistentErrorBudget` with atomic
  hash-chained WAL and F1–F7 fault guards, `LeaseStateMachine`, exact
  `149`/`150` clean-audit boundary) and 3-regime simulation
  (`production/evidence/J04/{lease.csv,transitions.json}`).
* `J05`: add 15-arm, 19-phase benchmark separating `cpu_ms`, `gpu_event_ms`,
  and `wall_ms` ledgers, A6 vs A7 distinctness checks, and CUDA `EventMeter`
  calibration (`production/evidence/J05/{budget.csv,trace.json,calibration.json}`).
* `J06`: run balanced 12-seed PyTorch pilot (`bundle_m=1` recorded; `pi=0.50`
  locked), exact Holm noncentral-t power analysis (`delta_min=0.6025 pp`,
  `design_status="underpowered_exploratory"`, `promotion_allowed=false`), and
  lock confirmation protocol plus unopened 160-slot J07 seed pool
  (`production/evidence/J06/{pilot.json,power.json,lock.json}`).
* `J07`: execute the locked J06 protocol on all 160 unopened confirmation seeds
  (`4,560` runs, `0` fallbacks, `0` ordinary paid calls while withdrawn;
  `production/evidence/J07/{raw.xz,contrasts.json}`). Independently recounted
  (`9,774` checks, `0` failures; copied to
  `production/evidence/J08/independent_recount.json`): `NEGATIVE_RESULT` —
  `joint_discovery_reentry` beat `best_unary` (`+1.7101 pp`, `p_holm=0.0`,
  clears MEI `0.6025 pp`), but lost to `direct_reinvest_steps` (`-1.1309 pp`,
  `p_holm=1.0`) and `cheap_proxy` (`-1.6763 pp`, `p_holm=1.0`); CPU `mux`
  safety NI `PASS` (`-0.1744 pp`, `lb95_1s=-0.2393 > -0.25`, `n=43`), CUDA
  `mux` safety `FAIL` (`-0.1528 pp`, `lb95_1s=-0.3192`, `n=11`);
  equal-compute gate `11/15` (`canceled_cost_curve_only`); `direct`/`mlp`
  default retained (`promote_default=false`).
* `J08`: record release-candidate gate status in `production/release-1.1.0.json`
  and `production/nodes/J08.json`, with `packages/v1.1.0rc1` built reproducibly
  from Commit A in Commit B.
* **Tag / GitHub Release hold:** public `v1.1.0` tag and GitHub Release are
  held before tagging pending publication approval and second-host backup
  restore verification.

## 1.0.1 (2026-12-25)

Corrective release finalizing `1.0.1rc2` (consolidating R01–R05). No
functional or API changes relative to `1.0.1rc2`; the default policy stays
`direct`/`mlp`.

* Bump package version from `1.0.1rc2` to `1.0.1` in `pyproject.toml`,
  `src/clipr_net/__init__.py`, `tests/test_cli.py`, `README.md`, and
  `docs/api.md`.
* Record release-candidate gate status in `production/release-1.0.1.json` and
  `production/nodes/R06.json`, with `packages/v1.0.1` built reproducibly from
  Commit A in Commit B.
* **Tag / GitHub Release hold:** all workstation, API-compatibility,
  frozen-evidence, and package checks passed; creation of the public `v1.0.1`
  annotated tag and GitHub Release is held before tagging pending second-host
  backup restore verification.

## 1.0.1rc2 (2026-12-25)

Corrective release candidate consolidating R02, R03, R04, and R05. Package
version is bumped to `1.0.1rc2`; the default policy stays `direct`/`mlp`.

Release preparation, errata, metadata, and CUDA test suite (R05).

* Bump package version to `1.0.1rc2` in `pyproject.toml`,
  `src/clipr_net/__init__.py`, `docs/api.md`, `README.md`, and
  `tests/test_cli.py`; add `reentry` to `clipr_net.__init__` module list.
* Apply remaining public errata E1–E6 (E8 was applied in R03; E7 gaps in the
  frozen `production/verification_1.0.1rc1.json` are documented under
  `rc1_record_gaps` in `production/verification_1.0.1rc2.json`):
  * `docs/release_1.0.0_ko.md` (E1): clarify `12` vs `36` updates per fit
    (`15` fits, `180` vs `540` updates per stream) on the fixed design.
  * `docs/corrections_ko.md` (E2): add design, neural-style breakdown, and
    mean-ratio definitions for `95`/`52` flagged-block calls (`mlp` 61/33,
    `full` 34/19, all `mux`), `12`/`36` updates per fit, and `21.44–41.78%`
    / `82.34–98.81%` fresh-relative call ratios.
  * `README.md` (E3, E4): fix double-rounded upper interval bound
    `0.007 -> 0.006` (`results/clock.csv` mixed 280 ms paired 95% interval
    `[-0.737125, 0.006483]`) and remove unrecorded Ryzen 9 5900X host-pinning
    claim.
  * `docs/api.md` (E5): update header to `Release 1.0.1rc2.` (with `Meter`
    signature and `configure_prod` detach/sticky/echo semantics verified).
  * `studies/production/README.md` (E6): qualify `95`/`52` flagged-block calls
    as the capped P6 design, all on `mux`.
* Update `src/clipr_net/release.py` (`D8a-06`, `D8a-07`): qualify CUDA
  determinism requirements (`torch.use_deterministic_algorithms(True)` and
  `CUBLAS_WORKSPACE_CONFIG=:4096:8`) in `NOT_SUPPORTED`, and extend
  `describe()["environment"]` with GPU/PCI/VRAM/SM/driver/CUDA/cuDNN/precision/
  determinism/`load_average` fields (returning `null` for unavailable CUDA
  hardware fields and never reading legacy `cudnn.allow_tf32` to avoid the
  PyTorch 2.11 mixed-API `RuntimeError`).
* Add `tests/conftest.py` import guard (unless `CLIPR_TEST_INSTALLED=1`,
  prepends `<repo_root>/src` to `sys.path` and `PYTHONPATH`, asserts
  `clipr_net.__file__` resolves inside `<repo_root>/src`, checks
  `pyproject.toml` version equality, and prints the loaded copy in the pytest
  report header).
* Add CUDA-gated `tests/test_cuda.py` covering R03-exec, R03-cost, R03-quartz
  (including real-binary `p15` reserve window when `QUARTZ_BIN` is set), R04
  `TransferReuse` cross-device monitor preservation, `certified` + `sfl_loss`
  CUDA determinism, and `release.describe()` CUDA/precision metadata.
* Update `tools/rollback_drill.sh` to roll back against `1.0.0` (checking
  `reentry` removal, legacy `reuse` parity, and `stream` round-trip equality).
* Record public-safe `device-record.json`, recount summary, and CPU
  `search_check` summary in `production/evidence/R05/`, alongside
  `production/verification_1.0.1rc2.json` and `production/nodes/R05.json`.

Observation boundary and delayed-ledger hardening (R02).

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

Row alignment, execution, QUARTZ, search, and cost hardening (R03, including
GPU-G0 D8a/D8b/D8c fixes).

* **Execution, board, gate, cache, decision, and reuse (R03-exec: `b30a114`,
  `d7a67a9`):**
  * Isolate non-finite relational-branch fallback rows per row and count
    distinct fallback rows once across retries (`D3-01`, `D3-09`); prevent
    `details["base"]` from aliasing output logits (`D3-07`); apply selector
    validation and reject 2-D indices on non-relational models (`D3-08`).
  * Validate input device and dtype against the first module parameter in
    `RelationalBoard.check` (`ContractError`, `D8a-12`) and qualify CUDA
    gradient identity in `board.__doc__` as requiring
    `torch.use_deterministic_algorithms(True)` (`D8a-05`).
  * Wrap `model.squash` in `_Squash(torch.autograd.Function)` with unit-scaled
    backward math to eliminate float32 overflow / `0 * inf` NaN gradients at
    large finite norms up to `1e19`.
  * Validate `gate.backward` support lengths, row stochasticity
    (`_ROW_SUM_TOL = 1e-12`), and finiteness (`ContractError`, `D3-02`); reject
    NaN/overflow gate edge inputs and NaN/infinite `decision.radius` `n`
    (`D3-11`); document `decision.recover` preconditions (`D3-05`) and the
    `float64` tie rule in `decision.action` (`D8a-09`).
  * Make `cache._same` NaN-aware and cross-device safe (`False` instead of
    `RuntimeError`, `D3-04`, `D8a-03`); wrap unsupported `state_key` inputs as
    `ContractError` (`D3-06`); add optional `device`/`dtype`/`precision`
    binding and slot separation to `ExactMemo` (`D8a-04`, `cache.py` part;
    `search.py` forwarding deferred to R05) and document version identity and
    `drop()` (`D3-10`); defer `TransferReuse.decide` state mutations until
    after `compute` and `_same` succeed (`D8a-03`).
  * Require non-decreasing ticks and atomic rollback in `Bank.apply` (`D2-06`).
* **QUARTZ client, search, and games (R03-quartz: `def07a8`):**
  * Pin `QuartzServer.identity` to the SHA-256 of the launched binary, resolve
    relative/bare paths against caller cwd, fail unreadable (`0o111`) binaries
    pre-spawn with `no_binary`, stop on swap during start with
    `binary_changed`, and validate `timeout` in `(0, threading.TIMEOUT_MAX]`
    before spawn (`D4-01`, `D4-07`).
  * Reject extra framing lines (`bad_response`, `no_handshake`, `D4-05`), keep
    `retries` strictly on `QuartzMemo` (`D4-03`), reject unlabelled
    `observed_way` responses (`way_mismatch`, `D4-09`), enforce strict integer
    actions in `play_game` refusing 0-d arrays and tensor scalars (`D4-06`), and
    validate finite real `Search`/`c_puct`/`seconds`/prior/value/`moves`/budget
    arguments atomically (`D4-07`).
  * Add `TRANSPORT_SLACK_NS = 5_000_000` so timed `QuartzServer.move` outer
    deadlines cover the full `budget_us` plus 5 ms IPC/scheduling slack without
    subtracting or double-adding `budget_reserve_us` (`D8b-01`).
  * Default `NetEvaluator(..., device=None)` to the network's first parameter
    device (or `"cpu"` when parameterless, `D8a-12`) and document the 78.25 ms
    worker stall grace (`D8b-02`), `configure_prod` detach/sticky/echo semantics
    (`D8b-03`), `observed_way` cache-hit attestation (`D8b-05`), `QuartzMemo`
    out-of-band swap `verify=0/1` behavior (`D8b-07`, `D4-12`), and
    `NetEvaluator` `version` trust (`D4-11`).
* **Cost metering, clocks, and registration (R03-cost: `b18d9e6`, `165dc38`):**
  * Reject invalid `rows`, `deadline_ms`, `percentile` `q`, `validate_streams`
    metadata/records, `locked.run_trial`/`reuse.trial` arguments, and
    `studies/production/run.py` CLI bounds (`D5-01`, `D5-05`, `D5-06`, `D5-08`),
    and document `Meter` LIFO/single-use and `boundary` sync-in-wall rules
    (`D5-02`, `D5-07`).
  * Validate device names strictly and eagerly in `Meter`, `peak_memory`,
    `EventMeter`, and `calibrate_overhead` (`D8a-02`, `D8c-05`).
  * Add stream-scoped `EventMeter` (top-level-only `entry_sync`, CUDA Events,
    separate `cpu_submit_ms`/`cpu_sync_ms`, distinct `wall_over`/`gpu_over`,
    and per-phase `reset_peak`) and `calibrate_overhead` (`D8a-01`, `D8c-01`,
    `D8c-02`, `D8c-03`, `D8c-06`, `D8c-07`). Exclude `entry_sync` from
    `EventMeter.equal_compute_totals()["total_excl_wall_ms"]` so measured phase
    totals telescope to top-level `wall_ms`.
  * Upgrade `studies/production/cost.py` to `schema_version = 2` with
    `overhead_calibration`, pinned H2D/D2H `copy` mode, sync-free `memo`
    `lookup_only`, retained `entry_sync` rows, and per-phase
    `cuda_peak_delta_bytes` (`D8c-04`, `D8c-07`, `D8c-08`, `D8c-09`), and split
    `"network"` from `"d2h"` in `NetEvaluator` (`D8c-09`).
  * Enable deterministic CUDA refits (`torch.use_deterministic_algorithms(True)`,
    `CUBLAS_WORKSPACE_CONFIG=:4096:8`) in `studies/production/search_check.py`
    (`D8a-06`, `search_check.py` part; `release.py` deferred to R05) and verify
    server-reported `evaluator_sha256`, `observer_sha256`, and `weights_digest`
    on every move reply in `studies/production/quartz_check.py` (`D8b-04`).
* See `docs/corrections_ko.md` for R03 errata (including `D3-02` / E8 and
  `D5-03` frozen-record declaration) and `production/nodes/R03.json` for
  verification evidence.

Withdrawal and re-entry hardening (R04: `f025ff4`). Package version stays
`1.0.1rc1` and the default policy stays `direct`/`mlp` until the `1.0.1rc2`
rebuild (R05).

* Compute the default `MismatchMonitor` alarm (`alarm=None`) exactly with
  integer upper-tail arithmetic (`D3-03`): require a non-`bool` integer
  `window` converted to Python `int` before arithmetic; keep `Fraction`
  arguments exact and read other numbers as their shortest round-trip decimal
  via `Fraction(repr(float(x)))`; re-check `(0, 1)` after conversion; require
  `w * q.bit_length() <= 131072` and reduced `alpha` denominator bit length
  `<= 131072`, otherwise raise `ContractError("alarm must be given explicitly
  ...")` (deliberate narrowing; explicit `alarm` remains unrestricted). This
  eliminates `OverflowError` and off-by-one/late/early float alarms while
  keeping defaults `(0.10, 0.05, 32) -> alarm 7` and the clean-audit licence
  bound (`149` `probation`, `150` `licensed`).
* Make `Policy._guard` contrast updates atomic (`D6-02`): compute `advantage`
  and `boundary(cumulative, x.shape[1])` before mutating `self.total` or
  `self.mass`, translate `ValueError` (including `ContractError`) into
  `ContractError("guard probe block: ...")`, and commit running totals on
  withdrawal or only after `self.bank.apply(...)` succeeds. Successful calls
  keep identical floating-point operations and order.
* Close every complete `GuardReentry.finish()` epoch once (`D6-03`): add
  `next_scope` and `refused` result keys (default `None`); on a complete
  positive epoch choose the first unused scope in `audit-{epoch}-{start}[.k]`;
  catch `ContractError` from `reset_guard`, recording `reset=False` and
  `refused=str(exc)` without re-raising. Incomplete epochs still raise
  `ContractError` and remain open until completed or aborted.
* Add deterministic evidence generator `tests/test_r04_audit_epochs.py`
  (`clipr-net/r04-audit-epochs/1`, `--write`/`--check`), committed evidence
  `production/evidence/R04/audit_epochs.json` (`13/13` criteria `PASS`,
  SHA-256 `4b79cdd13a97427979d78d7403834f0b698d156aa2ec32e0c6e4b26f4a4aa64c`),
  and `tests/test_r04_repair.py` (29 regression tests; `tests/test_reentry.py`
  stays unchanged as the `1.0.1rc1` baseline).
* **Scope clarification (`D6-08` / RQ1):** The `1.0.1rc1` note "Stop paid work
  on withdrawal" applies to `guard` (with `GuardReentry` audits metered in
  their own counters). `licensed` retains its registered v1.0.0 behavior: when
  its transfer licence is withdrawn, live cross-version entries are blocked
  and each request runs fresh paid reconstruction via `compute()`.
* See `docs/corrections_ko.md` for R04 errata, the `D3-03` narrowing scope,
  the `GuardReentry` epoch table, and RQ1; verification evidence is recorded
  in `production/nodes/R04.json`.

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
