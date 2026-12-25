# Architecture — CLIPR-Net

Snapshot at commit `98b1b38` (package version `1.0.1rc1`, untagged corrective candidate based on `v1.0.0`).
Grounded in repository tree, module docstrings, imports, and `docs/api.md`.

## System Architecture

### Module Structure

```mermaid
%%{init: {'theme': 'neutral'}}%%
graph TD
  subgraph L0["Primitives (no internal deps)"]
    decision["decision"]
    contract["contract (R02)"]
    cost["cost"]
    model["model"]
  end
  subgraph L1["Boundary & Execution"]
    world["world"]
    ledger["ledger (R02)"]
    sixbit["sixbit (R02)"]
    board["board"]
    gate["gate"]
    cache["cache"]
    games["games"]
  end
  subgraph L2["Control, Reuse & Adapters"]
    locked["locked"]
    reuse["reuse"]
    policies["policies"]
    reentry["reentry"]
    search["search"]
    quartz["quartz"]
    experiment["experiment"]
  end
  subgraph L3["Entrypoints & Checks"]
    stream["stream (R02)"]
    release["release"]
    selfcheck["selfcheck"]
    cli["cli"]
    init["__init__"]
  end

  init --> decision
  world --> decision
  ledger --> contract
  sixbit --> contract
  sixbit --> decision
  sixbit --> world
  board --> contract
  board --> cost
  board --> model
  gate --> contract
  cache --> contract
  games --> contract
  locked --> decision
  locked --> model
  locked --> world
  reuse --> decision
  reuse --> locked
  reuse --> world
  policies --> cache
  policies --> contract
  policies --> decision
  policies --> gate
  policies --> locked
  policies --> reuse
  reentry --> contract
  reentry --> decision
  search --> cache
  search --> contract
  search --> cost
  quartz --> cache
  quartz --> contract
  quartz --> games
  experiment --> decision
  experiment --> world
  stream --> contract
  stream --> decision
  stream --> locked
  stream --> policies
  stream --> sixbit
  stream --> world
  release --> policies
  cli --> stream
  cli --> release
  cli --> selfcheck
  selfcheck --> board
  selfcheck --> cache
  selfcheck --> ledger
  selfcheck --> quartz
  selfcheck --> search

  style contract fill:#1e90ff,stroke:#1565c0,color:#fff
  style ledger fill:#1e90ff,stroke:#1565c0,color:#fff
  style sixbit fill:#1e90ff,stroke:#1565c0,color:#fff
  style stream fill:#1e90ff,stroke:#1565c0,color:#fff
```

Blue nodes were modified in the R02 commits (`2700396`, and `contract.py` again at `98b1b38`). Additional `cli` edges (`contract`, `experiment`, `locked`, `policies`, `reuse`) and `selfcheck` edges (`contract`, `decision.estimate`, `games`, `policies`, `reuse`, `sixbit`, `stream`, `world`) are listed in the table below. `import clipr_net` loads NumPy only; modules that fit or run networks import PyTorch lazily.

### Function Call Graph (Main Stream & Selective Paths)

```mermaid
%%{init: {'theme': 'neutral'}}%%
graph TD
  A["cli.main"] --> B["stream.run"]
  B --> C["stream.learner"]
  B --> D["sixbit.environment"]
  B --> E["BlockTableController"]
  B --> F["run_stream"]
  F --> G["env.context / read"]
  F --> H["controller.act / observe"]
  H --> C
  C --> I["locked.fit"]
  I --> J["CliprBoard"]
  C --> K["decision.action"]
  C --> L["Policy.table"]
  L --> M["Bank.apply / screen"]
  L --> N["TransferReuse.decide"]
  N --> O["MismatchMonitor"]
  L --> P["Policy._guard"]
  P --> Q["locked.boundary"]

  style B fill:#1e90ff,stroke:#1565c0,color:#fff
  style C fill:#1e90ff,stroke:#1565c0,color:#fff
  style D fill:#1e90ff,stroke:#1565c0,color:#fff
  style E fill:#1e90ff,stroke:#1565c0,color:#fff
  style F fill:#1e90ff,stroke:#1565c0,color:#fff
```

### Data Flow

```mermaid
%%{init: {'theme': 'neutral'}}%%
graph TD
  S["Observation stream"] --> CT["contract.StreamContract"]
  CT --> ENV["TapeEnvironment"]
  ENV -->|"context, legal"| RS["contract.run_stream"]
  RS -->|"isolated copy"| CTL["Controller.act"]
  CTL -->|"Choice + propensity"| CHECK{"Valid choice?"}
  CHECK -->|"no"| ERR["ContractError"]
  CHECK -->|"yes"| READ["env.read -> 1 bit"]
  READ --> DL["Delay queue / Ledger"]
  DL -->|"t + delay, on_release"| OBS["Controller.observe"]
  OBS --> DEC["decision / model"]
  DEC --> GATE{"Gate or Guard?"}
  GATE -->|"direct (default)"| TBL["Direct action table"]
  GATE -->|"research policy"| MEM["cache / Bank / Meter"]
  MEM --> TBL
  TBL --> LOG["StreamLog (auditor)"]
  LOG --> COST["Score & cost summary"]
```

Note: `ledger.Ledger` is not imported by `stream.run`; it sits beside `contract` to turn unreliable transports (late, early, duplicate, foreign, missing responses) into the clean `contract` semantics. Similarly, `board.RelationalBoard` is not called by `stream.run` (which fits `model.CliprBoard` via `locked.fit`); `board.py` adds per-row skippable relational execution and `cost.Meter` accounting over `model.CliprBoard`-compatible weights (`BoardConfig.legacy`).

## `src/clipr_net` Module Map

One line per module (23 modules total). Internal deps are relative imports inside `src/clipr_net`.

| Module | Role | Main public types / functions | Internal deps | Changed in R02 |
| --- | --- | --- | --- | --- |
| `__init__.py` | Lazy package facade (NumPy-only on import); `__version__ = "1.0.1rc1"` | `action`, `proposal`, `recover`, `advantage`, `estimate`, `radius` | `decision` | — |
| `board.py` | Direct trunk plus per-row skippable relational branch with certificate | `BoardConfig`, `NumericalError`, `RelationalBoard`, `decide`, `sfl_loss` | `contract`, `cost`, `model` | — |
| `cache.py` | Canonical hashing, exact same-version memo, consent-gated cross-version reuse | `CacheCorrupt`, `ExactMemo`, `TransferReuse`, `state_key` | `contract` | — |
| `cli.py` | `clipr` console entrypoint (`stream`, `info`, `check`, and 0.x commands) | `main` | `contract`, `experiment`, `locked`, `policies`, `release`, `reuse`, `selfcheck`, `stream` | — |
| `contract.py` | Enforced observation boundary, stream driver, counterfactual leak check | `StreamContract`, `Choice`, `Feedback`, `Environment`, `Controller`, `StreamLog`, `TapeEnvironment`, `ContractError`, `LeakError`, `run_stream`, `leak_check` | none | Yes (`2700396`, `98b1b38`) |
| `cost.py` | Per-phase wall/CPU time, call/row counts, bounded quantiles, peak RSS | `Meter`, `NULL`, `percentile`, `peak_memory` | none | — |
| `decision.py` | Pure finite-cube (6-bit, 4-arm) Walsh/sketch/advantage primitives | `action`, `proposal`, `recover`, `estimate`, `advantage`, `radius` | none | — |
| `experiment.py` | Original 0.x matched single-read experiment runner (`MODES`, timed/fixed) | `network`, `build_detector`, `monitor`, `fit`, `select`, `run`, `suite` | `decision`, `world` | — |
| `games.py` | Alternating zero-sum game interface, exhaustive solver, match runner | `MNK`, `Ring`, `solve`, `play_game` | `contract` | — |
| `gate.py` | Exact (`Fraction`) decision-value arithmetic and reuse-licence monitor | `MismatchMonitor`, `pregate`, `information_value`, `plan`, `call_probability`, `backward`, `transport_radius`, `transport_verdict`, `hoeffding_radius`, `safe_horizon` | `contract` | — |
| `ledger.py` | Single-writer, journaled, exactly-once feedback ledger with expiry/recovery | `Ledger`, `Receipt`, `LedgerFull`, `LedgerCorrupt` | `contract` | Yes (`2700396`) |
| `locked.py` | Precommitted contrast fitting (`mlp`, `cnn`, `full`) and time-uniform boundary | `boundary`, `fit`, `pair`, `run_trial` | `decision`, `model`, `world` | — |
| `model.py` | Small grid neural predictors (MLP, CNN, relational capsule/ALIN variants) | `CliprBoard`, `squash` | none | — |
| `policies.py` | Six-bit block policies; sets `DEFAULT="direct"`, `DEFAULT_STYLE="mlp"` | `Policy`, `requests`, `ARCHIVED`, `NEW`, `SINGLE_FIT`, `RESEARCH`, `DEFAULT`, `DEFAULT_STYLE` | `cache`, `contract`, `decision`, `gate`, `locked`, `reuse` | — |
| `quartz.py` | POSIX-pipe JSON-lines client (API 1.x, lane `tictactoe`) for QUARTZ server | `QuartzServer`, `QuartzMemo`, `QuartzPlayer`, `TicTacToe`, `QuartzError`, `QuartzUnavailable`, `WAYS`, `observed_way` | `cache`, `contract`, `games` | — |
| `reentry.py` | Opt-in randomized fair-coin audit epochs for a withdrawn `guard` policy | `GuardReentry`, `Trial` | `contract`, `decision` | — |
| `release.py` | Declarative support table (`SUPPORTED`, `RESEARCH`, `NOT_SUPPORTED`) and env report | `describe`, `SUPPORTED`, `RESEARCH`, `NOT_SUPPORTED` | `__init__`, `policies` | — |
| `reuse.py` | Archived single-fit screening bank and geometric lifetime retention | `Bank`, `lifetime`, `conditional`, `trial`, `diagnose` | `decision`, `locked`, `world` | — |
| `search.py` | Deterministic PUCT search with memoized policy/value evaluation | `Search`, `NetEvaluator`, `TableEvaluator`, `Result`, `greedy` | `cache`, `contract`, `cost` | — |
| `selfcheck.py` | Ten self-contained installation checks run by `clipr check` | `run` | `board`, `cache`, `contract`, `decision`, `games`, `ledger`, `policies`, `quartz`, `reuse`, `search`, `sixbit`, `stream`, `world` | — |
| `sixbit.py` | Vectorized 6-bit simulator exposed as tick tapes and block controller | `BlockTableController`, `decode`, `tapes`, `environment` | `contract`, `decision`, `world` | Yes (`2700396`) |
| `stream.py` | Contract-checked 6-bit stream runner gating research options via `research=True` | `STYLES`, `learner`, `run` | `contract`, `decision`, `locked`, `policies`, `sixbit`, `world` | Yes (`2700396`) |
| `world.py` | Exogenous 6-bit environment schedule and block evaluation helper | `schedule`, `environment`, `world`, `block` | `decision` | — |

Key R02 refinements at `98b1b38` (evidence: `production/evidence/R02/replay.json`, schema `clipr-net/r02-replay/1`, verdict `PASS`):
- `contract.py`: two-pass `leak_check` (flip + seeded redraw), U+001F population refusal, strict bool/propensity checks, `on_release` before `observe`, and (`98b1b38`) ending a `TapeEnvironment` once `run_stream` has read at least once.
- `ledger.py`: integer range checks, serialize-before-mutate, unbuffered single-write journal handles, explicit `check()` (survives `-O`), safe `recover()` validation, symlink-preserving compaction, integer-only bits, cleanup on failed constructor.
- `sixbit.py` / `stream.py`: learner table validation and defensive copy, `MAX_SEED` and bool/kind guards.

## Object-Level Evaluation vs External Meta-Control

| Layer | Modules / Components | Permitted information | Responsibility |
| --- | --- | --- | --- |
| Environment / truth | `world`, `sixbit.environment`, `TapeEnvironment` | Latent probabilities, change points, full tapes, legal masks | Emit isolated `(context, legal)` and single-bit `read(tick, action)` only |
| Object-level evaluation | `model.CliprBoard`, `board.RelationalBoard`, `games`, `search.Search`, `quartz.QuartzServer`, `ExactMemo` | Current input/state, legal set, model weights/version, exact same-key cache | Compute logits, action tables, priors/values, or legal moves without policy control logic |
| External meta-control | `decision`, `gate`, `cache.TransferReuse`, `reuse.Bank`, `policies.Policy`, `reentry.GuardReentry`, `stream.learner` | Released feedback, propensities, predeclared bounds, audit statistics | Decide whether to run relational/conditional work, license cross-version reuse, withdraw `guard`, or run opt-in re-entry audits |
| Post-stream auditor | `contract.StreamLog`, `contract.leak_check`, `studies/production/audit.py` | Full log, tapes, locked protocol/design, counterfactual perturbations | Verify information isolation, recompute scores/contrasts, and apply release rules; unreachable from `Controller` |

`model.py` and `board.py` contain no controller or outcome-testing code. `ExactMemo` caches identical outputs for the same key and version; `TransferReuse` (transplanting across refits) is external meta-control, off unless `consent=True` and licensed by `MismatchMonitor` on audited calls. `Policy._guard` stops ordinary `Bank` calls from the triggering block; `GuardReentry` audits contiguous future epochs via private fair coins outside `Bank`, and `Policy.reset_guard(scope=...)` requires a caller-declared fresh scope.

## Studies

| Directory | Scripts | Package deps | Purpose & status |
| --- | --- | --- | --- |
| `studies/production/` | `run.py`, `audit.py`, `cost.py`, `search_check.py`, `quartz_check.py`, `policies.py` (compat shim) | `clipr_net.{locked,reuse,world,decision,board,cache,cost,games,search,quartz,policies}` | Registered `v1.0.0` evaluation (P5–P8): CPU/CUDA selective cost (`cost_*.json.xz`), 128-seed policy comparison (`confirm_*.xz`, `confirm_*.json`, `PROTOCOL.md`, `design.json`), tic-tac-toe PUCT (`search_check.json.xz`), QUARTZ server 1.3.0 check (`quartz_check.json.xz`). Immutable evidence; `audit.py` replays tables independently of `run.py`. |
| `studies/joint/` | `screen.py` | NumPy only (no `clipr_net` imports) | Exploratory one-arm Walsh-prefix joint screen (`README_KO.md`): separates discovery split (`n_F`) from holdout test split (`n_H`) with three Hoeffding bounds against `{0, 1, g_1}`; online policies do not call it. |
| Other 14 study dirs | `azlock`, `azopen`, `azreuse`, `azsleep`, `azvalue`, `certify`, `components`, `early`, `locked`, `memorycheck`, `qgain`, `qlock`, `qreuse`, `reuse` | Historical 0.x studies | Preserved research records covering early dispatch, component ablations, finite-memory checks, search/QUARTZ proxies, and locked/reuse protocols. |

`production/` holds node records `nodes/P0.json`–`nodes/P11.json` (`P0`–`P10` passed; `P11` records the pre-publication attempt prior to `v1.0.0` publication recorded in `production/publication.json`), `production/evidence/R02/replay.json`, and `production/verification_1.0.1rc1.json`.

## Tools

| Script | Role | Key inputs / outputs |
| --- | --- | --- |
| `tools/check_roadmap.py` | Validates `production/roadmap.json` (schema 1, target `1.3.0`, acyclic DAG, no orphans or milestone bypasses across `1.0.1: R06`, `1.1.0: J08`, `1.2.0: A06`, `1.3.0: G07`) and reports `ready`/`blocked` sets for `--done`. | Reads `production/roadmap.json`; prints JSON. Checks structure only, not pass status. |
| `tools/build_release.py` | Reproducibly exports `COMMIT` via `git archive`, pins `setuptools==84.2.1` and `SOURCE_DATE_EPOCH`, builds wheel + normalized sdist (`uv build` or `python -m build`), verifies shipped files against the tree, writes `SHA256SUMS` and `BUILD.json`. `--verify DIR` rebuilds and checks `bytes` and `members`. | Outputs to `packages/v<version>/` (or `--out`); prints JSON. |
| `tools/checksums.sh` | Rewrites repo-root `SHA256SUMS` with sorted SHA-256 digests of every tracked file from `git ls-files -z` except `SHA256SUMS`. | Updates `SHA256SUMS`; checked by `tests/test_release_artifacts.py`. |
| Other `tools/` | `install_check.sh`, `rollback_drill.sh`, `stage.sh`, `replay.py`, `summarize.py`, `figure.py` | Clean-install test, upgrade/rollback drill, clean-clone staging, offline Value refit, 0.x summary and figure. |

## Experimental and Research Surfaces

Per `src/clipr_net/release.py` and `studies/production/README.md`:
- **Default supported path**: `policy="direct"`, `style="mlp"` on `clipr_net.stream` (`clipr stream`), plus verified interfaces `contract`, `ledger`, `board` (certificate for skipped rows; `select="strict"` for dense reference on uncertain batches), `gate`/`cache.ExactMemo`, `cost`, `games`/`search`, and `quartz` (Linux POSIX pipes, API 1.x, lane `tictactoe`, server 1.3.0).
- **Research-gated stream features (`research=True` / `--research`)**: all 9 non-default policies (`always`, `proxy`, `fresh`, `ttl`, `reuse`, `forever`, `random`, `licensed`, `guard`), non-`mlp` styles (`cnn`, `full`), and custom `chooser` objects.
- **Unproven / opt-in mechanisms**: `cache.TransferReuse` (cross-version reuse, off without `consent`; no licence earned in 16-block streams), `board.RelationalBoard` selective execution as a speedup (slower than dense on GPU in 30/36 measured configs), `reentry.GuardReentry` (opt-in randomized audit epochs), `studies/joint/screen.py` (exploratory offline screen), `clipr demo | study | locked | reuse` (0.x commands), and all 14 historical study directories.
- **Explicitly unsupported**: QUARTZ lanes other than `tictactoe`, QUARTZ server versions other than 1.3.0 / API 1.1, non-Linux/x86-64 platforms, cross-host bit-identical relational refits, and claims of playing strength or general selective-recovery advantage.
- **Tracked examples**: `examples/{stream_default,selective_board,search_memo,ledger_feedback}.py`.
- **Roadmap milestones** (`production/roadmap.json`): `1.0.1` (6 nodes, gate `R06`), `1.1.0` (8 nodes, gate `J08`), `1.2.0` (6 nodes, gate `A06`), `1.3.0` (7 nodes, gate `G07`).
