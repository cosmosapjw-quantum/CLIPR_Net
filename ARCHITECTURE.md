# Architecture — CLIPR-Net

Snapshot for release candidate `1.3.0rc2` (held before public tag; RC2 D1 CPU recount complete, CUDA/GPU slices deferred; historical `1.3.0rc1` built from `G06` commit `be06c54`).
Grounded in the repository tree, module docstrings, AST imports, `src/clipr_net/release.py`, `docs/api.md`, and node records `P0`–`P11`, `R01`–`R06`, `J01`–`J08`, `A01`–`A06`, and `G01`–`G07`.

## System Architecture

### Module Structure (28 modules + `__init__.py`)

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
    world["world (research)"]
    ledger["ledger (R02)"]
    sixbit["sixbit (R02)"]
    board["board"]
    gate["gate"]
    cache["cache"]
    games["games"]
  end
  subgraph L2["Control, Reuse & Adapters"]
    locked["locked (research)"]
    reuse["reuse (research)"]
    policies["policies"]
    reentry["reentry (research, J04)"]
    joint["joint (research, J01-J03)"]
    capsule["capsule (research, lazy, A02)"]
    alin["alin (research, lazy, A03)"]
    game_contract["game_contract (research, lazy, G01)"]
    search["search"]
    quartz["quartz"]
    quartz_gpu["quartz_gpu (research, lazy torch, G03)"]
    quartz_cpu["quartz_cpu (research, lazy torch, G04)"]
    experiment["experiment (research)"]
  end
  subgraph L3["Entrypoints & Checks"]
    stream["stream (R02)"]
    release["release (1.3.0rc2)"]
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
  joint --> contract
  capsule --> contract
  capsule --> model
  alin --> contract
  game_contract --> cache
  game_contract --> contract
  game_contract --> games
  search --> cache
  search --> contract
  search --> cost
  quartz --> cache
  quartz --> contract
  quartz --> games
  quartz_gpu --> contract
  quartz_gpu --> games
  quartz_gpu --> quartz
  quartz_cpu --> contract
  quartz_cpu --> game_contract
  quartz_cpu --> reentry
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

  style capsule fill:#f59e0b,stroke:#b45309,color:#111
  style alin fill:#f59e0b,stroke:#b45309,color:#111
  style joint fill:#f59e0b,stroke:#b45309,color:#111
  style game_contract fill:#f59e0b,stroke:#b45309,color:#111
  style quartz_gpu fill:#f59e0b,stroke:#b45309,color:#111
  style quartz_cpu fill:#f59e0b,stroke:#b45309,color:#111
```

Amber nodes (`capsule`, `alin`, `joint`, `game_contract`, `quartz_gpu`, `quartz_cpu`) are research-only and never imported by bare `import clipr_net`. Bare `import clipr_net` loads NumPy only and stays torch-free (`G06` verified). `quartz_gpu` and `quartz_cpu` additionally defer `import torch` until runtime calls. Additional `cli` edges (`contract`, `experiment`, `locked`, `policies`, `reuse`) and `selfcheck` edges (`contract`, `decision.estimate`, `games`, `policies`, `reuse`, `sixbit`, `stream`, `world`) are listed in the module table below.

### Function Call Graph (Default Stream & Research Game Paths)

```mermaid
%%{init: {'theme': 'neutral'}}%%
graph TD
  A["cli.main"] --> B["stream.run (default direct/mlp)"]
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
  L --> M["Bank.apply / screen (research=True)"]
  L --> N["TransferReuse.decide (consent=True)"]
  N --> O["MismatchMonitor"]
  L --> P["Policy._guard"]
  P --> Q["locked.boundary"]

  G1["studies/games/quartz_2x2.py"] --> QG["QuartzGpuWorker (CLPRW01, QZ173)"]
  G1 --> QC["QuartzCpuController (default observe_only)"]
  QC --> GC["game_contract (7-key memo)"]
  QG --> QS["QuartzServer (mcts_demo 1.3.0)"]
```

### Data Flow & Authority Separation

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
```

Pseudocode alignment (matching runtime defaults and fail-closed contracts):

```text
# Default stream path (policies.DEFAULT == "direct", DEFAULT_STYLE == "mlp"):
on each tick t:
    context, legal <- isolated copy from env.context(t)
    choice <- controller.act(t, context, legal)       # propensity in (0, 1], valid legal action
    bit <- env.read(t, choice.action)                 # single delayed outcome; no unread arms
    release (fb) at t + delay via on_release before controller.observe(fb)

# Research-only self-play and QUARTZ telemetry separation (G01-G05):
game_contract.SingleReadoutContract != game_contract.SelfPlayContract
memo_key <- (state_key, path_key, rng_key, rule_id, weights_sha256, generation, evaluator_id)
if path_contamination_detected or overrun or non_finite:
    quartz_cpu.mode <- "observe_only"                 # active CPU and cpu_plus_gpu stay OFF
```

Note: `ledger.Ledger` sits beside `contract` to turn unreliable transports (late, early, duplicate, foreign, missing responses) into clean `contract` semantics. `board.RelationalBoard` adds per-row skippable relational execution and `cost.Meter` accounting over `model.CliprBoard`-compatible weights (`BoardConfig.legacy`). External QUARTZ Gen2 (`fit174_gen2_s1941_mean.pt`, `is_clipr_model=false`) is never loaded by `clipr_net.quartz_gpu`.

## `src/clipr_net` Module Map (29 files: `__init__.py` + 28 modules)

Internal deps are relative imports inside `src/clipr_net`. Stability and evidence levels match `release.MODULE_STATUS`.

| Module | Stability | Evidence level | Record | Main role & internal deps |
| --- | --- | --- | --- | --- |
| `__init__.py` | facade | — | — | NumPy-only package facade; `__version__ = "1.3.0rc2"`. Deps: `decision`. |
| `alin.py` | `research_only` | `NUMERICALLY_CHECKED` | `A03, A04, A05, A06` | Lazy-imported decoupled `G_latent(x)` and `G_comp` with sparse forward hooks. Deps: `contract`. |
| `board.py` | `stable` | `IMPLEMENTATION_VERIFIED` | `P3, R03, A04, A06` | Direct trunk plus skippable relational branch (`BoardConfig`, `RelationalBoard`). Deps: `contract`, `cost`, `model`. |
| `cache.py` | `stable` | `IMPLEMENTATION_VERIFIED` | `P4, R03, R04` | `ExactMemo` and consent-gated `TransferReuse`. Deps: `contract`. |
| `cli.py` | `stable` | `IMPLEMENTATION_VERIFIED` | `P9, R05` | `clipr` CLI (`stream`, `info`, `check`, 0.x commands). Deps: `contract`, `experiment`, `locked`, `policies`, `release`, `reuse`, `selfcheck`, `stream`. |
| `contract.py` | `stable` | `IMPLEMENTATION_VERIFIED` | `P1, R02` | Enforced observation boundary, `run_stream`, two-pass `leak_check`. Deps: none. |
| `cost.py` | `stable` | `IMPLEMENTATION_VERIFIED` | `P5, R03, J05` | Phase `Meter`, `peak_memory`, and CUDA `EventMeter`. Deps: none. |
| `decision.py` | `stable` | `PROVED_WITHIN_ASSUMPTIONS` | `P0, A01` | Pure 6-bit/4-arm estimator cross-checked against exact `Fraction` witnesses. Deps: none. |
| `experiment.py` | `research_only` | `NUMERICALLY_CHECKED` | `P0` | 0.x split-sample study helper. Deps: `decision`, `world`. |
| `game_contract.py` | `research_only` | `IMPLEMENTATION_VERIFIED` | `G01, G02` | Lazy-imported `SingleReadoutContract`/`SelfPlayContract`, 7-key `GameMemoKey`, fail-closed `PartitionedGameCache`, `SiblingBranchGuard`. Deps: `cache`, `contract`, `games`. |
| `games.py` | `stable` | `IMPLEMENTATION_VERIFIED` | `P7, R02` | `MNK`, `Ring`, exhaustive `solve`, `play_game`. Deps: `contract`. |
| `gate.py` | `stable` | `IMPLEMENTATION_VERIFIED` | `P4, R04` | Exact `Fraction` decision-value arithmetic and `MismatchMonitor`. Deps: `contract`. |
| `joint.py` | `research_only` | `NEGATIVE_RESULT` | `J01, J02, J03, J07` | Two-arm probe/release DTOs, commitments, delayed ledger, MEI helpers. Deps: `contract`. |
| `ledger.py` | `stable` | `IMPLEMENTATION_VERIFIED` | `P2, R02` | Single-writer journaled exactly-once feedback ledger with recovery. Deps: `contract`. |
| `locked.py` | `research_only` | `NUMERICALLY_CHECKED` | `P0` | 0.x locked policy evaluation study module. Deps: `decision`, `model`, `world`. |
| `model.py` | `stable` | `IMPLEMENTATION_VERIFIED` | `P3, R02, A06` | v1.0 `CliprBoard` reference model and unit-scaled `squash`. Deps: none. |
| `policies.py` | `stable` | `IMPLEMENTATION_VERIFIED` | `P6, R02` | Sets `DEFAULT="direct"`, `DEFAULT_STYLE="mlp"`; gates non-defaults via `research=True`. Deps: `cache`, `contract`, `decision`, `gate`, `locked`, `reuse`. |
| `quartz.py` | `stable` | `IMPLEMENTATION_VERIFIED` | `P8, R03, G06` | POSIX-pipe JSON-lines client (API 1.x, lane `tictactoe`) for QUARTZ server. Deps: `cache`, `contract`, `games`. |
| `quartz_cpu.py` | `research_only` | `NUMERICALLY_CHECKED` | `G04, G05` | Lazy-torch CPU feedback controller on released QUARTZ telemetry; default `observe_only`. Deps: `contract`, `game_contract`, `reentry`. |
| `quartz_gpu.py` | `research_only` | `NUMERICALLY_CHECKED` | `G03, G05` | Lazy-torch CLIPR GPU `QZ173` worker (`CLPRW01`), live forward-hook telemetry. Deps: `contract`, `games`, `quartz`. |
| `reentry.py` | `research_only` | `NUMERICALLY_CHECKED` | `J04, G06` | Opt-in `GuardReentry`, `PipeAlphaBudget`, `ELondTracker`, hash-chained WAL `PersistentErrorBudget`, `LeaseStateMachine`. Deps: `contract`, `decision`. |
| `release.py` | `stable` | `IMPLEMENTATION_VERIFIED` | `P9, R05, J08, A06, G07` | `SUPPORTED`, `RESEARCH`, `MODULE_STATUS` (28), `NOT_SUPPORTED`, `describe()`. Deps: `__init__`, `policies`. |
| `reuse.py` | `research_only` | `NUMERICALLY_CHECKED` | `P0` | 0.x single-fit screening bank and geometric lifetime retention. Deps: `decision`, `locked`, `world`. |
| `search.py` | `stable` | `IMPLEMENTATION_VERIFIED` | `P7, R03, R05` | Deterministic PUCT with memoized `NetEvaluator`. Deps: `cache`, `contract`, `cost`. |
| `selfcheck.py` | `stable` | `IMPLEMENTATION_VERIFIED` | `P9, G06` | Ten self-contained installation checks run by `clipr check`. Deps: `board`, `cache`, `contract`, `decision`, `games`, `ledger`, `policies`, `quartz`, `reuse`, `search`, `sixbit`, `stream`, `world`. |
| `sixbit.py` | `stable` | `IMPLEMENTATION_VERIFIED` | `P1, P6` | Six-bit stream simulator exposed as tick tapes and block controller. Deps: `contract`, `decision`, `world`. |
| `stream.py` | `stable` | `IMPLEMENTATION_VERIFIED` | `P6, R02` | Contract-checked 6-bit stream runner (`STYLES`, `learner`, `run`). Deps: `contract`, `decision`, `locked`, `policies`, `sixbit`, `world`. |
| `world.py` | `research_only` | `NUMERICALLY_CHECKED` | `P0` | 0.x synthetic 6-bit environment schedule helper. Deps: `decision`. |
| `capsule.py` | `research_only` | `NUMERICALLY_CHECKED` | `A02, A04, A05, A06` | Lazy-imported content × role Conceptual Field with Gram/adjoint unbinding and zero-leakage masked decoding. Deps: `contract`, `model`. |

## Object-Level Evaluation vs External Meta-Control

| Layer | Modules / Components | Permitted information | Responsibility |
| --- | --- | --- | --- |
| Environment / truth | `world`, `sixbit.environment`, `TapeEnvironment` | Latent probabilities, change points, tapes, legal masks | Emit isolated `(context, legal)` and single-bit `read(tick, action)` only |
| Object-level evaluation | `model.CliprBoard`, `board.RelationalBoard`, `capsule`, `alin`, `games`, `search.Search`, `quartz.QuartzServer`, `quartz_gpu`, `ExactMemo`, `PartitionedGameCache` | Current input/state, legal set, weights/version, 7-key memo | Compute logits, priors/values, or legal moves without policy control logic |
| External meta-control | `decision`, `gate`, `cache.TransferReuse`, `reuse.Bank`, `policies.Policy`, `reentry`, `joint`, `quartz_cpu`, `stream.learner` | Released feedback, propensities, predeclared bounds, past audit telemetry | Gate relational work, manage reuse licences/withdrawals, or observe QUARTZ search telemetry (`observe_only` by default) |
| Post-stream auditor | `contract.StreamLog`, `contract.leak_check`, `studies/production/audit.py`, `studies/games/rc_audit.py` | Full log, tapes, locked protocols, committed raw evidence | Verify isolation, recompute raw statistics independently, and audit hygiene/rollback; unreachable from `Controller` |

## Studies and Node Records

| Directory | Key scripts | Purpose & status |
| --- | --- | --- |
| `studies/production/` | `run.py`, `audit.py`, `cost.py`, `search_check.py`, `quartz_check.py` | Immutable `v1.0.0` evidence (`P5`–`P8`) and `R01`–`R05` audit baseline. |
| `studies/joint/` | `generators.py`, `screen.py`, etc. | `J01`–`J07` joint weak-term discovery studies (`J07`: `NEGATIVE_RESULT` vs `direct_reinvest_steps` and `cheap_proxy`). |
| `studies/arch/` | `witness.py`, `binding.py`, `operators.py`, `frontier.py` | `A01`–`A05` exact insufficiency witnesses, Conceptual Field, sparse ALIN, operator ablation, and CPU/CUDA frontier. |
| `studies/games/` | `az_general.py`, `quartz_gpu.py`, `quartz_cpu.py`, `quartz_2x2.py`, `rc_audit.py` | `G02`–`G06` self-play/equal-wall arena, CLIPR GPU `QZ173` worker, CPU feedback controller, matched 2×2 factorial, and integrated RC audit. |
| Other 14 study dirs | `azlock` .. `reuse` | Historical 0.x studies preserved verbatim. |

`production/nodes/` holds records `P0`–`P11`, `R01`–`R06` (`R06` held before tag), `J01`–`J08` (`J08` held before tag), `A01`–`A06` (`A06` held before tag), and `G01`–`G07` (`G07` held before `v1.3.0` tag pending publication approval and second-host backup restore verification).

## Tools

| Script | Role |
| --- | --- |
| `tools/check_roadmap.py` | Validates `production/roadmap.json` (schema 1, target `1.3.0`, acyclic DAG across milestones `1.0.1: R06`, `1.1.0: J08`, `1.2.0: A06`, `1.3.0: G07`) and reports `ready`/`blocked`. |
| `tools/build_release.py` | Reproducibly exports `COMMIT` via `git archive`, pins `setuptools==84.2.1` and `SOURCE_DATE_EPOCH`, builds wheel + normalized sdist, verifies `bytes` and `members` with `--verify DIR`. |
| `tools/checksums.sh` | Rewrites repo-root `SHA256SUMS` for every tracked file except `SHA256SUMS`. |

## Negative Results, Limits, and Non-Claims (through `1.3.0rc2`)

Per `src/clipr_net/release.py` and `G06` cost break-even synthesis (`production/evidence/G06/audit.json`):
- **Default stays `direct`/`mlp`**: no research arm (`R03`, `J05`/`J07`, `A05`, `G02`, `G05`) qualifies to replace `policies.DEFAULT="direct"` and `DEFAULT_STYLE="mlp"`.
- **Selective execution & joint discovery (`P6`, `R03`, `J07`)**: GPU selective execution was slower than dense in 30/36 measured configs (`P5`); `J07` `joint_discovery_reentry` beat `best_unary` (`+1.7101 pp`) but lost to `direct_reinvest_steps` (`-1.1309 pp`) and `cheap_proxy` (`-1.6763 pp`); CUDA `mux` safety `FAIL`; equal-compute gate `11/15` (`canceled_cost_curve_only`).
- **Representation sufficiency (`A01`–`A05`)**: `A01` witnesses apply strictly to declared summary statistics (not a universal GNN/MLP lower bound); `rf_reduced` beats `rf_full` on `role_transport` but loses to `cnn_matched` on `order_dependent` and `direct` on `stat_sufficient`; `ALINModel` is not AMP-supported on CPU/CUDA and `CapsuleConceptualField(unbinding='gram')` is not AMP-supported on CUDA.
- **No equal-wall-time AlphaZero claim (`G02`)**: once training cost (`13.76 s` CPU, `36.75 s` CUDA) is included, `GeneralAZNet` loses or ties equal-wall baselines and exhibits held-out MNK value miscalibration (`mnk_5x5_4` ECE `0.6485`); `3x3` minimax is `diagnostic_only`.
- **No Gen2-as-CLIPR-GPU claim (`G03`/`G05`)**: external QUARTZ checkpoint `fit174_gen2_s1941_mean.pt` (`is_clipr_model=false`) is strictly separate from CLIPR `CliprQuartzPatternNet` (`CLPRW01`).
- **Active CPU controller and `cpu_plus_gpu` OFF by default (`G04`/`G05`/`G06`)**: `G04` path-contamination audit (`3/12` flips) locks `quartz_cpu.DEFAULT_AUTHORITY_MODE="observe_only"`; `G05` matched 2×2 factorial 95% CIs all cross `0` (and `direct` vs `quartz_prod` confound is disclosed explicitly).
- **Platform & fallback limits (`G06`)**: Linux x86-64 only (`quartz` needs POSIX pipes); QUARTZ API 1.1 / server 1.3.0 / lane `tictactoe` only; unset `QUARTZ_BIN` skips `'quartz client'` cleanly, whereas an invalid explicit `QUARTZ_BIN` fails closed with `QuartzUnavailable: no_binary` while `clipr stream` stays `direct`/`mlp` on CPU.
- **Release hold (`G07`, RC2 `D1`)**: historical `packages/v1.3.0rc1` is preserved; `1.3.0rc2` remains held before tag with deferred CUDA/GPU slices (`B1`, `A1`, `Q1`), live `mcts_demo` binary drift vs historical pilot (no cross-binary pooling), and pending independent restore verification and final review.
