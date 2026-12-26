# CLIPR-Net

**Conceptual Latent Interaction Processing and Reconstruction Network** · 1.3.0rc1 (release candidate; public `v1.3.0` tag held pending publication approval and backup host verification)

[Audit corrections](docs/corrections_ko.md) · [Research plan to v1.3.0](docs/roadmap_v1.3.0_ko.md)

Install this candidate from source with `python -m pip install .`. Versioned
commands below describe the historical 1.0.0 experiment and artifacts.
Its tag and original data remain immutable. Corrected behavior needs new
measurements. Direct/MLP remains the default after the locked `J07`
confirmation (`NEGATIVE_RESULT` vs `direct_reinvest_steps` and `cheap_proxy`),
the `A01`–`A05` representation-sufficiency studies (`rf_reduced` wins
role-transport/swap regimes while losing on order-dependent and
stat-sufficient tasks), and the `G01`–`G06` game-contract and QUARTZ series
(no equal-wall-time AlphaZero claim in `G02`; `G03` CLIPR GPU worker never
loads external QUARTZ Gen2; `G04` path-contamination gate locks `quartz_cpu`
to `observe_only`; `G05` matched 2×2 factorial CIs cross 0 so active CPU
controller and `cpu_plus_gpu` remain OFF by default; `G06` audit verifies
0 recount mismatches, soak, SIGTERM resume, and `v1.0.0` rollback).
`joint`, `reentry`, `capsule`, `alin`, `game_contract`, `quartz_gpu`, and
`quartz_cpu` remain research-only.

Can a learner predict when recovering a relation will change its decision for the better? Each decision reveals just the chosen outcome, after a delay. No policy sees the outcomes of actions it did not take. Release 1.0.0 puts a checked interface around that research code: a stream contract with an enforced information boundary, an exactly-once feedback ledger, a board model whose relational branch can be skipped per row, an exact memo, a game-search adapter and a client of the QUARTZ engine.

**The selective gate is not the default.** The comparison registered for this release ran 128 unseen seeds under a common CPU-time budget. On the primary task the gate scored 0.035 points below the cheap score alone (95 % interval [−0.054, −0.015]); on the second task it scored 1.083 points below the direct table. By the rule fixed in advance, the default is the direct table, and every gated or reusing policy is a research feature that has to be requested.

[Release notes](docs/release_1.0.0.md) · [Interfaces](docs/api.md) · [Moving from 0.3](docs/migration.md) · [Production study](studies/production/README.md) · [Node records](production/README.md) · [Changelog](CHANGELOG.md) · [License](LICENSE)

## Install

Python 3.10 or newer with NumPy and PyTorch. Install a PyTorch build that matches your platform first if you need a particular one. The package is distributed as release files, not through a package index.

```bash
python -m pip install clipr_net-1.0.0-py3-none-any.whl    # from the release page or packages/v1.0.0/
clipr check      # ten checks of the installed copy; exit status 1 on failure
clipr info       # defaults, support table, environment
clipr stream     # one stream with the release default
```

From a checkout, with the studies and the tests:

```bash
git clone https://github.com/cosmosapjw-quantum/CLIPR_Net.git
cd CLIPR_Net
git checkout v1.0.0
python -m venv .venv
source .venv/bin/activate
python -m pip install '.[study,test]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum --quiet -c SHA256SUMS
python -m pytest -q
```

## Use

```python
from clipr_net import stream

plain = stream.run(seed=9300, kind="mixed", blocks=4)    # direct table, multilayer perceptron
print(plain["score"], plain["fallbacks"])

# A gated policy is a research feature: it runs only when asked for.
gated = stream.run(seed=9300, kind="mixed", policy="guard", blocks=4, research=True)
```

The [examples](examples) run as they are: `stream_default.py`, `selective_board.py` (the relational branch on the rows whose decision it could change), `search_memo.py` (a search that pays for each distinct position once) and `ledger_feedback.py` (late, repeated and foreign responses).

| Module | What it gives |
|---|---|
| `contract`, `sixbit` | Tick stream with an enforced information boundary; the six-bit simulator on that interface |
| `ledger` | Exactly-once feedback with expiry, reset generations and crash recovery |
| `board` | Direct path and a relational branch that can be skipped per row |
| `gate`, `cache` | Exact decision-value arithmetic, mismatch monitor, memo of identical outputs |
| `cost` | Phase meter for selective execution |
| `stream`, `policies` | Six-bit stream runner with the release default |
| `games`, `search` | Game interface and deterministic PUCT with memoized evaluation |
| `quartz` | Client of the QUARTZ server (API 1.x, lane `tictactoe`) |
| `reentry`, `joint` | Research-only randomized audit/WAL extensions and two-arm probe/commitment helpers |
| `capsule`, `alin` | Research-only lazy-imported Conceptual Field and decoupled latent-GNN/DAG modules |
| `game_contract` | Research-only lazy-imported observation contracts and 7-identifier memo partitioning |
| `quartz_gpu`, `quartz_cpu` | Research-only lazy-torch CLIPR GPU `QZ173` worker (`CLPRW01`, never Gen2) and CPU controller (default `observe_only`) |

"Supported" means a stable interface whose stated property was verified. It is not a claim that a feature improves a learner; the [release notes](docs/release_1.0.0.md) list what is a research feature and what is not supported.

## Reproduce the decision

```bash
python studies/production/audit.py studies/production/confirm_capped.xz --design studies/production/design.json --board \
  | cmp - studies/production/confirm_capped.json
python studies/production/search_check.py --judge studies/production/search_check.json.xz
python studies/production/quartz_check.py --judge studies/production/quartz_check.json.xz
```

The protocol, the decision rule and the seeds were committed before the confirmatory data existed ([protocol](studies/production/PROTOCOL.md)). Negative results are part of the record.

## Research record of the 0.x releases

The sections below describe the studies of releases 0.1 to 0.3. Their commands and records are unchanged. To build both distribution formats, install the Python package `build` and run `python -m build`.

- [교차 적합과 관계 복원](docs/locked_ko.md) · [Original study](docs/results_ko.md) · [Experiment protocol](docs/protocol.md) · [Paired estimates](results/summary.txt)

## Before reconstruction

The [single-fit study](studies/reuse/README.md) gates each conditional mean by a cheap signed projection and revalidates stored judgments. It uses 15 fits per stream instead of 45. Its reuse policy beat the cross-fitted full predictor by 4.34 and 2.99 points on two synthetic tasks under a common CPU cutoff. Against recomputing only requested groups, neither contrast excluded zero. A cheap proposal alone was stronger in the mixed full-network case. The [paired results](studies/reuse/capped.json) and negative controls are part of the distribution checkout.

- [Internal dispatch](studies/early/README.md) skips the capsule graph for 48 of 64 rows in training and table generation.
- [Finite memory](studies/memorycheck/README.md) prices information before a paid read. [Measurement support](studies/certify/README.md) checks simultaneous validity and a shift counterexample.
- [Search allocation](studies/azreuse/README.md) caches an exact deterministic decision. [Quartz proxy](studies/qreuse/README.md) studies stale moves proposed by a CPU feedback network and a GPU state network.
- [한국어 결과](docs/reuse_ko.md) · [First production release plan](docs/production_ko.md)

```bash
python studies/reuse/check.py
python studies/qreuse/test_qreuse.py
(cd studies/memorycheck && python seven.py | cmp - exact.json)
(cd studies/azreuse && python verify.py --all)
```

The wheel contains the reusable predictor and six-bit simulator. Full evidence and game scripts live in the source checkout.

## Locked policy evaluation

The [new protocol](studies/locked/README.md) uses all randomized probes for the deployed network. Two auxiliary fits predict the effect of an external conditional projection. Both final action tables, the forecast and adoption are frozen before the next block. A delayed contrast calibrates future forecasts on adopted blocks. A separate one-fit control uses sequential evidence directly.

[CliprBoard](src/clipr_net/model.py) supports a multilayer perceptron, a residual CNN and a combined network. The latter routes capsule votes into a content-role field, distinguishes static random wiring from input-dependent attention, and runs messages on eight selected edges. A signed residual from a held-out site prediction corrects the decoded relation. Its benefit is measured separately from the external projection.

- [Main trials](studies/locked/timed.json) cover 144 timed streams, with [64 fixed-update controls](studies/locked/fixed.json) and [48 follow-up streams](studies/locked/online.json). At a common 1.5 s target, the adjusted MLP gained 1.68 points over direct on mixed inputs and lost 0.39 on switched inputs. The adjustment alone showed no clear timed gain.
- [Component controls](studies/components/README.md) include residual, wiring, binding, attention and residual-prediction interventions. The full module lost to the MLP on this small grid.
- [Search allocation](studies/azlock/README.md) and [GPU patterns with CPU feedback](studies/qlock/README.md) measure game adapters. The CNN improved over the MLP on the three-in-a-row proxy. These experiments make no claim of production engine strength.

Use a scratch checkout for these replays. They regenerate summary files.

```bash
python studies/locked/audit.py
python studies/locked/check_online.py
python studies/qlock/audit.py
(cd studies/azlock && python check_locked.py --deep)
```

## Original split-sample study

A 6 → 64 → 64 → 4 SiLU network predicts four response probabilities. The default arm has a known probability of 0.6. A separate sketch derives one signed Boolean feature per arm from the training probes. A held-out estimator compares the actions of the sketch and the direct network. Only a positive decision runs the full conditional averaging step in the Value policy. This is one fitted network per block. The external decision rule controls the projection.

```python
import numpy as np
from clipr_net import estimate

# Minimal example with the same action everywhere.
x = np.tile(np.arange(64), (4, 1))
y = (x % 2).astype(int)
d = np.zeros(64, dtype=int)
assert estimate(d, d, x, y) == (0.0, 0.0)
```

The two returned quantities are the estimated improvement per non-probe action and the sum of the arm-specific disagreement probabilities. The latter lies in [0, 2]. Identification assumes independent uniform contexts, precommitted policies and stratified randomized probes. The sketch and the conditional average can choose different actions. The logs allow this discrepancy and temporal drift to be checked separately. The full character table scales exponentially in input dimension.

### Original observations

At a 280 ms wall-clock limit the Value policy scored 68.593, the full direct network 68.958 and the split-data direct network 66.633. Scores include an exploration charge. The paired Value minus Direct contrast was −0.365 points with a descriptive 95% interval of [−0.737, 0.006]. In a context-switching task, 24 of the 27 approved projections reduced expected reward. These experiments do not establish a general advantage for reconstruction.

### Original replay

```bash
sha256sum --quiet -c SHA256SUMS
python tools/summarize.py results
python tools/figure.py results /tmp/clipr-gain.pdf
python studies/qgain/audit.py
python studies/azvalue/verify_value.py
```

The ring verification rewrites its two derived summaries. Use a disposable checkout for replay. The following commands run the synthetic studies and independent retrospective audit in a new directory.

```bash
clipr study .tmp/measure
clipr study .tmp/measure --fixed
python tools/replay.py .tmp/measure
python tools/summarize.py .tmp/measure
```

The timing runs use a common deadline, with no padding. The standalone sketch often uses only a small fraction of it. The original runs used one thread (see the runtime metadata); the host CPU and any processor pinning were not recorded. Other loads or platforms can change update counts and scores. For a replay with the audited host versions see [runtime metadata](results/runtime.json). The retrospective code uses environment probabilities after the run. It cannot influence the online policy. Nonidentical floating-point environments can change close decisions.

- [Ring game](studies/azvalue/README_KO.md) uses a frozen game player, 12 opening simulations, a learned allocation network and a two-block delay. The historical training logs under `studies/azopen/results` only check transfer discrepancies after evaluation. The bundled frozen arrays in `studies/azopen/engine` are required. Run the three scripts from `studies/azvalue` to train, enumerate and replay.
- [Quartz study](studies/qgain/README.md) is an independent three-in-a-row adapter with a GPU pattern network and CPU feedback network. The recorded audit is CPU-only. A CUDA device is required to repeat training. This adapter does not run the full Quartz engine.

The finite-context control variate uses the model-plus-residual construction of [Dudík, Langford and Li, ICML 2011](https://arxiv.org/abs/1103.4601), adapted here to fixed sample counts and policy differences. All estimates, including negative results, are scoped to the stated experiments.
