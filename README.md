# CLIPR-Net

**Conceptual Latent Interaction Processing and Reconstruction Network** · research code · v0.3.0

Can a learner predict when recovering a relation will change its decision for the better? This release implements a finite-context test in PyTorch and two game studies. Each decision reveals just the chosen outcome, after a delay. No policy sees the outcomes of actions it did not take.

[교차 적합과 관계 복원](docs/locked_ko.md) · [Original study](docs/results_ko.md) · [Experiment protocol](docs/protocol.md) · [Paired estimates](results/summary.txt) · [License](LICENSE)

## Install

Python 3.10 or newer is required. The experiments used Python 3.12. Install a matching PyTorch build for your platform, especially for the optional CUDA study. To install the library from a checkout and run a small fixed-update experiment, use the following commands.

```bash
git clone https://github.com/cosmosapjw-quantum/CLIPR_Net.git
cd CLIPR_Net
git checkout v0.3.0
python -m venv .venv
source .venv/bin/activate
python -m pip install '.[study,test]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
clipr reuse --mode reuse --kind mixed --steps 12 > reuse.json
clipr locked --style full --mode adjust --steps 6 > locked.json
clipr demo --mode Value --seed 1700 --steps 8
python -m pytest -q
```

The wheel installs the estimator, simulator, eight policies and CLI. The source checkout also contains experiments, numerical inputs and logs for independent verification. To build both distribution formats, install the Python package `build` and run `python -m build`.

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

The wheel contains the reusable predictor and six-bit simulator. Full evidence and game scripts live in the source checkout. This is a research release.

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

At a 280 ms wall-clock limit the Value policy scored 68.593, the full direct network 68.958 and the split-data direct network 66.633. Scores include an exploration charge. The paired Value minus Direct contrast was −0.365 points with a descriptive 95% interval of [−0.737, 0.007]. In a context-switching task, 24 of the 27 approved projections reduced expected reward. These experiments do not establish a general advantage for reconstruction.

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

The timing runs use a common deadline, with no padding. The standalone sketch often uses only a small fraction of it. The original host used one pinned logical processor on a Ryzen 9 5900X. Other loads or platforms can change update counts and scores. For a replay with the audited host versions see [runtime metadata](results/runtime.json). The retrospective code uses environment probabilities after the run. It cannot influence the online policy. Nonidentical floating-point environments can change close decisions.

- [Ring game](studies/azvalue/README_KO.md) uses a frozen game player, 12 opening simulations, a learned allocation network and a two-block delay. The historical training logs under `studies/azopen/results` only check transfer discrepancies after evaluation. The bundled frozen arrays in `studies/azopen/engine` are required. Run the three scripts from `studies/azvalue` to train, enumerate and replay.
- [Quartz study](studies/qgain/README.md) is an independent three-in-a-row adapter with a GPU pattern network and CPU feedback network. The recorded audit is CPU-only. A CUDA device is required to repeat training. This adapter does not run the full Quartz engine.

The finite-context control variate uses the model-plus-residual construction of [Dudík, Langford and Li, ICML 2011](https://arxiv.org/abs/1103.4601), adapted here to fixed sample counts and policy differences. All estimates, including negative results, are scoped to the stated experiments.
