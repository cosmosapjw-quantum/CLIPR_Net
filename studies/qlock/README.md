# Quartz board patterns and delayed first-move feedback

This study uses the stand-alone three-in-a-row board catalog and 1,089-parameter CPU feedback module in the adjacent `qgain` directory. A CUDA-capable PyTorch installation is required to train. The archive audit needs just NumPy and Python. Run from the repository root after installing the package, or set `PYTHONPATH=src`.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python studies/qlock/audit.py
```

To repeat the full measurement, in a fresh checkout use the following commands. The first overwrites lock.json.xz and the second regenerates the summary.

```bash
taskset -c 7 python studies/qlock/run_lock.py
python studies/qlock/audit.py > studies/qlock/summary.json
```

## Training

The GPU models are the MLP, residual CNN and full relationship model from `clipr_net.model.CliprBoard` with 17 input planes, a 3×3 board, nine outputs and hidden width 12 for the spatial models. The 17 planes contain current player stones, opponent stones and the side indicator at channels 0, 1 and 16. All remaining channels are zero. The current player wins for a reward of 1, otherwise 0. The five thousand four hundred seventy-eight legal states are exhaustively enumerated. Initial states with at least two legal moves are partitioned by disjoint square symmetry orbits. Their counts are 2,573, 860 and 865 for GPU training, CPU training and evaluation.

The pattern fit uses one uniform opening move per game and one final reward. The feedback fit is sequentially downstream of the frozen pattern network and uses a separate uniform-action deck. With two ticks of feedback delay, each CPU input includes the pattern logits, the current player's and opponent's occupied cells, legal mask and four running statistics from past openings. For each network, all 32,768 opening outcomes are used once after the last observation matures. Adam uses learning rate 0.004 and 128 batches of size 256. There is no extra validation set for this estimator. Evaluation streams remain outside both weight fits. The separate orbit partition protects the first board distribution only. Continuation states can overlap.

## Evaluation

Three training seeds (613–615) and three decks per fit are shared across methods. Each deck has 256 ticks with 128 games per tick. Every eighth tick starting at zero spends all 128 openings on independent uniform legal moves. Each arm thus pays for 4,096 probes. This common pulsed schedule differs from a staggered lane schedule. The synthetic opponent plays either the first or the last legal move and changes twice per lane. Our subsequent moves are uniform. There is no search tree in this adapter. Win rate is the unadjusted fraction of games won. A 0.05 charge per uniform probe subtracts a common 0.625 percentage points from every rate.

P uses the pattern network alone. All computes and deploys the CPU proposal whenever the move is not reserved. Lock computes both proposals before the logging move is accessed at a pulse. A positive mean of the latest released pulse scores enables the CPU proposal. Ties and an empty history select P. Each tick updates the feedback state only from selected rewards that have matured. On non-probe ticks with a disabled gate the CPU network is skipped. When off, the CPU feature and residual histories still incur a cost. Neural weights remain frozen in all evaluations.

The current-pulse score is a model prediction difference plus the residual for the single sampled legal move, weighted by its inverse probability and the two proposed move indicators. Partitioning by even and odd lanes gives two estimates per pulse. Using each half's sign to select the other yields the cross-fitted diagnostic. Reusing the same sign and score gives the optimistic diagnostic. The controller uses both halves pooled from the most recently released pulse. An additional prospective diagnostic applies the prior pulse's sign to the observation at the next pulse. Differences between pulse populations or memory states can change the target. The diagnostics do not turn off-policy pulse estimates into estimates of the whole closed-loop deployment effect.

## Measurement archive

Each paired fit is charged in full to every evaluation as if run alone. P pays for the GPU fit, and All and Lock pay for both fits. No same-time credit is assumed for overlapping GPU and CPU work. Timers include generation of required training and evaluation decks, transfer and synchronization, and the chosen game's continuation. Shared board catalog setup, library loading, warmup and file I/O are outside the clock. Measured 1.25 s and 2.50 s prefixes count all completed blocks of 1,024 games including their training charge. The trial continues to 32,768 games for the exposure-matched comparison and never pads leftover time. A zero prefix indicates that the first complete block did not fit. The 2.50 s measure may saturate. The clocks depend on hardware and load.

The XZ-compressed JSON records the actual training seed, device library versions, training seconds, mean losses, parameter counts, elapsed seconds, cumulative wins, calls and changes by eight-tick block. Each pulse records release tick, even and odd lane scores, disagreement count and nonzero residual weight count. The offline audit reconstructs all expected call totals from the locked decision rule. It checks score bounds and prefix timing. It does not independently refit the networks or reconstruct the individual rollout. CPU control time includes feature formation, updates, choice and feedback neural calls, excludes the simulated game, and contains the separately measured CPU forward time. The reported t intervals are descriptive across three paired training-seed averages. The nine decks per method do not constitute nine independent fits.

The sequential audit considers a separate conditional null per pattern model. It requires nonpositive mean proposed action gain at every pulse under independent current move randomization across lanes, conditional on past observations, current positions and predictions. For a disagreeing pair the centred single-lane score has magnitude at most 10 and variance bounded by 18. The exponential bound in paper.tex yields a mixture over positive slopes 0.0025, 0.01 and 0.04. For each model the 288 pulses are concatenated in ascending training-seed and test-seed order. The threshold 60 covers three monitors at family error 0.05 by a union bound. This is an offline sequential diagnostic. The sign gate has no such guarantee. Average wins per second in summary.json divide wins by each isolated trial's charged duration before averaging, with no credit for unspent time.

The archived measurement used PyTorch 2.11.0+cu128, an NVIDIA GeForce RTX 3070 and one Ryzen 9 5900X thread. The tests below exercise delayed state, exact integration over every available opening move for a fixed potential outcome vector, replay integrity, deliberate invalid records and both boundaries of the exponential diagnostic. They can run with CPU-only PyTorch.

```bash
python studies/qlock/test_lock.py
python studies/qlock/audit.py | cmp - studies/qlock/summary.json
```
