# A board-indexed cache before the Quartz feedback network

This is a three-in-a-row proxy for first-move feedback. GPU inference of the board pattern runs on every board. The controller may skip selected rows of the **CPU** neural correction. It still pays for memory, legal masking, margin selection and pulse refreshes. This proxy has no production search tree or transposition reuse.

## Reproduce

Use the latest checkout with the library installed. The CUDA command requires a new destination file. Repeat the audit on a new run by copying its output into the place of cache.json.xz in a separate scratch checkout. The committed run used PyTorch 2.11.0+cu128, RTX 3070 and one Ryzen 9 5900X thread. The audit reads the stored run and needs only Python, NumPy and the adjacent board script. The tests use CPU PyTorch.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH=$PWD/src
python studies/qreuse/audit.py | cmp - studies/qreuse/summary.json
python studies/qreuse/test_qreuse.py
taskset -c 7 python studies/qreuse/run.py /tmp/qreuse-trial.json.xz
```

## Protocol

Use [the previous pattern and feedback training code](../qlock/README.md) with four fresh training seeds 901–904 and two test decks per seed. The initial board domains have 2,573 positions for GPU training, 860 for CPU training and 865 for evaluation. The symmetry orbits are disjoint between splits. Each model fits 32,768 uniform first moves using one terminal win bit per move. The downstream feedback network has 1,089 parameters and uses a two-tick history delay. Each of its 128 updates uses a batch of 256. There is one fit for each network and training seed per architecture. Clocks charge the full applicable fitting cost to each deployed variant. There are no additional fold fits. The evaluation never updates the model weights.

Each trial has 256 ticks of 128 boards. The opponent in each lane chooses the first or last legal move and switches twice. Our continuation is uniform. Every eighth tick starting at zero all methods play uniform moves on all lanes. Each trial therefore includes 4,096 paid probe games. A reward is read only for the selected opening. A fixed per-probe fee would subtract the same constant from every equal-length rate. Report unpenalized wins and actual total time.

- P runs only the pattern network. All includes the feedback network on every tick.
- Lock performs fresh corrections at probes and turns on between probes iff the latest released pulse suggests a positive gain. The score uses the precommitted GPU and CPU actions with a control variate and the reciprocal uniform logging probability.
- Screen inherits Lock. It tests a pattern logit margin against the 90th nearest-rank percentile of the margins at past released pulse disagreements. Until one arrives or if the margin is larger than the cutoff, the row stays on P. The CPU feedback forward consumes only selected rows.
- Reuse also replays a stored legal move on a cache hit within the estimated lifetime. The binding is keyed by exact board and the current frozen fit. Each pulse stores the first lane's proposed neural move for each observed board and records issue tick and lane. Replays intentionally transfer an action across histories. A cache hit does not reproduce the neural output. The new proposal is measurable immediately. Comparison counts and score updates use only releases at t+2.
- Forever allows a cache hit at any age within the same evaluation. Pulse entries still refresh normally.

The three new variants pay the same cache instrumentation and audit overhead, even when the records are diagnostic only. Screen never uses a stored move. Changing the policy can change future history, decisions and the number of eligible rows. Comparisons are not a fixed-trajectory decomposition.

The four age bins end at 8, 24, 64 and 256. Calibrate from all pulse-to-pulse revisits before replacing entries. The prefix stops at the first unsupported bin or one above 10% empirical disagreement. The thresholds of 90% and 10% are exploratory. Age is measured in ticks. Probe revisit ages are multiples of eight, so applying the rule between probes is an extrapolation. A separate check on probe rows that pass the previous Lock, margin and lifetime filters contrasts the stored and fresh move against the same uniform single read. The ratio of summed scores to the observed eligible count need not be unbiased.

## Audit and limitations

The XZ archive stores one JSON object with CUDA, device and library metadata plus 96 trials. The blocks field records cumulative seconds, wins, forward batches and changes from P every eight ticks. The new methods also record cumulative CPU forward rows, cache uses and eligible rows. Each pulse records the release tick, the two half scores, disagreement count and the number of nonzero logging coefficients. The cache record has 14 fields consisting of release tick, margin cutoff, expiry, four bin counts, four mismatches, number of eligible pilot rows, mismatches in those rows and their aggregate score. The script verifies counts against the original decks, checks delayed availability and lifetime arithmetic, validates call accounting, then rebuilds the summaries. Logs are aggregate records. They do not suffice to reconstruct individual neural moves or independently verify every outcome. Six tests include a deliberately corrupted archive, frozen-proposal integration under all uniform move choices, a no-activation forward counter, margin and expiry checks.

At each eligible pulse let Z be the logged contrast between stored and fresh actions. It is zero on agreement and at most nine in absolute value. For the two Reuse model families, two signs and three fixed slopes 0.0025, 0.01, 0.04, the exponential score bound covers the sum of conditional means with a family error probability of 0.05. Intersect the interval with the deterministic disagreement bound. It is valid on completed pulse prefixes assuming the predictable logging experiment and conditional independence. The latter bound dominates here. A statement about all refits or future unprobed moves would require extra assumptions.

Matched budget snapshots include training plus complete 1,024-game blocks by 1.25 and 2.50 seconds. A zero means no complete block, and unused budget when all 32,768 games finish earns no credit. These are retrospective completion counts, not a hard-deadline scheduler. Clocks include data generation, training, CPU/GPU synchronization, simulated games and memory management. Exclusions are imports, the shared catalog, warm-up, disk writes and post-run audit. The CPU forward timer of the gated methods includes gathering selected rows. Intervals average both test decks first and apply the two-sided t reference over four paired training seeds. The intervals are descriptive with no multiple comparison adjustment.

The prior Lock control and Reuse differ in two ways. Screen isolates part of the effect of margin gating. Forever challenges the need for expiry. In both architectures, Reuse evaluated fewer CPU rows than Lock. Total time and win-rate paired differences versus Lock both included zero. Expiry did not show a gain over Forever. The empirical mismatch tolerance was exceeded on the selected probe subset in both architectures.
