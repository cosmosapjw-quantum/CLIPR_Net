# A precommitted allocator on the eight-site game

The experiment uses the eight frozen player instances under ../azopen/engine. Each independent run trains a first-move resource allocator, except for equal division. This tests an adapter to a search engine with learned priors and values. It does not train a new AlphaZero player. The archived run used Python 3.12.16, PyTorch 2.8.0+cpu and NumPy 2.3.5 on one logical CPU (AMD EPYC 9V74). SciPy is required by the audit. Use the source checkout with the adjacent src package. Run from this directory in a separate copy to regenerate results.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python play_locked.py
python check_locked.py --deep
```

To audit the archived run, skip the first Python command. The audit overwrites scores.csv and summary.json. Append --diagnostics to the audit command to regenerate diagnostic.csv as well. It reads the committed log and reconstructs decisions from the two-block delay, then checks each split and outcome against the separately played equal-division and direct controls. Deep mode also recomputes recorded outcomes through the board engine, using an exchange of simulation counts in place of an exchange of priors. Use matching CPU arithmetic for an exact replay. Differences in floating-point tie-breaking can change a board's move. This path is offline and cannot feed back into the allocator. A retraining check for player 1250 reproduced the action, decision and terminal logs for all three deployed lock policies exactly.

The two XZ-compressed JSON files split the eight seeds into two groups of four. Each records player, mode, parameter count, fitting CPU time including training game collection, continuation simulation count and one row per 96-game block. Each row holds the committed non-probe decision, number of queried positions, 96 split indices (0, 1, 2 map to 3, 6, 9 simulations in the second tree), 96 selected terminal signs and cumulative CPU and elapsed seconds. Network setup, probes, search and continuation are timed. The common import, global board catalog, warmup, compression, output and independent audit are outside the clock.

The summary JSON uses [paired mean, lower, upper] with descriptive 95% intervals across eight players. The cpu_games and elapsed_games fields count games in whole blocks completed within two seconds conditional on a maximum of 72 blocks. CPU and elapsed cutoffs are separate. Scores are raw win percentages, with the randomized games included. Diagnostic rows hold the two balanced trial contrasts, prior decision, and paired difference on the other 72 games. The cross-fit and in-fold estimates condition on the same two fold-specific selectors. The deployed gate is a different policy, fixed before the current trials. Trial estimates are differences in win probability in diagnostic.csv, and in percentage points when averaged in scores.csv and summary.json. The 72 non-probe games do not supply a second label to any policy. They are matched across separately executed policies after all measurement.

Source identity at measurement (SHA-256)

```text
de040118b4edf95d38220046912e2dce00ad4dd428b346d7a4c7cc2cd1d646b6  ../azopen/engine/frozen.npz
b840647baabc472de94b79a7c0d53b477b26bf42779af62c01ba1519495f9203  ../azopen/engine/board8.py
7986cdcf19fb2198a2bae7cf78b5dc2d76a3b9e43e261969941126988dac0d5c  ../azopen/run.py
6d8bbc09eca57176eea426fe8b0682c7c5fd2cd0ae6f6f2fac3e2397637ab1be  ../../src/clipr_net/model.py
```
