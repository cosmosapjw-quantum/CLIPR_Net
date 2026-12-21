# Delayed action comparisons in the Quartz three-in-a-row experiment

The experiment is self-contained. It trains the pattern network on a single GPU and the feedback network on a single CPU thread. A run overwrites gpu.json. Use a separate working copy when reproducing measurements.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python studies/qgain/run_gain.py
python studies/qgain/audit.py
```

Both scripts find their inputs relative to their location. Python, NumPy and a CUDA-capable PyTorch are needed for fitting and evaluation. Python and NumPy suffice to audit the recorded results. This is a board adapter experiment outside the full engine. The independent implementation in board.py uses the rules of three-in-a-row, enumerates row-major legal moves, provides the 17 current-player planes and partitions initial states by square symmetry. The state arrays, legal transitions, player signs, terminal rewards, encodings and three partitions were compared elementwise to the research reference, with equal NaNs treated as a match. There were 5,478 states and 16,167 transitions. No external engine source files are required.

## Estimator and timing

A periodic pulse computes the feedback proposal even when it will be withheld. Only pulses can refresh the estimate of action gain. Within each pulse, use only the channels scheduled for uniform random play. Their sample size is random. The estimator corrects the pattern probabilities by the residual for the one uniformly drawn move, with inverse propensity equal to the number of legal moves. Updates use outcomes released after two ticks. The estimate pertains to these channels at these times. It is not an unbiased estimate of all future episodes. Log scores still determine the proposed move within each channel. The Gain and Toll variants use the estimated improvement to decide whether to enable these proposals across the batch. Toll uses a fixed 0.005 threshold in win probability units. It is a sensitivity check, not a hardware price calibrated from the timings.

Each of the three paired fits is shared across four evaluation streams and four methods. Total seconds in each row charge one complete fit of the required networks plus one episode, as for an isolated deployment. The evaluation stops at 32,768 games. It does not enforce a wall-clock deadline. The time to enumerate the common board catalog, initial framework setup and one warm-up fit, audit and JSON output are excluded. The two networks use 32,768 training games each. The score is the win fraction less 0.05 times the fraction of uniform probes. Each evaluation has 4,096 such probes at identical positions across methods.

## Raw fields and audit

gpu.json stores the training and execution times in seconds. Each episode records one calls count for invocations of the feedback network, starts for transitions from off to on, enabled for the number of ticks permitting a proposal, changes for the number of non-probe moves altered by adoption, and flags for the sequence of enable decisions. For Gain and Toll, log rows contain the pulse tick, number of probes, proposed moves differing from the base, residual weights that were nonzero and sum of estimated gains. The audit reconstructs every batch-level decision for these two variants from the delayed score sums. It also rechecks schedule sizes, timing sums and counts. It does not reconstruct every network prediction. Training seeds are the units used for paired intervals. These intervals are descriptive with two degrees of freedom.
