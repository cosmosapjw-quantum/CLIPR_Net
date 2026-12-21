# Can a retained relation still pay?

This is a finite statistical check. It does not time a neural network. It specializes the common observation-law construction to exogenous single-arm trials and a fixed 16-block horizon. Both the selected window and the selected rule may use the complete log. The future drift bound is supplied independently.

## Reproduce

Run at the repository root with NumPy, pytest and the source tree available. The run writes its JSON to stdout. The stored result includes all 64 seed-level rows. No seed is excluded.

```bash
export PYTHONPATH="$PWD/src"
python studies/certify/validity.py | cmp - studies/certify/summary.json
python -m pytest -q studies/certify/test_validity.py
```

Each seed has four nondefault arms, a known default mean of 0.60 and 64 equiprobable contexts. Randomized positions are sampled without replacement from the first 4,088 slots of each 4,096-slot block. An arm receives 128 distinct positions and only its selected bit is used. Feedback arrives eight ticks later. The early audit precedes the final eight ticks, when the probe assignments are complete but some bits are pending. No other labels enter the study.

For each arm and each of 64 Walsh signs, including the constant, record the issued sum of sign times (2Y−1). A pending term has placeholder zero. Divide by twice the number issued. With n probes per arm in a window, alpha 0.05 and L = 136 predeclared windows, the uniform radius is

    sqrt(log(2 × 4 × 64 × L / alpha)/(2n)) + pending/(2n).

The first term is a Hoeffding union bound on the completed sums. The second term covers every compatible completion. Conditional on the probe times the contexts are independent uniform draws. The sign family was fixed before observing the results, so the coverage event applies to the subsequent selection of a rule. The level is per stream. It is neither a simultaneous guarantee across 64 seeds nor a guarantee after extending the window family.

There are 4 × 63 × 2 policies. Each selects a single arm on one oriented Walsh half-cube and the default elsewhere. The fee of 0.01 is per decision for using this policy. Mean drift is assumed uniformly bounded by 0.004 per block at fixed context and arm. For each window ending at block 15, subtract the confidence radius, fee and half the drift rate times the mean age of the observations. Choose the maximum lower bound and retain it for the largest horizon among 1 through 64 for which the lower bound exceeds half the rate times the horizon. No current answer from an unselected branch is needed.

An independent simulator assigns four distinct nonzero Walsh masks and fair orientations. The arm means are 0.5 plus the oriented sign times (0.35 − 0.004 b) in block b. An alternative continuation reverses all signs immediately after the observed block 15. This violates the specified drift contract. Both continuations produce identical audit histories. All reported future values are exact conditional expectations from the evaluator. They are not empirical future hit counts. The unsupported-arm calculation separately examines a distribution-free response with no exposure on the proposed half-cube. Neither the fee nor the drift assumption is inferred from device telemetry.

In summary.json each row contains the seed, pending count, early horizon, final horizon, first block of the selected window, indicator for correct mask and orientation, indicator of any failed simultaneous interval, number of covered future blocks with nonpositive gain in the smooth continuation, and that count in the shock continuation. The submitted implementation uses fixed-size integer sums up to 2,048 signed terms per arm and double precision for confidence radii. The finite-arm obstruction uses exact fractions.
