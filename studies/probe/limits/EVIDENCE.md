# C. Which adaptive probes have valid evidence?

## C1. Target

Reproduce the sign law in THEORY.md, the marginal bias under feature-based selection, and the finite-time null and power comparison for two unknown possible replacements. The baseline is a one-bit fallback, not a full network. The predetermined numerical comparison tolerance for simulated versus recursion crossing probabilities was .02, with no tolerance for disagreement in discrete actions.

## C2. Map

The study here uses the issue/arrival protocol in studies/blind/limits/THEORY.md under the new asymmetric law. In calibrated.py, exact() integrates the success rates over all 512 sign and fallback configurations, fixed() implements the absorbing recurrence, Agent.choose picks the next weak sign using only past releases and time, retain forms the selected diagnostic, release consumes its lagged report, and simulate drives all controls from one committed answer. The alternate and adaptive agents both issue one weak sign per decision. The intentionally miscalibrated and adjusted selectors use all three old signs to choose one. They are selection-bias controls, with a different cost.

## C3. Arithmetic

The label comparison uses integer cutoffs from 4 to 196 inclusive against uniforms on 0 to 199. The exact rates use integer summation before division. All log ratios, count probabilities and the logarithm of the mixture use binary64, with logaddexp for stability. No wealth cutoff or ratio clipping is applied. Zero expected information channels have constant wealth one under their correct calibration. A full two-entry arrival queue is represented explicitly, with decisions released prior to dispatch. The finite horizon right-censors unresolved alarms at 258 paid decisions. No pending label after the horizon is used.

## C4. Schedule

Freeze the theoretical rates, check the count recurrence, simulate four laws with seeds 43511–43514, and then verify against an independent serial short-path calculation. Each law uses 16,384 independent paths. Policies share inputs and outcomes within a law. Statistics record first passage only. Subsequent counterfactual simulation does not alter a crossing. When crossing at tick t, t diagnostics have already been issued, including one pending report.

## C5. Execution

From this directory on Python 3.12.16 and NumPy 2.3.5 run

```sh
python verify.py
python calibrated.py | cmp - results.json
```

Both exited 0. The simulation was run twice after the repair, with byte-identical results. The output file includes all event counts and seeds. Array rows correspond to independent trajectories, not to feedback from alternative decisions in the same trajectory.

## C6. Repaired failure

The initial simulation failed the absorbing recurrence comparison. Adding the offset 100 to an 8-bit signed product before widening the sum overflowed. The corrected implementation widens the majority term before adding the offset, checks every generated cutoff lies in [4,196], and passed both the direct recurrence comparison and the short-path checks.

## C7. Observed alarm rates

At 258 decision ticks and 256 released reports, the alarm percentages were

| Policy | Null | b replaced | c replaced | b flipped |
|---|---:|---:|---:|---:|
| Strongest, correct likelihood | 0 | 0 | 0 | 0 |
| b alone | 4.211 | 99.841 | 3.937 | 100 |
| Alternating weak signs | 3.723 | 94.330 | 94.501 | 100 |
| Predictable adaptive | 3.986 | 98.621 | 98.499 | 100 |
| Feature-selected, naive scoring | 100 | 100 | 100 | 100 |
| Feature-selected, corrected channel | 0 | 0 | 0 | 0 |

These are global alarms. The small response of b alone to replacement of c matches a null false alarm. Under replacement of b and c respectively, adaptive means were 73.603 and 75.872 dispatches, versus 104.703 and 105.499 for alternation. The adaptive policy is useful in this two-alternative test but is slower than knowing the affected arm in advance. These are dispatch counts with censoring, not wall time.

## C8. Accuracy

The exact-in-model binomial first-passage recursion in floating point gives null alarm probability 0.04152455 for a prespecified weak probe and 0.99998924 for the naive rule. The largest comparison discrepancy was below 0.00216 across all eight control-law comparisons. The maximum binomial Monte Carlo standard error at this path count is 0.003907. The shorter path calculation checks finite precision, including the decision threshold. It does not certify arbitrary horizons.

## C9. Independent arithmetic check

verify.py compares all 4,096 length-12 strings to a separate scalar rational-arithmetic simulator, covering 49,152 adaptive arm choices, their resulting stopping times, and exact null mean wealth one. The short-horizon adaptive null crossing probability was 0.0002643320247290702. Fixed-arm count recursions for all four rates agreed with integer-weighted exhaustive enumeration to 1e−13. This verification used a separate implementation by the same investigator.

## C10. Reuse limits and integrity

Use for the known channel and change at onset. A fitted detector, an unknown onset scan or cell-wise repeated restarts require further calibration. Mean dispatch reduction does not imply processor savings. The test is independent of the learning comparison and should not be credited to a trained selector.

```
7e4ef264a36e2a1a28b1bfd7b5ec7725b2e72dd898fa94b8c9994725f2716c23  calibrated.py
2d550d7ae44e4fc56e9b9cfdaeceb9faaa3044a6be2acdb982f309eff828969b  verify.py
9555b288bfb66395185453941cb3c31bfff321ca7d82e30a2471d2e2c482c54a  results.json
```
