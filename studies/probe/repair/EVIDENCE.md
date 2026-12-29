# One-attempt partner recovery after withdrawal

Read THEORY.md first. The rows measure repair after a supplied alarm within a homogeneous region. No learner receives the hidden matching or candidate sign. The test compares proposals with an incumbent even when the incumbent was withdrawn from use. Only the cheap sign r is emitted. Public observations permit evaluating both rules internally.

## C1–C4. Baselines and design

1. Measure exact signed support and promotion jointly. Require exact oracle agreement for enumerated means and signs, correct two-tick delay, and reproducible count summaries. Treat signed recovery, validation and acquisition cost separately.
2. `design` permutes names and samples the weak replacement. `source` emits the observation and delayed correctness, `drain` reconstructs the binary label. `dense` estimates 28 empirical moments by integer sums, followed by stable lexicographic tie breaking. `pilot` retains the two largest signed means on the incumbent edges. The new capture functions are independent of the earlier torch implementation.
3. `structured` computes the gate. `six` accumulates all permitted conditional products. `one` updates a 12-entry posterior in float64, charging one product on a disagreement. Each update multiplies the queried positive and negative weights by 1±.72Z, using .5 as reference likelihood, and renormalizes. The entropy score breaks ties by candidate index. Cyclic selection uses the same posterior. Acquisition uses an exchangeable signed prior, deliberately broader than the simulated replacement. A first cross-host run with NumPy 2.4.4 changed counts for information selection by up to five trials relative to NumPy 2.3.5. The original code used unqualified floating-point maxima. For the regenerated results, both information selection and final posterior choice take the first index within 1e−11 of the maximum. A regression test straddles this tie range.
4. Training, pilot, discovery, and validation drain each block's delayed reports before the next dependent stage. Separate blocks add idle waiting, which is outside the observation counts. Within single-acquisition discovery, responses are released before new choices at tick t+2. All methods share the same underlying observations within a scenario. Trials are batched, the four sample sizes are nested, and validation is independently generated. Seed 294610, 4,096 trials. Resource claims below count pair evaluations and observations.

## C5–C7. Implementation and checks

5. From this directory, use `OPENBLAS_NUM_THREADS=1 python -B repair.py > measurements.json`, then `OPENBLAS_NUM_THREADS=1 python -B verify.py`. The measurement grid has three post-alarm laws, four sizes and four methods. The prior fit uses 512 rows × 28 products. Each trial spends 128 extra validation rows × six products, even if fewer would suffice. It counts only the first 20 disagreements. This is an implementation with one delayed bit per tick and fresh validation, not a minimum-cost test. No counterfactual labels are required.
6. The scalar reference enumerates all 512 assignments of X and r without sampling outcomes, checks dense ordering on 32 independent examples and tests no acquisition on agreement and delayed handling of terminal reports. It also repeats a short run. A first evidence read preceded the writer's completion and was discarded. The complete outputs were checked after closing the writer.
7. The old and repaired oracle accuracies .725 and .905 give gain .18. Conditional edge means were exactly zero on all five decoys and −.72 on the new negative edge in the enumeration. The exact upper null tail for at least 15 wins among 20 disagreements is 0.020694732666015625. The uncapped power for conditional win probability .86 is 0.9493272607. The independent check uses rational arithmetic for population means. These formulas concern one fixed validation attempt and exclude drift during the check.

## C8. Matched observations

Each percentage is the fraction of 4,096 trials with both exact signed support and successful independent validation. Products are mean acquisition counts per trial before the common validation and initial fit. They exclude Bayesian arithmetic, bookkeeping, input generation and the offline audits.

|Reports|Dense|Gated six|Cyclic one|Information one|Products dense / six / one|
|---:|---:|---:|---:|---:|---:|
|64|51.61|62.38|19.09|26.17|1792 / 224.1 / 184.0|
|128|87.79|91.28|59.20|70.75|3584 / 544.8 / 344.1|
|256|94.95|91.46|85.79|89.79|7168 / 1184.6 / 664.1|
|512|95.09|91.46|91.31|91.46|14336 / 2465.1 / 1304.2|

At n=128 exact support alone was 92.26%, 95.92%, 61.89% and 74.46% in that order. Dense estimation continued improving while the structured methods plateaued. All old fits were exact in this sample. No stable-law proposal passed at any size. Under pure noise, approving from the same dense discovery reports at n=64 accepted 30.86%, against 2.10% on independent validation. All fresh noise-control acceptance rates were between 1.51% and 2.25%. This isolates selection error even with a single readout.

## C9. Independent checks and limits

The scalar reference uses a sorted three-sign median and direct loops. It checks posterior input ordering separately from the vectorized estimator. The code was reviewed for oracle leakage, row alignment and charges. The overlapping-anchor fallback charges attempted anchor products as well as the dense scan. No fallback was triggered here. Paired counts compare information against cyclic selection, and gated six against dense, at identical observation counts. None of these comparisons isolate hardware speed.

In the 128-row panel 928 trials succeeded only with information-directed probing and 455 only with cyclic probing. Their paired difference was +11.55 percentage points [9.80, 13.29]. For gated six against dense the corresponding counts were 275 and 132, or +3.49 [2.53, 4.45]. Each interval uses 1.96 times the sample standard error of the signed trial differences. These are descriptive comparisons on nested panels without adjustment. In the replacement scenario the initial pilot retained both correct anchors in 3,936 of 4,096 trials. A wrong retained pair prevents exact reconstruction. Improving only the final probe selection cannot fix this error.

## C10. Reproduction and decision

Python 3.12.16 and NumPy 2.3.5, both commands above exited 0. Two pre-correction sweeps agreed on shared fields on the same host. The second added the paired counts and anchor audit. The revised run took 46.367 s wall time for the entire diagnostic sweep. The value includes simulation and control checks. No speed ranking follows. The saved `measurements.json` SHA-256 is `0d006167ecb2682d7823f73335dd43b81c3c2b6b41a0cd30cfc29f04c8b27127`. This finite experiment supports selective testing conditional on correctly retained pairs and identifies a reason to reopen the anchors. It does not establish complete autonomous recovery under arbitrary changes or an overall release decision.
