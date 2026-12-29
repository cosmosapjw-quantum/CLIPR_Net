# Quartz transfer test

Read THEORY.md before interpreting results. The simulator's action-independent binary label is not an archived game outcome. The purpose here is to test whether a summary based on score variation and an abstention rule calibrated to a partial reference transfer to full reply scores. The frozen hypothesis concerns this specific one-step problem. Data were previously analyzed.

## Reproduction

Start at this directory with Python and NumPy from the designated Quartz checkout. Set QUARTZ to the root at 362a7d2b6ce46e55cade003a487def94212961b7. Use assertions, one thread, and the retained CLIPR-Net context and bridge studies.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B verify.py
python -B transfer.py "$QUARTZ" > regenerated.json
python -B verify.py regenerated.json
cmp regenerated.json transfer.json
```

Different linear algebra backends may change digits. Prior checks compare numerical identities to absolute tolerances. There is no fixed wall-clock criterion.

## Implementation and checks

**C1.** Repeat the split arm from the preceding reply-pair experiment as the always-change control. Each position already has a direct ranking. Its single extra evaluation is the incumbent's nominated reply. Retaining the incumbent for every position is the second control, charged the same archived read to isolate acceptance.

**C2.** The earlier loader checks the two manifests and input hashes, separates training and test by symmetry and excludes repeated boards. It verifies that all reply minima and the nominated ones agree with the respective source fields. In transfer.py, inputs receives only the public tuple and first nomination. The fit function receives no full references. Its proxy uses both nominations exclusively on calibration records.

**C3.** The two affine projections use either raw x or x minus its mean over four elements. Before the singular value decomposition subtract the four training column means. Divide by the square root of the mean squared Euclidean norm of the centered rows. For one retained component use the first right singular vector. For the full controls use the identity. The slope solves the normal equations with identity penalty and is checked independently by singular value decomposition. The predicted gain is the mean training gain plus the projected centered, scaled features times the fitted slope. Trigger only for a strictly positive value on an eligible change.

**C4.** For each source game and target game, hold out one evaluator at a time. The other seven source folds alone supply calibration. No target game folds enter a cross-game fit. Keep every eligible position returned by the earlier archive loader, including the prior removal of unpaired tails for reproducibility. These are correlated data, so evaluator-fold signs are descriptive.

**C5.** tally fixes decisions before scoring. Every policy receives the same first reply. Offset interventions and all policies use the same signal for diagnostic comparison. The game, evaluator, hidden nominee and full minima never enter decide.

**C6.** Run verify.py with no argument for the independent algebra and information-boundary checks. The local run passed all 875 synthetic cases covering 175 distinct public histories, 350 switches and four ridge variants, with an alternative augmented least squares solver. Ties preserved the incumbent. Optional JSON validation checks all four source-target combinations.

**C7.** The archive test asserts the paired split controls for each game on both partial and full scores. Every total is measured against keeping the incumbent. A gain in game-score units may be negative even with many favourable changes.

**C8.** For each game pairing inspect the fold range of explained variance, sensitivity to adding 0.25 to every input, and aggregate proxy and full differences. Higher coverage can expose both gains and losses. This test holds read count fixed. It does not constrain time, simulated feedback delays or playing strength.

**C9.** Recomputed intercepts and slopes on independent synthetic cases. Withholding the second nominee leaves actions invariant, and translating the offset-removed scores should leave their decisions unchanged. Reuse the historical always totals as an independent numerical reference. Do not pool game units or infer a calibrated online validity probability from these folds.

**C10.** The output records the hypothesis hash, retained counts, calibration sizes, per-fold and total scores. Keys use source-target order, with g15 for 15 by 15 Gomoku and o8 for 8 by 8 Othello. Actions stay and always refer to the two controls. Mean uses only the calibration average. pc and full compare one direction with all scores. Prefix relative_ denotes offset removal. Counts won and lost compare aggregate full gains across the eight held-out evaluator folds relative to always. The offset intervention is diagnostic only.

## Observed decision and audit

The retained transfer.json has SHA-256 b74ff14d534a26735c451a16af80b9a90700a3bbbef7d5a5aceb1a0ce4c6af34. Running `python -B verify.py transfer.json` passed the four combinations, historical split and calibration counts, all fold sums, tail identities, offset controls and the synthetic cases. One score per position uses 1,016 or 988 extra replies on the two respective test panels. The second nominee and full values used in retrospective scoring were inaccessible to the decision.

The first unsupervised component accounted for 97.07–98.85% of calibration score variance in Gomoku and 93.12–95.00% in Othello. Nevertheless the raw one-component rule accepted every eligible switch for every training and test pairing. The primary test failed to improve on always. The constant mean policy also accepted all changes. In Gomoku the proxy increased by 0.120639 over retaining the initial moves while the full reference fell by 0.094709. Thirty-four of the 83 eligible changes had strictly positive proxy gains and negative full gains. In Othello the two increases were 1.662050 and 0.728102, with 27 strict reversals among 138 changes.

|Training → test|Raw PC accepted|Offset-removed PC accepted|Full gain of offset-removed PC vs always|Offset-removed full accepted|Full gain of offset-removed full vs always|Folds better / worse for latter|
|---|---:|---:|---:|---:|---:|---:|
|Gomoku → Gomoku|83|83|0.000000|80|−0.004944|0 / 1|
|Othello → Othello|138|119|+0.072210|106|+0.114918|6 / 2|
|Gomoku → Othello|138|123|+0.102893|135|+0.024108|1 / 0|
|Othello → Gomoku|83|20|+0.087210|17|+0.121116|7 / 1|

On adding 0.25 to every public score, the raw four-score rule changed 7, 37, 14 and 54 decisions respectively in table order. Both relative controls changed zero. The offset-removed full control trained on Othello gave a positive sum on Gomoku (0.026407 above stay). This is a secondary observation. The transferred one-component improvement from Gomoku to Othello came entirely from a single evaluator. No fitted method has earned promotion on that evidence. The offset invariant was supplied analytically. Its usefulness is a hypothesis for prospective tests of whether it can be discovered autonomously. The results do not demonstrate live law withdrawal from delayed binary feedback.
