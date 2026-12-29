# C. Reference implementation and empirical limits

**C1. Acceptance.** Compare per-step accuracy with the exact 0.60 cheap reference and 0.85 stationary ideal relation reader. For the absent and opposite regimes the ideal reader's success drops to 0.50 and 0.15. Require valid binary answers, a two-step delay and no access to an unevaluated answer. All simulations here are diagnostic fixtures, separate from the neural test.

**C2. Input mapping.** The simulator samples independent equiprobable signs s and r and uniform threshold noise from seed 72520. A perfect predictor reveals s on paid rows only. This is the marginal law of a symmetric nonzero bilinear score. The outcome generator uses s regardless of access, because the target cannot depend on the choice. No target enters commit. The gate has no input for the regime.

**C3. Algorithm.** Two pending boolean vectors track usable disagreements. A score in double precision, or a ring of the last eight bits, accumulates evidence separately per row. Zero reflection avoids exponentiating a long record. A mode change discards pending records of the previous epoch. No sample or delay is inferred from calendar time. This code supports fixed delay only.

**C4. Grid.** Independent rows are parallelized using NumPy. Run the fixed plan in THEORY.md with a separate recheck generator (72521). Methods share random inputs. The shorter panel shares the prefix of the other simulations. No cross-panel independence assumption is made.

**C5. Implementation.** The library module clipr_discovery.retire implements Gate. The simulator shifts.py reads only the controller's action mask before filling paid entries. The blind fixture discards all feedback and stays active throughout.

**C6. Tests.** From repository root with Python 3.12.16 and NumPy 2.3.5, these commands gave three successful unit tests, a matched scalar trace and a successful four-condition simulation. The simulator produced streams.json. To regenerate and compare, run

```sh
export PYTHONPATH=extensions/discovery/src
python -B -m unittest discover -s extensions/discovery/tests -p test_retire.py
python -B studies/latent/retire/check.py
python -B studies/latent/retire/shifts.py | cmp - studies/latent/retire/streams.json
```

**C7. Limits.** Blockwise fallback and always-on accuracies differ from the indicated probabilities by less than 0.012. Always and blind have exactly the same decisions in effect. With no possible rechecks the gate cannot recover after shutdown. Equal signs cannot affect evidence. The presence of a usable disagreement is coded at commitment, never when feedback arrives.

**C8. Measurements.** Each long panel has 1,835,008 decisions in 2,048 streams. The active mask defines persistent mode while the paid mask also includes rechecks. The conditional delays start with streams in the opposite mode immediately before a boundary and include zero when a transition occurs at that boundary. A nontransition contributes the whole block duration. Off and on denote the first arrival in the desired persistent mode, not a guarantee of remaining there.

| Condition | Always accuracy | Recent accuracy | Adaptive accuracy | Adaptive calls per step |
| --- | ---: | ---: | ---: | ---: |
| Steady | 0.84988 | 0.80825 | 0.84988 | 1.00000 |
| Absent, 256 ticks | 0.74995 | 0.73421 | 0.75040 | 0.80769 |
| Reversed, 256 ticks | 0.64975 | 0.70694 | 0.71888 | 0.74120 |
| Reversed, 16 ticks | 0.83313 | 0.78801 | 0.83116 | 0.99194 |

There were zero false shutdowns in the shared initial 256 decisions per stream. Reversal took 28.06 ticks on average to detect and return took 81.04, including two censored returns. In the brief reversal 2,017 of 2,048 missed the change. For a sustained reversal the policies with zero, one quarter and one half recheck probability respectively achieved 0.65727, 0.71888 and 0.70117 accuracy, with paid fractions 0.31703, 0.74120 and 0.84925. For disappearance, half-rate rechecks were more accurate than quarter-rate. No universal optimum is asserted. These are response counts, not wall-clock speedups.

**C9. Separate trace check.** check.py computes every scalar suffix product without the vector implementation's reflected recurrence. It matched 2,240 state decisions and paid masks for each adaptive and recent rule. The tests include a winning report still in flight at withdrawal and a mutated mask returned to the caller. This is a second mathematical implementation by the same contributor, not an independent experimenter.

**C10. Decision.** Suitable for the bounded, frozen reader integration only. A slow return, costly skipped information and short excursions are live failure modes. Hold deployment pending prospective evidence on actual response processes. Versioning and package identity are anchored by the parent research tree and release manifest.
