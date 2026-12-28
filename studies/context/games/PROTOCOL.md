# Two paid nominees on two positions

These are retrospective diagnostics. No new games are requested. Use archived calibration records from tools/reply/evidence, with only the first four replies and one nominee supplied per eligible move. Test on the tools/access/evidence archive, a previously analysed sample never used for these fits. Hold out one evaluator seed on every fold. Compare transport from seven same-game and seven other-game training blocks. Check that training and evaluation share no board up to dihedral symmetry and perspective. Discard evaluation duplicates if necessary.

Keep positions where three moves exist and the first two by current score have nominees. Sort by current score with fixed direct tie order. The first move is incumbent. For the two prefixes admitting the first winner and then the runner-up, encode the pair of resulting winner ranks. An intervention can yield zero, one or two distinct new winners. Repeated responses of the runner-up differ across contexts as a function of the first score change. Learn the empirical response alphabet and a softmax probability for each signature. Compare independent logistic fits to the two new-winner indicators. Both use public direct flags, score gaps, and spreads of the four replies. Use L2 penalty one half the squared norm including the intercept on summed log loss, with full multinomial logits for both, no test tuning.

On disjoint consecutive pairs within each held-out evaluator, allow exactly two nominee reads. Choose one on each, or two on either, maximizing predicted distinct additions. Ties split, then favour the earlier board. Include a simple causal comparator. First inspect the board with smaller normalized gap, then inspect its runner if that could expose a third choice, otherwise inspect the other incumbent. Contrast a conditional version starting with the highest estimated first probability and applying a conditional logistic second test only when the third choice remains possible. No third nominee and no further decisions.

Measure new winners, paired Brier loss on event probabilities and aggregate change at the sealed full minimum of the final selected move, relative to no inspections. Report all seeds. Distinguish access counts from wall time and from engine strength. No fitting to either audit or live boards. The ring archive has no pair interventions and is a test for insufficient observational support.

After inspecting the primary decisions, the two mixed controls (logit then geometry, gap then logit) were added to separate which decision makes a difference. The hidden-outcome optimum is a bound computed after locking all allocations. These secondary diagnostics have no role in choosing or refitting a model. All results use historical archives rather than a prospectively sampled test panel.

## Reproduction

With a checkout of Quartz revision 362a7d2b6ce46e55cade003a487def94212961b7 and the NumPy environment from that checkout, use the following command from this directory. Keep assertions enabled. The script checks the two evidence manifests, every source record and the scalar rules before use.

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$QUARTZ/venv/bin/python" quartz_roles.py "$QUARTZ" | cmp - quartz_roles.json
```

The nominal class codes in the output use zero-based winning ranks, so 12 denotes a switch to the second move and then to the third. Gains are sums of changes in the value of the final selected move under the full reply minimum. The oracle uses all sealed outcomes and maximizes the number of new winners. It is not an admissible selector. The two games are reported separately. Differences in floating-point solvers may affect the last digits of probability scores on another host.
