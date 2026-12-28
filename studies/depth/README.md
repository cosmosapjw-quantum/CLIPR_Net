# Decision value and selective depth, 28 December 2026

Starting point in CLIPR_Net 4d26646cf6cae91ec2a3ccf2cfb827f98abb6c11. Native search and receipts are in [Quartz, pinned experiment](https://github.com/cosmosapjw-quantum/quartz/tree/612d4e73f2912215a231f303f5c6c9c0fde2dfc8/tools/depth). Only gated research paths were changed. No release or default-policy changes.

From this directory, using Python 3.12 and standard library only:

```sh
python -m unittest depth_info.test_threshold gamescope.test_oracle
python -m depth_info.threshold | cmp - depth_info/evidence.json
python -m gamescope.oracle | cmp - gamescope/evidence.json
python depth_lit/check.py | cmp - depth_lit/check.json
python compare.py /path/to/quartz/tools/depth
```

The last command checks the pinned receipts and independently verifies matching criteria from the two reports. The native repository contains raw traces, trained parameters, two independent Python rule implementations and the commands to reconstruct the reports, refit and rerun. Whole-figure timings are machine dependent.

## Theory, followed by implementation

1. R1. Condition on a common observation, a player, opponent and continuation. Distinguish the available list from the final choice.
2. R2. A hidden independent uniform threshold turns a score in [0,1] into set membership. Integrating it gives J, the expected maximum list score multiplied by timely delivery inside the expectation.
3. R3. Factor the Bayes score as J times conditional guessing probability G. Set H = -log G. A learned decision loses nonnegative r relative to this decoder.
4. R4. At matched cost deep beats broad precisely if the increase of JG exceeds the increase of r. At equal losses and positive J, H_B - H_D must exceed log(J_B/J_D). Conditional min-entropy of one identity applies only for a unique binary winner.
5. R5. Hold cost and latency marginals fixed. Changing which queries arrive late reverses the sign at identical marginal list coverage. See depth_info.
6. R6. Telescope local score differences under the selective visiting distribution and common broad continuation. Do not infer local counterfactual values from single game results.
7. R7. In a fresh tree with no sharing, the first visit to each unseen child cannot test a reply. Thus reply paths are bounded by completed paths less active breadth.
8. R8. Restricting an opponent's replies creates optimism. At a fixed worst-case horizon the selection regret is bounded by the omitted root value plus twice the uniform search error plus the difference of optimism at the chosen and best retained moves.
9. R9. Test legal-action renaming, priority transport and distinct continuation laws separately. A symmetric deterministic single choice may not exist. See gamescope.
10. R10. Require smaller breadth, increased depth, paired strength and charged costs. Distinguish variance scoring from discovery of role axes. Prior-art limits are in depth_lit.

1. C1. Establish opt-in native tree and training data paths. Quartz design and sources 67b955bc and 69fbb95b.
2. C2. Verify the decision threshold by rational combinatorics and ordered bits. Independently check 244944 game controls, 648 interval cases and 22621 synthetic path lists.
3. C3. Fit 16 joint PyTorch readouts from complete uniform games. Test tensor-to-native logit error and table recovery. The only factual signal is the eventual outcome of the played action sequence.
4. C4. Calibrate clocks on seed 998 without scores. Lock the comparison in 555c24a1. The 1 ms trial had severe teardown overruns.
5. C5. Run 1152 locked games with swapped colours, three policies, two games and two clocks. Recompute all decisions and scoring with separate rule code (b4bc424a).
6. C6. Diagnose tied leaders on full-width Gomoku. The original result alone cannot identify the mechanism.
7. C7. Use disjoint openings with the same fit bank. Strengthen the tied-visit recommendation and compare root-only and repeated restriction directly (4faa05b8).
8. C8. Reconstruct a new list in the current observer frame for the next two decisions. Replay all 1344 additional games independently. No labels from unchosen continuations enter fitting.
9. C9. Separate the generic opaque-handle routine (6fd89809). Test 349920 injections and score assignments with transported priority. Pre- and post-extraction fixed-path traces match on 40 games, excluding timing fields.
10. C10. Check the results across repositories and preserve signed-off numerical inputs by SHA-256. Keep this an experiment. A real-time game can lose on one late request. The two direct controls are not substitutes for testing other trained opponents.

## Outcome

At 7 ms, Gomoku restoration scored 68/96 against an equally short direct list with the original tie rule. Additional depth scored 71/96 versus the same root-only rule on Gomoku and 62/96 points on Othello with the revised tie rule. These latter contrasts are exploratory. The equally deep direct controls narrow the differences to 56/96 and 51.5/96 points. No general advantage of learned role discovery, or of a GPU implementation, follows. The 26 comparisons each charge the full common training fit, one table load per seed and all decisions on both sides. They exclude startup, precomputed static geometry, adjudication and verification. The main aggregate service-only CPU ratio for restoration versus broad Gomoku at 7 ms is about 1.108 before training amortization. See the separate report for the derivation, limits, confidence intervals and all negative results.
