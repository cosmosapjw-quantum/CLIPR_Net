# B. Learning a weight map on eight unpaired objects

C1. Eight public signs, a uniformly shuffled list of stable names, z, a cheap independent answer. World.draw generates hidden edges only inside the simulator. Training commits one answer per example and drains at batch boundaries, not a new feedback channel.

C2. See unpaired.Reader. Canonicalize shuffled tokens by identities. Input order and orientation are irrelevant. No marked pairing survives the shuffle. The raw multilayer perceptron concatenates z at cell center and x, uses two SiLU layers of width 96 and 64, then one scalar logit. It sees no explicit products. All five other readers have that bias. The moment accumulates outcomes times the 28 candidate products separately in 96 z cells. No pooling across cells in its prediction. Segment count is fitted separately for monitoring.

C3. Stable logistic loss, Adam .008, default moments, seed offsets 100000 (law), 200000 (initialization), 300000 (test), no offset for the independent training generator. The trainer handles 128 samples at a time with the last report before the next fit update. This contract tests lagged labels without waiting for a real clock.

C4. Fixed 32768 decisions per world. Time-limited panel with 1.5 s target per seed, cyclic order, common warm-up on another law, credit for remaining CPU time carried within each arm. Include generation, training, inference on 8192 examples, constructing the coefficient matrix and computing the segmentation. Exclude post-hoc mechanism audits. One CPU thread. Counts and elapsed times in rows.jsonl.

C5. Use this directory and the installed extension with OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS set to one. Run python fit.py for new timed records, python fit.py --replay to reproduce all archived counts and fingerprints, python audit.py to regenerate summary.json. Replay never rewrites archived measurements.

C6. Two dedicated tests for the response fields and segment cost, including repeated-name rejection and permutation equivariance of the scatter. Every fitted record repeats the sign check after simultaneous reversal of the presentation order.

C7. The observed hidden sign agreement of the joint network at equal CPU is 95.73%. Replacing the attention by uniform weights gives 94.59%. Equalizing SE channels gives 93.43%. Removing the largest decoded term gives 74.43%, against 95.72% removing the smallest. These are functional dependence checks. Neither mechanism skips a forward computation.

C8. Six-world paired t intervals, descriptive. Across the four variants, the timed factorial main effect for SE is +1.627 percentage points [0.497,2.756] and for attention +0.158 [−0.176,0.491]. Neither fixed-sample interval excludes zero. Timed accuracy is highest for the simple empirical moment, 85.19% vs 82.89% for SE only. The expectation of an ideal response sign on a noisy label is .85. Values just above it in finite samples are possible.

C9. Audit per-world seeds, support sign, mean absolute coefficient mass on true edges, normalized-field partition and Hausdorff distance (distance 2 assigned if no cuts). The equal-time moment recovers three regions in all six. The joint model uses four or five in all six. Preserve that failure. Timed totals 8.998 to 9.001 process seconds per method, with unequal numbers of samples.

C10. All 72 fit counts and parameter fingerprints, interventions and segmentation records reproduced. Direct, both and moment are passed as algorithms for new fits at matched end-to-end cost. SE-only added as a secondary check before new fits. None of the evidence demonstrates recovery of anonymous identities or optimal latent coordinates.
