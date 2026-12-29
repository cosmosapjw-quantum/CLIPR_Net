# Q. Can board features predict a hidden reply ordering?

## R1. Observable question

Given a side-relative board and coordinates only, return one scalar per square, before seeing which two candidate moves will be compared. No marked stones, pair identities, nominated moves, evaluator scores, reply counts, game labels or search traces enter the encoder. The binary reader compares two logits once. Test whether route-dependent binding adds useful context beyond a convolutional baseline, a graph neighbourhood and dense self-attention. Positions are historical. There is no game-strength or individual change-point claim.

## R2. Relevant precedents

Sabour, Frosst and Hinton (https://arxiv.org/abs/1710.09829, equations 1–3 and procedure 1) use vector votes, a normalized squash and agreement. Modify their construction by normalizing the number of positions, adding a learned role prior, and lifting the resulting role vectors to each square. Hu et al. (https://arxiv.org/abs/1709.01507, §3) motivate global pooling for channel control. Vaswani et al. (https://arxiv.org/abs/1706.03762, §3.2) give scaled attention, Gilmer et al. (https://arxiv.org/abs/1704.01212, §2) describe message passing and He et al. (https://arxiv.org/abs/1512.03385) describe residual learning. These motivate model families only. The outcome is an archived score comparison.

## R3. Assumptions and derivation

For each position sample two distinct playable shortlisted squares i,j independently of score values, randomize their order, and fix the comparison once. For a move k let Q4(k) be its minimum over the first four recorded replies (include moves with at least four actual replies). Let Qall(k) be its minimum over all replies when available. Train only on the Q4 ordering. A tie uses one independent fair coin fixed for this position. Use a common tie coin in the full audit. The experimental binary target is a function of sealed records, unaffected by the answer, so a decision d in {−1,1} and one bit c delayed two steps reveal Y=d(2c−1). This identity would fail for many live moves. No answer for the other candidates is observed. Score the already sealed decisions against Qall only after the test.

## R4. Competing designs

All readers use four public planes (own, other, normalized row and column) on both games. Use convolution plus a residual block, a graph with two rounds of mean messages on the eight adjacent offsets, a dense Transformer with two heads, a convolutional capsule network, and two separate variants of that network adding channel recalibration or dense self-attention. No ranking heuristic is embedded. Neighbourhood and geometry are inductive biases. Expose the dependency of the fitted capsule scores by replacing learned gating with its spatial or channel mean or by removing the lifted features in separate tests. A gate that is nearly uniform or unused has no demonstrated focusing effect.

## R5. Role calculation

Let h_i be a 12-component convolutional descriptor of square i. For each of three latent roles k predict four-component votes v_ik and scalar prior logits b_ik. Take c_ik=softmax_k(b_ik), s_k=sum_i c_ik v_ik/sqrt(N), with N the number of squares. Squash to V_k=||s_k||s_k/(1+||s_k||²). Add v_ik dot V_k to each b_ik and recompute c,s,V once. The field is sum_k V_k tensor e_k where e_k is the role index vector. Lift it by the local mixture sum_k c_ik V_k. A shared nonlinear head on h_i and this lift produces a logit f_i. The unqueried field is computed without i,j selection. A binary answer comes from the sign of f_i−f_j. The logistic objective for this scalar learns projected rank order, not calibrated absolute minima. Adding a common offset cannot change it.

## R6. Negative controls

A pure prior on input order is useless in expectation because the order is randomized independently. Report both classes, ties, strict accuracy and all-label accuracy. If the retained inputs were exchangeable across moves, all comparisons would be fair. The maximum gain from predicting true order over guessing is at most half the nontie frequency. A graph with uniform mean neighbours cannot distinguish oriented neighbourhoods without auxiliary coordinate information. Dense soft attention and channel scaling do not skip work. A lift can collapse when mixtures are constant. Changes in accuracy under test-time intervention are sensitivities rather than proof of causal semantic roles.

## R7. Small checks

For logit vectors (−1,0,2) and (3,4,6) the six ordered strict binary comparisons match. With two equal minima of −0.1 and hidden decreases 0.01 and 0.25 an uninformative tie becomes a definite preference. With Q4=(0.4,0.3) and Qall=(0.1,0.25), even the perfect partial prediction is inverted. When three role logits coincide, each weight is 1/3, so a lifted vector is identical at all squares. Arbitrary distinct output scores can remain possible through the local path. No binding advantage follows from high total accuracy alone.

## R8. Admission

Primary endpoints are test accuracy on Q4 at matched total CPU time by game, and the paired difference of convolutional capsules against the residual CNN. Secondary endpoints include accuracy under full minima, CNN with capsules against graph and Transformer, gating sensitivity and the equal-update control. Report descriptive means and seed differences. The four runs per game share the same boards. Do not count seeds or games as independent samples of possible games. No claim of crossing from the static task into live play.

## R9. Frozen inputs

Use Quartz 362a7d2b6ce46e55cade003a487def94212961b7 and studies/context/games/quartz_roles.py to pin both manifests, files and rule identities. Derive side-relative grids from the eight fit and eight reference blocks of each game. Remove repetitions within and across sets by canonicalizing under the square symmetries. Exclude pass moves and boards without two eligible choices. Fit on all retained calibration positions and test against the disjoint reference positions. Evaluators may overlap. Retrospective data only. Fix one query per board for every model and every repeated visit.

## R10. Freeze before implementation

One CPU thread, four paired seeds per game, one batch of 16 committed decisions per update, Adam learning rate 0.003, fresh order each pass. Two ticks elapse before releasing delayed comparisons, using a batch drain at update. Repeat training for a common 40 updates and separately target 1.4 process seconds per seed including model setup after warm-up, sampling, forward, backward, update and all primary held-out predictions. Previous time deviations carry within reader and game. No synthetic padding. Exclude decoding the common static archive and secondary post-hoc diagnostics. Require aggregate timing within 5% of target to label it matched. Report actual elapsed and CPU costs, sizes and counts. Record count replay, model and decision fingerprints and all failures. No selection of a best seed or checkpoint.
