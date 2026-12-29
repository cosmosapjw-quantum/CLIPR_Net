# Testing a retained vote even when its neighbours change

## R1. Question

How can one test any of three current signed edges without presuming that either other edge is sound? Count false accusations of a still-valid role, alarms before the change, and timely detection through a two-tick feedback channel. This is a calibrated stress experiment on a frozen graph. No claims about the error rate of a fitted selector or performance after re-entry follow directly.

## R2. Inputs

The binary channel follows [the earlier calculation](../../probe/limits/THEORY.md), sections R3–5. Use the crossing inequality of [Howard et al., Lemma 1](https://arxiv.org/pdf/1808.03204) and compare the unnormalised restart in [Shin, Ramdas and Rinaldo, eqs. 27–28](https://arxiv.org/pdf/2203.03532). Average run length and the probability of any false alarm differ. Here finite mixtures use explicit initial wealth, including for starts in the future.

## R3. Conditioning and null

The calibrated interval has independent mass 1/3. Within it the eight signs and r are independent fair signs on each visit. Each edge is the signed product of two disjoint members. Given current law g, the sign Y has mean .72 maj(g) + .18 g1 + .06 r. A fixed incumbent edge h_j tests E[h_j Y | past, visit] >= m_j for m=(.54,.36,.36). These values follow by expanding maj(u,v,w)=(u+v+w−uvw)/2. They still hold if any other edges are replaced by disjoint pairs and the tested edge retains its signed role. A weak vote promoted to strong remains inside its lower-bound null. A demoted strong vote loses its claimed response even when the endpoints do not change.

## R4. Three comparisons

Let b_j=.36 sum_(k!=j) h_k + .18 h_1 1[j!=1] + .06 r. This predicts Y with h_j integrated out under the incumbent law. For a coefficient s, use

    L_j(s) = [1 − m_j h_j (Y − s b_j)] / (1 − m_j²).

L_j(0) is the binary hit likelihood ratio for disappearance against the incumbent. The other term uses the old peers as a control variate. Compare this marginal test with a 50/50 mixture of entire tests at 0 and s*=(.5,1,1), plus a faster uncalibrated restart using s* alone. Powers of two and the coarse coefficient grid are design choices.

## R5. Proof

Because b_j uses only other object signs and r, E[h_j b_j | past, visit]=0 under *every* law here. Thus E[L_j(s)] <= 1 conditionally on the issue history before signs and given the visit, whenever that edge's null holds. Positivity follows from m_j(1+|b_j|) <= max(.54×1.78,.36×1.96)<1 for s in [0,1]. A nonvisit contributes one. In particular stale peers can affect power but cannot invalidate this expectation. The score uses no extra answer.

For each coefficient, mix 64 products with start ticks a=0,...,63, putting 1/64 on each. Before a start its product equals one. Mix the two coefficient processes once at the same weights for each edge. Each resulting wealth is a nonnegative supermartingale starting at one under that edge's null. Stopping at the first threshold crossing or any finite horizon gives crossing probability at most 1/60 for threshold 60. Taking the increasing horizon limit and summing over the three edges controls any false accusation of a continuously valid role at .05, even if the other roles already failed. A role null holding only until a predetermined change is protected through the last old-law issue. A fresh epoch or new region needs its own allocation. Neither trial-specific start selection nor repeated free restart is covered.

The issue filtration in this proof reveals each full observation in order after a pre-feature scheduling decision. Actual released feedback exposes that prefix two ticks later. A cached answer d and its returned correctness C give Y=d(2C−1). No pending labels enter the products or clock. This is a probability over all prefixes, without conditioning on a selection using the current signs.

## R6. Failure cases

In a full redraw with new edges (0,4),(1,5),(2,6), the dominant test at s=1 has *negative* expected log growth despite zero true correlation. In contrast the marginal test has positive drift. Mixing products at equal weights loses at most ln 2 nats relative to either process at every time. It covers loss of trust in a previously useful residual subtraction. The guarantee fails if b uses the tested pair itself, e.g. b=h gives a spurious null gain m/(1−m²) at s=1. Correlated signs, learned interval errors or training on the evidence can also destroy calibration. A validated lower bound can replace m if its positive factor and the zero conditional control mean are independently established.

## R7. Discriminating calculation

For replacement by the untouched disjoint spare pair, h is fair and independent of (Y,b). The mean log multiplier is

    −log(1−m²) + .5 E log[1−m²(Y−s b)²].

At s=0 this gives the Bernoulli divergence kl(.50||(1+m)/2). Over the coarse grid s=0,.25,.50,.75,1, enumerating 512 input signs and both labels gives maxima .204621 nats at .5 for the dominant and .097149 at 1 for a weak role. Corresponding marginal gains are .172373 and .069401. This also motivates using different subtractions for different roles. These are quantities per local observation, independent of controller training.

## R8. Scope

This calculation improves the expected *log* evidence for one replacement. A finite-time hit rate improvement does not follow algebraically. Dividing log threshold by drift ignores crossing overshoot, censoring, the prior over starts and the inactive region. An alarm tests a response and does not identify a new graph. The primary comparison is first passage before return. No edge is protected from being tested.

## R9. Implementation contract

For issue t update the active sum A=(A+1[t<64])L. Total wealth is (A+max(63−t,0))/64. The faster control computes S=max(1,S)L with threshold 10. Test thresholds on receipt at t+2. Output maj(h) once per issue. First receipt at the threshold is the alarm time. Count an in-change hit only in [a+2,a+H), so a pending old-law alarm cannot receive change credit. Misses and premature first hits get cost H in restricted mean delay. The first hit of each edge is tracked separately.

## R10. Frozen checks

Use 8,192 shared paths, uniform onset a in 0,...,63, and duration H=16,32,64,128. Nested prefixes of a persistent change suffice up to each endpoint. Evaluate all three continuously, including after a different edge alarms. Keep stable, dominant/weak replacement, weak inversion and complete redraw. Verify null means by enumeration, mixture recursion by explicit products, and first-passage probabilities by a separate count recursion for a fixed start. Carry only the scoped alarm construction into comparisons with neural adaptation.
