# A. Which observation can refute a useful prediction?

## R1. Experiment

Fix one homogeneous region. Eight named signs X0 through X7 and a cheap sign r are independent and fair. The three old products are h1=X0 X1, h2=X2 X3 and h3=X4 X5. Let d be their majority. Under the reference law the binary target has mean

    E[Y | X,r] = .72 d + .18 h1 + .06 r.

Under flip j, negate h_j throughout this mean. Under replacement j, put X6 X7 in that slot throughout the mean. Keep issuing the old answer d. The report C=1[d=Y] arrives two ticks later. Select which edge to retain before drawing the current signs. This calculation asks which of several compressed records makes a fixed departure easiest to see. The alternatives and edges are specified only for this diagnostic. No learned algorithm is granted them as true.

## R2. Starting points

The stopped change-of-measure argument in Kaufmann, Cappé and Garivier (2016), [Lemma 1](https://jmlr.org/papers/volume17/kaufman16a/kaufman16a.pdf), distinguishes the numbers of observations from each channel. [Nitinawarat, Atia and Veeravalli, Eq. (13)](https://arxiv.org/pdf/1205.0858) optimize randomized controls against the hardest competing hypothesis from the current estimate. Here all divergences run from changed law to reference, and the change is unknown when choosing a fixed design. Our finite one-step game has no asymptotic sample optimality claim. The parent study's studies/blind/limits/THEORY.md, R3–R6, motivates the delayed report and avoiding duplicate evidence. Its symmetric majority model has been perturbed to break the predictive tie.

## R3. Observation and cost conventions

Let B=dY=2C−1. At release recover Y=dB, possible because Y is binary and action independent. A retained signed edge h therefore supplies W=hY for the marginal channel. In the augmented channel preserve (d,B,h), a joint record. In another version also preserve r. All information rates here are nats per released sample. A stored bit can be computed in advance but does not reveal the outcome early. Sampling at unit rate permits at most T−2 released in-window reports by the last decision of a T-tick window.

## R4. Distinct criteria

Use probability of matching Y to rank individual prediction rules. Given baseline record F and one more record H, charge positive incremental cost c(H) and rank by

    [D(P1(F,H)||P0(F,H)) − D(P1(F)||P0(F))] / c(H).

Factoring the joint likelihood shows that the numerator is the mean conditional divergence of H given F, averaged under P1. It can be positive even if H has identical marginals under both laws. The baseline matters. With F=(X,r,d,B) every old and new product is a deterministic function of F and the gain is exactly zero. Any remaining advantage must be in computation, compression or statistical estimation. Repeatedly comparing proxies with one Y does not create independent outcomes.

## R5. Direct derivation

Write b=E[dY], m=E[hY], and a0=E[dh]. Write K(u,v) for binary KL with probabilities (1+u)/2 and (1+v)/2. All means are dimensionless. For an old edge a0=1/2. The majority identity d=(h1+h2+h3−h1 h2 h3)/2 and orthogonality of fair sign products give nominal b=.81 and m=(.54,.36,.36). The single-edge accuracies are thus (.77,.68,.68). For a flip of coordinate j the old and new majority disagree exactly when the two unaltered signs differ. For independent replacement the new sign also has to differ from the old one. Their mean products are therefore 0 and 1/2 respectively. The .18 term contributes −.09 or 0 if coordinate 1 flips or is replaced, and .09 if coordinate 1 survives. The changed m_j is its negative for a flip and zero for replacement. Other m_i remain fixed.

Let A=dh. Then P(A=a)=(1+a a0)/2 and

    E[B | A=a] = (b + a m)/(1+a a0)

since AB=hY. Simultaneous sign reversal of all four disjoint products, r and Y keeps (A,B) fixed and makes d fair on each event. For the three old edges and the new disjoint edge the full KL of (d,B,h) is therefore

    J = sum_{a=±1} (1+a a0)/2 · K((b1+a m1)/(1+a a0),(b0+a m0)/(1+a a0)).

Keeping r changes this to the average with both conditional means shifted by +.06 or −.06 according to dr. Apply the same averaging to the baseline K(b1,b0). Products crossing distinct disjoint pairs are independent fair signs even conditional on the four pair products, hence add zero. The new disjoint product has a0=0 and its marginal m changes from 0 to the nominal coefficient of the replaced product. This is an oracle comparison if the new partner is known.

## R6. Complementary checks

The absolute mean never exceeds .96, so both labels have positive probability for every state. The augmented gain is nonnegative by convexity. Removing sign identity while retaining only hY yields K(m1,m0) and cannot use the preceding joint calculation. Keeping (h,Y) instead yields the same marginal divergence by sign symmetry. When the predictor is an actual full function of X, the observer can know d while discarding its constituent signs. Only the compressed history gives an edge a nonzero additional information value. Choosing an edge based on current X changes the sampling law and requires a conditional recalculation.

## R7. Discriminating check

For replacement 2 the analytic means give b1=.45. The marginal edge divergences are 0, .069401 and 0 nats to six decimals. Baseline information is .131518. The three gains are .014806, .019117 and .057492. In particular h3 is unaffected but is the best extra old product for distinguishing this change. Conditional on opposition between h3 and d, h1 and h2 must both agree with d. Replacing h2 now gives the opposing vote a chance to overturn d. The marginal accuracy of h3 by itself has missed that change. Retaining the actual new edge would give .086645 nats beyond the baseline.

## R8. Decision and limitation

The example proves separation under stated alternatives and compression. It does not identify a universal diagnostic edge. If all three single flips are possible, let M[j,i] denote the chosen divergence for change j and retained old product i. For fixed sampling probabilities q and costs c, maximize min_j (M q)_j / (c · q). Setting time shares u_i=c_i q_i/(c · q) gives the linear game with payoff M[j,i]/c_i. In the edge-only game M is diagonal with positive entries k_i. Every guaranteed rate t requires q_i ≥ t(c · q)/k_i. Summing with weights c_i gives t ≤ 1/sum_i(c_i/k_i), attained by q proportional to 1/k_i. Here the rate changes with cost even though the optimal sampling probabilities do not.

## R9. Optimal augmented design and certificate

At equal cost, take q=(0,1/2,1/2) for the three possible flips. The first row of J gives .885158 and the last two give (.504909+.595444)/2 each. The equal mixture of rows 2 and 3 bounds every fixed policy above by the largest column under that mixture. Column 1 gives .529958 and columns 2 and 3 give .550177 each, meeting the preceding lower bound. The same mixtures certify increment-only optimality after subtracting the baseline separately in each row. Three single replacements are checked separately. Cost refers to the whole record when J is used and to extra observation when increment is used. No design is called optimal across adaptive policies.

## R10. Numerical contract

Accumulate all eight-sign, r and Y events with integer masses. Compare to the conditional formulas including r, verify marginal and joint channels separately, include all 28 products and the full-input limit. Verify feasibility and equality of the upper and lower game values within 1e−11 nats. Use a separate reduced-state check and decimal logarithms. The next empirical question is whether a fitted observer can attain useful reductions in decision delay or cost under unknown faults.
