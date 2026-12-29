# C. When a diagnostic is selected, which probability law applies?

## R1. Scope

Consider one homogeneous region and one testing epoch. At each tick commit one sign d=r, then receive only C=1[d=Y] before the decision two ticks later. The independent fair sign r is a fallback. The answer does not affect Y. All inferential procedures below retain *one* diagnostic success bit per arrival. They can recover it as B=1[g=d(2C−1)] with a cached sign g. Emitting d and retaining a sign are distinct actions. There is no second label. The oracle calibration in this node is separate from any fit or time comparison.

## R2. Foundation

The argument in [Kaufmann, Cappé and Garivier (2016), lemma 1](https://jmlr.org/papers/volume17/kaufman16a/kaufman16a.pdf) lower bounds expected log likelihood by the divergence of a decision event. Here we count released reports in a coarsened filtration. [Howard et al., Sec. 2.3, Ville's inequality](https://arxiv.org/pdf/1808.03204) controls crossing of a nonnegative supermartingale over time. Below we verify the required conditional means directly. The single-sign projection and the timing convention come from studies/blind/limits/THEORY.md, R3–R7. The previous numerical calibration for full reversal does not transfer to replacement.

## R3. Observable law

Every tick independently draw eight fair object signs and r. Write a=X0 X1, b=X2 X3, c=X4 X5, f=X6 X7. Under the null, E[Y|X,r]=.72 maj(a,b,c)+.18a+.06r for Y in {−1,1}. Under H2 replace b by f, under H3 replace c by f. Under a control flip negate b instead. A fixed diagnostic sign g agrees with Y with probability (1+E[gY])/2. Since maj(a,b,c)=(a+b+c−abc)/2, a has success .77 throughout all these worlds. The fixed weak signs have nominal success .68 each. A replaced sign has .50, and a flipped sign .32. All computations below discard the sign products and r after forming B. Current features, the choice between them and all bits in transit cannot be used as additional conditioning information unless the likelihood itself is changed.

## R4. Candidate tests

Arm j in {2,3} denotes b or c. For the predictable policy choose an arm before current features, based only on earlier released arm/bit pairs and deterministic scheduling. Alternate deterministically, or focus on the larger likelihood with every fourth dispatch reserved for alternating exploration. Compare a strongest-only observer, a fixed weak arm, and a tempting current-input selector. In the last policy, if b=c use their common sign. If they disagree take the sign opposing a, before seeing Y. The success of this selected report will be scored both incorrectly and with the selection rule integrated out.

## R5. Evidence and observation cost

Let p=.68 and q=.50. Each arm's wealth starts at one. Multiply the selected arm's wealth by q/p on B=1 and (1−q)/(1−p) otherwise, leaving the other unchanged. Under the simple null the conditional mean multiplier is one because each arm was chosen before its outcomes or its features. More precisely, consider the filtration in **issue order**, revealing the current B only after all earlier Bs have been revealed. The delayed policy is predictable for this larger filtration, and the actual reports form a prefix of it at every calendar time. With no missing or reordered reports, the lag only cuts off the last two observations. No conditioning on pending features is allowed in this proof. No multiplier is applied to an in-flight answer.

Write W=(W2+W3)/2. At the first crossing W≥1/α or any fixed end, E0 W=1 by summing conditional mean increments on survival. Hence the probability of a false alarm at *any* time is at most α by passage to increasing horizons. W is also the exact LR for a uniform prior on the identity of the replaced weak arm. This is family control for the global null in one epoch. To assign a particular arm with a per-family guarantee one can instead require Wj≥2/α and union bound both arms. New regions and resets require fresh error allocation, e.g. conditional level α/[k(k+1)] for epoch k≥1. This gives no estimate of the unknown change time.

Under Hj, only its own arrivals contribute expected information I=kl(.5||.68) nats per bit to the known-j ratio. The log ratio at a bounded stop has expectation I E_j N_j by conditioning each increment on previous outcomes and its selection. The data processing inequality applied to the event of alarm gives

    I E_j N_j ≥ kl(1−β || α),    α+β < 1,

if alarm probability is at least 1−β under Hj and at most α under H0. Thus the time must accommodate those arrivals and the other paid probes. With α=β=.05 this requires ≥38.1837 informative arrivals in expectation. This is a necessary condition for the compressed channel. If raw signs, r, joint prediction correctness, or contextual scores are retained, the joint evidence must be recomputed. In particular keeping both d and C can make the compressed bound inapplicable if used with the diagnostic features.

## R6. Adversarial check

For the current-input selector g=(b+c−a+abc)/2. Its null success is Pr(b=Y,c=Y)+Pr(b≠c,a≠Y)=(1+.36+.36+0)/4 + .5(.05)=.455. The second term uses maj=a on disagreement. Under H2, E[gY]=(.36−.54)/2=−.09 again. Negating b gives the same mean by the polynomial expansion. Consequently the unconditional success channel of this rule is blind to all three changes. If the monitor nevertheless uses p=.68 and q=.5, its mean null log multiplier is positive. This failure occurs *even before seeing Y*. With the actual channel distributions, the LR is one. Conversely fitting a correct nominal mean for a fixed sign does not validate a selector that examines its present features.

## R7. Arithmetic check

An independent hand reduction to the 16 configurations of a,b,c,f, integrating r out, gave (a,b,c,g) success vectors (.77,.68,.68,.455), (.77,.50,.68,.455), (.77,.32,.68,.455) under null, replacement of b and flip of b. I=0.06940120144 and kl(.95||.05)=2.64999508125. Full object enumeration and an absorbing count recursion check these reductions separately.

## R8. Scope of calibration

For fitted predictors, use a frozen region and sign rule, a separate independent calibration sample of size n and one-sided lower bounds pL,j on nominal success. For example, subtract sqrt(log(2/δ)/(2n)) from each sample mean, giving simultaneous validity with failure at most δ by Hoeffding and a union bound, even on paired samples. If pL,j≤q abstain from betting that arm. Otherwise using pL,j in place of p makes the nominal multiplier have conditional mean at most one for true p≥pL,j, since q/pL,j < (1−q)/(1−pL,j). Spend α−δ for monitoring to keep unconditional error ≤α. A calibration fit that shares current outcomes or a heterogeneous region whose covariate mixture drifts can violate this condition. The numerical oracle experiment uses known rates and makes no claim about an uncalibrated online model.

## R9. Algorithm and comparison

Record the sign of the selected diagnostic, d, arm and delayed C, consume before the next two-tick dispatch, update only on release. In a vectorized simulation continue hypothetical sampling past alarm solely to measure first passage, censor the restricted mean at 258 decisions. Use 256 arrivals from onset at the first decision. A fixed probe has log wealth k log(q/p)+(n−k)log((1−q)/(1−p)) after k successes in n arrivals. Drop crossing states at each time in a forward binomial recursion. The single-arm controls spend α directly. The predictable two-arm policies share it by the mixture above. With no response from the strongest channel the correctly calibrated likelihood stays one.

## R10. Freeze

Use 16,384 independent paths per law, shared across policies, report counts and restricted means, compare fixed-channel simulation to recursion within .02 and check the exact first-passage law by short path enumeration. Confirm symmetry for the replacement of either weak sign. Test changes at onset, matched-null false alarms, and selector miscalibration. No global optimality, timing advantage or power guarantee for fitted gates follows. Deliver numerical checks and runnable sources here.
