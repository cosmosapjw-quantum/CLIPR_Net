# C. Minimum evidence under a hidden reversal

## R1. Question

If object pairing and context boundaries are unlabelled, what evidence can justify withdrawing a fitted predictor, and how can its return be detected? The lower bound is per observed decision channel and separating event. It is independent of the method fitting the representation. Separate extra outcome labels, extra evaluations of a relation, and elapsed decisions.

## R2. Mathematical antecedents

Use the stopped likelihood argument underlying Kaufmann, Cappé and Garivier (2016), Lemma 1, https://jmlr.org/papers/v17/kaufman16a.html. The two-sided test is an instance of sequential probability ratio testing (Wald and Wolfowitz 1948, doi:10.1214/aoms/1177730197). Unknown change times instead require a change detector, e.g. the reflected log-likelihood sum reviewed by Veeravalli and Banerjee, https://arxiv.org/abs/1210.5552. All statements needed below are derived directly. No optimality theorem for neural adaptation follows.

## R3. Observation contract

Each sample contains eight independent fair signs x with stable object identities in a permuted order. A public coordinate z selects a hidden matching. Three disjoint pair products, each times an unknown sign, are independent fair signs, so their majority s is fair even conditional on z. A fresh fair cheap sign r is independent. The binary target has conditional expectation a*s+.2*r. The alternatives fix a=+.7 and a=−.7 for all samples in the tested homogeneous region. The context can be a learned cell, as long as new examples have a fixed conditional law there. Fresh observations are independent of past reports given the hypothesis. One binary answer e is emitted. The correctness bit C arrives before the decision two ticks later. The gate has no current x unless explicitly charged for retaining a projection. There is no label for another action. Because the answer cannot affect Y, Y=e*(2C−1).

## R4. Competing observation channels

With no access beyond (z,r,C) and e=r, the success rate is .6 in both states by conditional symmetry of s. These records have exactly zero distinguishing information. A cached sign d computed from x and the cell, independent of r, has q=P(d=s). On paid calls d may be the full predictor. On skips it may be a compressed witness evaluated instead. The signed outcome can be compared with d even when e=r. Set H=d*r, B=1[d=Y]. Multiplying the conditional mean by d gives P(B=1 | H=h)=.5+.1h+a(q−.5), since H is fair independent of d*s. Discarding H gives b=.5+.7(q−.5) under nominal and 1−b under reversed. Agreement cases are informative when testing a specified reversal, even though choosing either answer has the same loss on them. A correctly recovered signed edge has q=.75 by enumerating the remaining two edge signs. An independent distractor has q=.5. A retained witness costs computation, even when the number of extra outcome labels is zero.

## R5. Lower bound and equality case

For withdrawal event A require P_nom(A)≤α and P_rev(A)≥1−β, α+β<1. In the history up to a stopping decision, factor the joint likelihood into predictable action and release kernels. Policies and public inputs have the same kernels under both hypotheses. Their log ratios cancel. Each released report contributes its conditional KL divergence in expectation under reversal. A pending report contributes nothing before release. Conditioning the likelihood ratio on the final binary event and applying convexity gives

    sum_t E_rev[KL(release_rev || release_nom | past)] ≥ kl(1−β || α).

Here kl(u||v)=u log(u/v)+(1−u)log((1−u)/(1−v)), in nats. For a finite horizon there are no integrability issues. The unbounded test below has finite mean and bounded increments, so its stopped sum follows by truncation. For constant conditional information I and expected released count N, NI≥kl(1−β||α). Multiple channels add their conditional contributions only when counted in arrival order. Two predictions compared using the same label must be treated jointly. In particular one cannot add a witness and its full reader as independent experiments. Under a fixed per-report information cap I this yields a necessary count, not generally an attainable one.

With only the symmetric B channel, let p=b>.5. Add +1 for each error and −1 for each success. Stop on first arrival at ±m, declaring reversal at +m. The log likelihood ratio is the walk times λ=log(p/(1−p)). It equals exactly ±mλ at stopping. Under reversal, if w is the probability of the wrong boundary, then 1=(1−w)exp(−mλ)+w exp(mλ) by change of measure. Hence w=1/(1+exp(mλ)) and by symmetry the nominal error is the same. The expected drift is 2p−1 per released observation. A run of 2m identical steps in the needed direction has fixed positive probability in each disjoint block, so the exit time has a geometric tail. Taking expectations of the stopped walk gives

    E_rev N = m*(1−2w)/(2p−1) = kl(1−w||w)/kl(p||1−p).

The lower bound is attained for these attainable errors in this restricted channel. Interchange the two signs for recovery. With lag two, issue every other tick to have no pending reports and pay exactly N calls, deciding at zero-based tick 2N. Issuing every tick until the release triggers stopping decides at tick N+1 and costs N+1 calls because one is still pending. With ordinary paid predictions this is no extra label cost.

## R6. Unknown change and blind spots

For a suspended gate with no x projection, the zero-information result means a return and permanent reversal can coexist with identical records indefinitely. A learned cell mixing different local laws can average to q=.5 and lose all evidence even when the local signs are deterministic. In particular pooling equal opposite drifts destroys detectability of a sign channel. A scheme selecting only H=+1 cannot use the marginal formula b. If a cheap test admits samples for which the other two edge signs both oppose d, then all admitted d predictions oppose s despite q=.75 marginally. Such selection requires a conditional model. A reversal of a single component has a different likelihood from a global sign reversal and can leave a single witness unchanged.

## R7. Exact arithmetic and horizon

With a perfect sign and m=3, p=17/20. The error is 27/(4913+27), and mean released count is 3*4886/(4940*.7). At p=.5 there is zero information. A fixed window of length T with lag two contains at most T−2 within-window reports when tested before its final decision. A report sampled at t=0 is first usable at t=2. For an unknown onset use the reflected walk S'=max(0,S+step). In nominal operation exp(λ times an unreflected partial sum) has mean one for each fixed starting time. Stopping it at the first crossing of m or a finite horizon and applying a union bound over at most T starts gives a false withdrawal bound min(1,T exp(−mλ)). A single false-alarm probability at one known start must not be reused as a guarantee for repeated resets.

## R8. Decision rule for this check

Use a perfect sign and a single correct signed edge as two reference channels. Compare calendar detection under thinning and delays. Choose the smallest positive integer m giving a finite-horizon nominal first-alarm probability at most .05 over 256 decisions by exact recursion. Require failure of m−1. This is a minimum threshold within the chosen reflected family, not a universal threshold. Retain the exact two-sided bound separately from this monitor.

## R9. Numerical recipe

Enumerate all 256 public sign configurations, both cheap signs and both possible labels with exact rational weights. Check channel probabilities, joint likelihood information and selection bias. Solve the tridiagonal two-boundary equations for mean paid count and wrong-boundary probability independently with rational arithmetic. Check short horizons by exhaustive release strings. Use a finite-state recursion for first reflected crossing from score zero, under nominal and reversed laws for 16 and 256 decisions. For recovery compare full evaluations sampled at rates 0, 1/4, 1/2, 1, and a witness every tick. Confirm by a separate chronological delayed simulation.

## R10. Frozen acceptance and outputs

Verify equality of rational answers, agreement of the information formulas within 1e−11, the first safe threshold in each channel, zero information with the fallback alone and failed detection under no rechecks. The independent simulation uses 32768 paths and a fixed generator, with discrepancies reported and a diagnostic tolerance of .015 for crossing probabilities. Retain unfavorable outcomes. Use only aggregate data. Do not reassign this ideal check to an actual trained reader.

### Pre-execution refinement of R5–R10. Cost of erasing context

For a fixed alternative localized to a measurable interval J of probability μ, let the paid correctness probability be p>.5 uniformly before change. Let it become 1−p on J and remain p elsewhere. If z accompanies the bit, the joint divergence per new observation under reversal relative to nominal is μ kl(1−p||p), by conditioning. If z is erased the mixture success probability is p−μ(2p−1). Its divergence is kl(p−μ(2p−1)||p) = μ²(2p−1)²/[2p(1−p)] + O(μ³). The quadratic term follows by differentiating kl(u||p) twice at u=p. The difference of the two divergences is the mutual information of z and the bit under the changed law, since the nominal bit is independent of z. In a panel of T fresh decisions with lag two, at most max(T−2,0) reports from the interval of time can contribute. Hence retaining z permits information linear rather than quadratic in small interval mass, at fixed observation protocol. This statement compares access to a public coordinate with deleting it. It does not supply J to an algorithm. If K contiguous intervals on a finite grid are scanned, a union bound over candidate events contributes a log K term to a sufficient likelihood threshold, possibly with a further correction for onset times. Correlation across events need not be small. For an example check p=.85 and interval masses 1, 1/2, 1/4, 1/16, 1/64, 1/256, and compare the exact divergence gap with an independent mutual information formula. No power or optimal discovery guarantee for a fitted cell is inferred.
