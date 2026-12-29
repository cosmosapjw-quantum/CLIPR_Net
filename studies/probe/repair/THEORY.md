# Recovering a missing partner and checking a proposed repair

## R1. Question

After a declaration of withdrawal, can one learn a replacement with one committed binary answer per tick and one delayed correctness bit? Condition on one stationary region during each phase. The alarm is an input to this experiment. Its timeliness and purity are separate questions. Compare support recovery, successful promotion, erroneous promotion, labels and products. All scores and signs are dimensionless.

## R2. Starting results

The prior operators in `studies/blind/readers/fit.py` (World, drain) and `studies/blind/identity` motivate the signed product statistic and the delayed outcome. Parent revision 47af0613bde7306fa654c289a08319b519cf8a8f used equal-strength pairs. Here the response coefficients change. Hoeffding (1963), [Theorem 2, Eq. 2.6](https://www.cs.rpi.edu/academics/courses/spring06/random/hoefding.pdf), applies to the independent rows for each fixed bounded statistic. Dependence between different products within a row is allowed by the union bound. The fixed-sample validation used below follows the conditional paired binomial argument [reviewed here, section 2](https://cran.r-project.org/web/packages/exact2x2/vignettes/exactMcNemar.pdf). We derive its one-sided form directly.

## R3. Inputs and hypotheses

X contains eight named independent fair signs. The previous votes h are the products (01,23,45), initially positive, in simulation coordinates. Permute these names randomly in every independent trial. Replace a uniformly selected weak vote by a randomly signed pair of the two spare identities, or keep the old law. The estimator knows neither the pairs, the retired vote, nor the sign. The structured estimator assumes disjoint pairs, an old cardinality of three, and at most one weak replacement. Each row has a fair public r independent of X. The binary mean is
$$m=.72\,\mathrm{maj}(h_1,h_2,h_3)+.18h_1+.06r.$$
The old answer and any comparator are binary. Only one answer d is emitted, yielding C after two ticks. The sign Y=d(2C−1) is available then since the choice does not affect the outcome. Board play need not satisfy this. A pure noise control sets m=0 after the alarm.

## R4. Alternatives

Dense relearning takes the three largest absolute empirical pair moments among 28, with estimated signs. Structured relearning ranks the three previously discovered votes by held-out signed correlation, retires the smallest provisionally and retains two anchors. If these overlap, fall back to dense. The four remaining identities give six possible edges. Compare measuring all six, probing one cyclically, and selecting one using posterior information. A proposal must beat the frozen old predictor on fresh reports. Under a stable law there may be nothing to repair.

## R5. Derivation

The identity maj(a,b,c)=(a+b+c−abc)/2 gives signed moments .54,.36,.36 on the true edges and zero elsewhere by parity. For n independent rows the probability of any error in dense signed support is at most
$$56\exp(-n\times .18^2/2).$$
Indeed a strict uniform error below .18 preserves both sign and ordering across the support boundary. With correctly fitted old votes the retirement step after a change compares two positive means to zero. Its failure probability on b independent pilot rows is bounded by $3\exp(-b\times .18^2/2)$ by three one-sided inequalities. These bounds can exceed one for short runs.

When the two retained anchors are correct and one is the strong vote, the remaining edge influences the answer only on their disagreement G. It has probability 1/2. Conditional on G, each unused edge product U satisfies
$$E[U Y\mid G]=.72\sigma\,1\{U=U_*\}.$$
Independence of the four free signs from the retained signs eliminates the strong additive term. With k such rows, gated dense signed recovery fails with probability at most $12\exp(-k\times .36^2/2)$. For a single probe, retain only the sign Z=UY and the gate event. Choose its index before using the four free signs or either anchor's orientation. For hidden signed hypothesis j, let $p_{ej}=P(Z=+1\mid e,j,G)$ equal .86 on the corresponding positive edge, .14 on its negative, and .5 otherwise. Only this coarsened channel is used even though raw inputs contain more information. Let q be the posterior over twelve signed candidates. Maximize
$$I_e=H(\textstyle\sum_j q_j p_{ej})-\sum_j q_j H(p_{ej})$$
with Bernoulli entropy H in nats, then multiply q by the observed likelihood and renormalize when Z arrives. The scores use identical unit probe costs. Numerical ties are assigned to the first candidate within $10^{-11}$ nats of the highest information, or within $10^{-11}$ in probability when selecting the final posterior mode. This optimizes one-step information for a uniform initial prior and the assumed channel. It gives no theorem on minimum wall time. A misidentified anchor or the noise control invalidates that channel.

## R6. Independent challenge and validation

For a true replacement, the old and correct majorities differ with probability 1/4, requiring disagreement of anchors and disagreement of two independent third votes. On these rows the .18 and .06 terms average out against the new sign. A correct challenger wins with probability .86, giving overall improvement .25(2 × .86−1)=.18. An equal increment would fail if a new sign were correlated with the anchor orientation. The candidate must be frozen before validation. For a stationary independent validation stream, let D denote disagreement and p denote candidate success conditional on D. Its gain equals P(D)(2p−1). Under nonpositive gain, if P(D)>0 then p≤1/2. Among the first 20 fresh disagreements, at least 15 successes reject against the upper binomial tail. A cap of 128 decisions yields no promotion if 20 are unavailable. This fixed count makes no repeated peeking claim. The test remains valid for misidentified anchors because the candidate and incumbent are fixed. With zero disagreement there is no task improvement. Replaying discovery rows for approval breaks the independence argument. A rejected candidate leaves the repair unconfirmed.

## R7. Checks before simulation

Direct evaluation gives 434 dense rows or 85 gated disagreements as sufficient for each individual 5% bound. They are conservative and do not give an overall 5% guarantee for the entire pipeline. The uncapped binomial power at .86 is .9493272607. Five unanimous successes would give .4704270176 power. Twenty disagreements need 80 decisions on average at a 1/4 disagreement rate, before delay. The oracle old and new success probabilities after a change are .725 and .905.

## R8. Scope of inference

Validated positive gain does not prove the exact graph. Record both metrics. The fresh fixed-count test gives conditional error control for one attempt only. Further attempts would require a new error allocation. Evaluate false approval under pure noise and selection bias from reusing training reports. A stable-law challenge also checks spurious changes. Computational economy must charge both comparison and search work.

## R9. Computational contract

Recover old votes from 512 fresh examples. Use 48 further pilot rows for the structured methods. Count pilot rows inside each post-alarm budget n in {64,128,256,512}. Dense search uses all n. Drain delayed queues before switching stages. After the n rows compare on up to 128 fresh rows, with the old predictor as an internal comparator only. Keep a single emitted answer r throughout this diagnostic, including validation. Product accounting counts 28 per dense search row, three per pilot, two per gated inspection plus 6 or 1 on disagreement, and active comparison costs. The common initial fit is separate. Fixed seed, 4,096 independent trials and matched input streams. Exact finite-state checks must recover the oracle figures in R7.

## R10. Decision and continuation

Test all methods at each size. Compare informative selection with cyclic acquisition at the same evidence capacity, include a compute-rich direct estimator, and check repeated-fit bias on the noise control. Only the integrated experiment can address elapsed end-to-end savings or failure rate of the alarm. This calculation conditions on its occurrence.
