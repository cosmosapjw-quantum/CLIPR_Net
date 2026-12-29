# A. Recovering a hidden matching and its region of validity

## R1. Question and observation contract

There are eight persistently named objects. At each decision the reader sees a shuffled list of names and independent fair signs X_i, a real z uniform on [−1,1], and a fair fallback sign r. All are mutually independent before outcomes. Let Y in {−1,+1} have conditional mean a s(X,z)+b r with a=0.7 and b=0.2. Commitment to d releases a correctness bit C at decision index t+2. The simulator draws Y independently of the answer conditional on the inputs. Consequently d(2C−1)=Y including at skips. This last step is invalid when actions change the outcome.

The simulator uses three intervals with cutpoints sampled independently and uniformly in [−.55,−.2] and [.2,.55]. In each interval a distinct matching of three disjoint unordered edges on six of the eight names has independent ±1 multipliers. The hidden sign s is the majority of the three signed edge products. No sample tells the estimator an edge, edge count, cutpoint, interval count or validity label. The empirical comparator does assume that products and a piecewise constant response in z are plausible. This is a reference test on dimensionless variables.

## R2. Reference identities

Use R. O'Donnell, Analysis of Boolean Functions, §1.4, Proposition 1.8, https://arxiv.org/pdf/2105.10386 (corrected edition). For independent fair signs, the product over a subset has expectation zero unless the subset is empty. Two products multiply to the product over the symmetric difference. Their population inner products are therefore zero for different subsets and one for the same subset. We use this elementary orthogonality to derive the specific matching and change test below. The previous study supplied matched pairs and distinguished streams. Here names remain visible but those two inputs are removed.

## R3. Conditions for identification

Assume that object names have a stable interpretation across observations, every adjacent interval has a different hidden signed response, all intervals have positive probability and the public context has local support on both sides of each cut. The amplitudes have known orientation and a is nonzero. Conditional laws are determined almost everywhere on this support. One cannot determine assignment of the single point at a discontinuity from a continuous distribution. The ordinary Hamming distance between binary responses in this document averages over independent fair signs.

## R4. Objects to reconstruct

Compare the latent neural coordinates, the signed response itself, and its 28 quadratic coefficients. Coefficient equality is independent of the order of presentation of the eight names, and of the order and orientation of the unordered edges. Equality of internal neural coordinates is not implied. The coarsest validity partition for the task is equality of conditional responses as functions of X and r. Its maximal contiguous pieces are determined only up to measure zero.

## R5. Identification and a sharp separation

Let h_e=σ_e X_i X_j for edge e={i,j} and σ_e its multiplier. Since

    maj(h_1,h_2,h_3)=(h_1+h_2+h_3−h_1 h_2 h_3)/2,

the last product has degree six, whereas each edge has degree two. Orthogonality gives M_ij(z)=E[Y X_i X_j | z]=a σ_e/2 on a selected edge and zero elsewhere. This recovers the signed support, and discontinuities of M recover the boundaries. At the population level sign(sum M_ij X_i X_j) recovers s. In particular, no vertex alone has a marginal correlation with Y. The nonzero second moments recover the task despite the nonzero sixth-order term in the conditional mean.

For two signed matchings E,F let V(E) denote the six incident names, and τ(E) the product of the three multipliers. The inner product of the corresponding majorities is

    [sum_{e in E intersect F} σ_e(E)σ_e(F) + 1[V(E)=V(F)] τ(E)τ(F)] / 4.

If the unsigned matchings differ and share two edges, their vertex sets differ. Equal vertex sets allow at most one common edge. Hence absolute correlation is at most 1/2 and the sign disagreement probability lies in [1/4,3/4]. Sharing two equally signed edges and changing the third to use a different vertex attains the lower bound. Negating every multiplier in the new matching attains the upper bound. A moved cutpoint over an otherwise unchanged strip of width δ thus alters the latent sign with probability between δ/8 and 3δ/8 under uniform z.

## R6. Failure cases and a lower bound on evidence

If X_0=X_1 almost surely, swapping those names between two edges cannot be detected. With independent fair signs, two opposite pure degree-four products have identical second moments. These require a different observable family. Equal adjacent laws have no identifiable cut. A query-free input process alone carries no information about sign reversal. Even with public z, cuts inside a gap in its support are indistinguishable.

For binary testing of two fully specified laws, let D denote the event of opposite s predictions. On D the probability of Y equalling the first sign changes from .95 to .25 or from .75 to .05 according to r. Averaging the two Bernoulli divergences gives K=.35 ln 57 nats in either direction. Outside D the score laws coincide. By multiplying independent likelihoods and projecting the observations to the decision event, any passive fixed-horizon test of size α and miss probability β, α+β<1, requires

    max(T−2,0) Pr(D) K ≥ kl(1−β || α),

where T counts decisions through the last available report and kl is binary relative entropy. The projection inequality follows by convexity of x log x on each of the two decision sets. Unknown alternatives and unknown boundaries add difficulty. Reweighting examples toward disagreements is a different sampling contract. There are no extra label channels here. Paying to calculate two scores, waiting for released bits and requesting a new observation are distinct operations.

## R7. Analytic checks

There are 8!/(2! 2³ 3!)=420 unsigned matchings and 3360 signed matchings. Changing one edge multiplier negates the majority exactly when the other votes cancel, a probability of 1/2. Perfect sign prediction yields noisy accuracy .85 and the cheap sign .60. For a displacement δ=.2 at the lower disagreement bound and α=β=.05, K=1.415068, the necessary released count is at least ceil(.9 ln 19 / (.025 K))=75, or 77 decisions including delay. For Pr(D)=0 no finite sample separates the hypotheses.

## R8. Admission decision

Test all signed matchings and all sign configurations with integer arithmetic. Verify the sharp separation, absence of one-object effects and counterexamples. Separately measure finite recovery at increasing sample size without supplying profiles, counts or cuts to the segmentation algorithm. Failure to detect a true change is a measured failure. A false positive rate for pure intervals is not a theorem that all changes are localized.

## R9. Computable independent comparator

Split the range into G=128 equal public cells. For a contiguous run I and candidate split L,R at any interior grid point, use gain

    J=(n_L n_R/n_I) ||mean_L(Y X_i X_j)−mean_R(Y X_i X_j)||².

This is the reduction in squared within-run residual after fitting independent means. Ignore empty children. Recurse at the largest J only if J exceeds 2p ln(2p H/.05), with p=28 and H=G(G−1)(G+1)/6 possible triples of endpoints. Conditional on public z, for a truly constant parent each coordinate of the scaled contrast is a centered sum of independent bounded variables with squared weights summing to one. A centered variable with range two has log moment generating function at most t²/2, since its second derivative is a tilted variance bounded by one. Exponential Markov bounds on both tails give probability ≤2 exp(−u²/2). Union over all pH contrasts yields the threshold. This protects pure-run splits only, including data-selected pure runs. A child containing even a short remnant across a cut is not pure.

In each terminal interval threshold absolute coefficients at sqrt(2 ln(2p G(G+1)/(.10))/n_I) and predict the sign of the resulting quadratic score with fallback r at zero. This is a separate simultaneous .05 bound on errors relative to the conditional mean given sample contexts. It uses no edge count. In a pure interval a threshold strictly below .175 makes recovery of every coefficient sign and support exact on that event. It is conservative. A grid creates a nonvanishing floor in cut localization. Neither threshold is a production choice.

## R10. Frozen validation protocol

Use eight independent worlds numbered 42001 to 42008. Estimate from prefixes of 4096, 32768 and 131072 examples. Evaluate 16384 independent observations per world, common across prefixes. Initial commitments use r. Drain the final two bits only after training ends. Score noisy accuracy, reference sign agreement, exact signed graph per example, estimated interval counts and missed or extra cuts. Record maximum ordered cut error only when counts agree. Preserve failures. Use one NumPy CPU thread. Keep this reference separate from matched-time neural comparisons. No external datasets or game outcomes enter this node.
