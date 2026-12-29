# If no pair is sacrosanct, what should the old graph be worth?

## R1. Scope

An ideal observer knows the old graph, the instant of a change and which context it affects. It receives n independent rows from that context. How much can it learn if uncertain which, if any, of the old pairs survive? Compare a locked pair of relations, reopening any one relation, reopening the entire graph, and a soft mixture. This experiment isolates prior support from error in detecting onset. It does not measure online reaction time.

## R2. Reuse and source

At revision 32b434a032f9ed1416b60ed4bc5d8317a8df2133, studies/probe/trial/run.py task() sends the object signs to the reader, while a fair independent sign r also influences the label. studies/probe/repair/THEORY.md R5 uses two correct retained votes. We remove that premise. Adams and MacKay, [Bayesian Online Changepoint Detection, Eq. (1)](https://arxiv.org/pdf/0710.3742), average predictions over uncertain run lengths. Here we condition on one known length and integrate over possible structures instead. Our old and new structures can be dependent, so we do not invoke their independent-segment model as a guarantee.

## R3. Conditioning

Eight named signs X are independent and fair. A graph comprises three signed disjoint unordered pairs with one distinguished dominant and two exchangeable weak pairs. The old graph is (01,23,45) with positive signs, without loss for the symmetric priors by vertex relabeling and sign recoding. Call its signed votes a,b,c. For any graph g with votes u,v,w, a single binary outcome has mean
$$.72\,{\rm maj}(u,v,w)+.18u+.06r.$$
The reader does not get r. It emits one answer d and obtains correctness C after two ticks. The data consist of released signs $Y=d(2C-1)$ and X only. Because the action has no effect, d does not enter the conditional likelihood. Every candidate shares the same outcome.

## R4. Alternatives

Let G be all graphs. A locks a as dominant and b as weak. N permits any one slot to be replaced by any signed pair on the four free vertices with the other slots fixed. Both include the old graph. The open prior is uniform on G. A soft prior is half uniform on N and half uniform on G. Test generators replace one randomly chosen old vote with the spare 67 pair of random sign, or draw a new graph uniformly subject to sharing no unsigned old edge. The informed reference gets the generator type and its true distribution. None of the others receives the type. Compare posterior modes of the role-labeled graph.

## R5. Prior support and price of transfer

There are 420 three-pair matchings by choosing six names and one of 15 partitions. Signs and the dominant give $|G|=10080$. In A the four free names permit 12 signed edges. Distinct one-slot changes cannot coincide, so $|N|=1+3(12-1)=34$. Excluding each old edge removes 45 matchings, each two-edge intersection adds six, and the triple removes one. The complete redraw family has $(420-135+18-1)24=7248$ graphs. The spare-pair change family has six.

Marginalize r. Write $m_g=.72\,{\rm maj}(u,v,w)+.18u$. For released rows i the posterior is proportional to
$$\pi(g)\prod_{i=1}^n (1+Y_i m_g(X_i))/2.$$
If $\pi(g_*)=0$, the true graph cannot become the posterior mode. Thus A permits exact recovery in at most one third of the spare changes, and neither A nor N permits exact recovery after a complete redraw. For the soft prior a graph outside N beats a given graph in N iff the log likelihood advantage exceeds $\log((10080+34)/34)=5.695315357$ nats. This is a finite evidence price. Under the true law its expected advantage over fixed h is n times the mean conditional Bernoulli KL divergence from h. Positive divergence follows from uniqueness of pair moments $.54,.36,.36$ with their signs by parity. For positive prior everywhere, independent stationary observations, and fixed finite G, the strong law therefore implies eventual exact recovery almost surely. This does not ensure recovery in a short segment.

## R6. Decision versus graph

Posterior mode minimizes conditional zero-one loss for the role-labeled graph since success conditional on the record is its posterior mass. Only the informed mode has the correct prior for each test, giving an average upper reference for this particular loss. A plug-in decision majority ignores dominant role. For candidate f the fresh expected accuracy under g is
$$1/2+(.54S_u+.36S_v+.36S_w+.36S_6)/4.$$
Here $S_e$ is zero if the true edge is missing, otherwise the product of true and proposed signs. $S_6$ is zero for unequal unions of vertices and the product of all six edge signs otherwise. Indeed the majority equals half the sum of the votes minus half their triple product. Distinct parity monomials are orthogonal. Consequently a wrong dominant can yield exactly the optimal .905 accuracy. Distinct matchings with no common edge but the same six names can still reach .59 or .41. Decision quality need not measure structural recovery.

## R7. Preliminary arithmetic

Counts of the four possible likelihood factors (95,77,23,5)/100 have 165, 969, 6545 compositions at 8,16,32 rows. Their ranks including both mixture weights fit in 16 bits. Enumerating compositions and ranking arbitrary-size integer products avoids near-tie ambiguities. A posterior excluding the old graph at all costs would fail under stability, a case this known-change experiment does not target.

## R8. Decision rule

Assess feasibility by paired structural outcomes, dominance, any overlap and fresh accuracy. Report the chance of a full redraw getting trapped in N under the soft prior. An advantage on one regime cannot justify a universal preference across hazards. The lower bound on hard-prior error applies only to estimators confined to those supports.

## R9. Numerical contract

Use 3072 independent trials per generator, common random rows and tie uniforms for all policies at each prefix. Use all 10080 graphs for global and mixture searches. Score the signed set with and without its dominant role. Estimate contrasts by differences within trial, report Monte Carlo standard errors. Check the likelihood ranking against direct integer products, and accuracy against the explicit distribution on all 256 X. Delays are counted by release, so the first 8 decisions cannot use 8 released labels.

## R10. Handoff

Provide exact finite rankings and a seeded sample of conditional experiments. Transfer the principle of finite prior odds into online tests. The known interval, old graph, fixed prior and access to exhaustive enumeration are privileged conditions. They do not constitute a same-time comparator, an alarm or a confidence certificate.
