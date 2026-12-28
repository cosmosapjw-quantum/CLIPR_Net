# When is an omitted reply worth examining?

These are finite mathematical controls. They do not assert that the hidden law of search outcomes in a particular game is known.

## Decision model

1. R1. Work in root utility units in [0,1]. A two-ply evaluator compares a current move against the best alternative with its replies frozen. Strict crossing means a move led strictly and now loses strictly. Keep a separate tie convention.
2. R2. A reply can lower only its parent's worst-case evaluation at a fixed horizon. With current restricted value u, competing maximum m and response value v, crossing occurs exactly if u > m > v. The relevant direction points downward in root utility. In the replying player's signed convention v must first change sign and then be normalized.
3. R3. The value of an isolated correction is the positive part of m minus min(u,v) when u is the incumbent. It equals the integral of the tail below m. Repeated observations of related replies overlap. The maximum of fixed nonnegative gains, evaluated per hidden state before averaging, is a monotone submodular set function. Re-evaluation and posterior switching need not have this property.
4. R4. With all responses restored, root a loses d_a. The true shortfall of keeping a compared with rival b is d_a−d_b−(u_a−u_b). The sign can reverse even for a genuine crossing in the restricted model. A best-opponent label is different from a game outcome under a named policy.
5. R5. Condition on the affordable record before paying to inspect. Fix incumbent and rival. Hidden continuation scores Q_a,Q_b are computed in a common frame. Set X=Q_b−Q_a. Include shared costs in both policies, and account for the value of displaced computation through a direct comparator.
6. R6. Let E mean delivery before expiry and Z be the record then available. The score gain of acting on the probe instead of keeping a is the expected timely signed gain on switches less the missed incumbent utility. Coupling of usefulness and lateness is part of the joint law.
7. R7. Weight the timely law by |X|. Under this probability the sign of X becomes a binary classification problem. Its average conditional guessing probability is exp(−H), with H the conditional min-entropy in the averaging convention. Maximum timely incremental gain is E[1_E |X|] exp(−H) − E[1_E (−X)_+]. Subtract the excess error of an implemented decoder on this weighted law.
8. R8. Subtract the best no-signal choice on the same timely subpopulation to isolate information. If the record omits nothing about the sign under the weighted law the gain is the smaller signed mass. If the same sign remains optimal at every receipt, the information premium vanishes. M=0 covers ties and total failure.
9. R9. Compare complete plans under identical time and work limits. An immediate baseline is an accounting origin. Its return cancels in the difference against the direct computation, including that computation's own deadline failures. A separate charge per unit of excess work must not duplicate the opportunity cost.
10. R10. Fix the finite controls before implementing. Incumbent is 1 in three of four states and has value theta in the other. Challenger gives one half. Probe tells the state class perfectly. Expiry is one in sixteen. Test two values of theta with independent timing and one theta with mirrored timing associations. Test redundant exact observations, complementary noisy observations, a misleading true crossing, and independent enumeration of all binary decoder choices.

## Validation

From the parent of this directory run

    python -B -m reply_info.decision
    python -B -m unittest reply_info.test_decision

All reported identities and thresholds use fractions. Exponentials of negative min-entropies are stored directly as exact guessing probabilities.

## Implementation and checks

1. C1. In decision.py, encode a finite probability law by the jointly distributed mass, on-time flag, returned evidence and two utility values. Validate rational ranges and unit total mass.
2. C2. For each timely receipt collect separate positive and negative masses of the signed difference. Obtain the Bayes switching rule by selecting the heavier direction. No assumption of independent delays enters.
3. C3. Implement isolated interval crossing and severity. Test the strict inequality and tail-integral formula on all 75 ordered score triples in the five-level grid, including ties.
4. C4. Verify that restoring a reply to the rival can turn an apparent improvement of 1/4 into an actual loss of 1/2. Check declining marginal rescue on all 625 four-score grids for a fixed rival.
5. C5. Independently enumerate binary policies on each of 46,656 probability laws with four equiprobable cases. One anchor case has incumbent value one, challenger zero, a timely answer and evidence zero. The other three cases each have 36 possible combinations of timing, evidence and three-level action values. Verify the score, information premium and both-sided upper bound in every case.
6. C6. Hold the reversal signal, probability and independent expiry rate fixed. Exact incremental scores are 9/128 and −3/128 for the two severity settings.
7. C7. At incumbent low score 5/16 move the late mass between the two classes. Exact gains are −2/128, −1/128 and 2/128. Also test a majority direction with negative mean payoff, total expiry and ties.
8. C8. Verify the pair gain 1/72 with independently noisy warning signals and zero individual gains. Exact duplicate observations yield 1/8 jointly and 1/8 individually. Compare both by exhaustive policy evaluation.
9. C9. Serialized exact rational results in evidence.json and checked regeneration byte for byte. Eight standard-library tests passed. No scores or timing observations from real game play are used here.
10. C10. The self-contained English section in reply.tex passed a separate two-page REVTeX XeLaTeX layout check with no unresolved references or overfull boxes. The combined paper requires its own layout check.
