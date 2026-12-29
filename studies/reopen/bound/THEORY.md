# What can a short disruption identify?

## R1. Question and contract

A relation previously treated as stable may be wrong. How much of the new structure could even an observer who knows the change time infer by the last affected decision? We consider a fresh random law in a known region. The result is a prior-average bound, with no computation restriction. The learner in a stream typically has less information. We report an upper limit for a single guess at one time, and for pooled coverage over affected visits. Either may count abstention as a miss. A first hit at any time or success conditional on issuing a guess is a different event.

## R2. Inputs and literature

The experiment reuses the vote law and lag from the 29 December 2026 diagnostic study (CLIPR_Diagnostic_DAG_KO.md, section A, and CLIPR_Diagnostic_Relations_EN.tex, subsection “A trained system with unknown partners and boundaries”). The previous 64-tick example replaced one weak vote by a signed product of the two unused names. We also consider independent redraw and sign changes. Region mass is fixed at one third here. The conversion of estimation success into a binary test follows [Vazquez-Vilar, Tauste Campo, Guillén i Fàbregas and Martinez, Theorem 1, equations (13)–(15)](https://arxiv.org/pdf/1411.3292). We use specific auxiliary distributions, so the resulting bounds can be loose. The calculations for these distributions, the delayed averaging and the rounding estimate below are direct derivations.

## R3. Random variables

Eight independently redrawn fair signs form X at each visit. A constant hidden state H for the disruption gives three disjoint pairs and their signs. Write h_i for each signed pair product and label the dominant pair 1. A separate fair sign r is observed. Set

    d = majority(h_1,h_2,h_3)
    μ = .72 d + .18 h_1 + .06 r
    P(Y=y | H,X,r) = (1+y μ)/2 ,   y in {-1,+1}.

Errors are conditionally independent. The observer makes one sign prediction a at each tick. Since the response distribution is action independent, correctness C delivered before deciding at tick t+2 gives Y=a(2C−1). Reusing Y across hypotheses adds no observations. We grant access to all X and r even if the implementation stores a subset. Reports outside the interval and region contain no information on H. The old law, onset, region and its mass are known. Actions, prior data, any computation and independent private randomness remain available. All likelihoods are dimensionless, logs natural unless in bits.

## R4. Recovery targets and genuine alternatives

There are 8!/(2!³ 3! 2!)=420 unordered disjoint matchings. An independent uniform draw with replacement gives 3,360 signed graphs G and 10,080 full states (G, dominant). Each signed dominant edge occurs equally often among 56 possibilities. Revealing G first leaves a three-way role test. For a restricted redraw, the original unsigned graph and role are kept, and each original sign independently survives with probability one half. Exact recovery of the retained subset then has eight equiprobable answers. A second restricted case replaces one of the two weak votes uniformly with either orientation of the unused pair, giving four answers. In these restricted cases give the observer the old state. Neither experiment enforces a change in every slot.

The distinction matters. Under the independent full redraw the chance of retaining zero old signed edges is 1−9/56+3/280−1/3360 by inclusion-exclusion. Each given edge, pair of edges or triple has inclusion probability 3/56, 1/280 or 1/3360 respectively. Guessing “keep none” can often recover that mask without identifying the new graph.

## R5. Finite-observation bound

For n delivered relevant reports let P be the joint law of H and the transcript, and Q retain the prior, all exogenous inputs and response-free random choices but replace the relevant response model by one independent of the unknown answer. In the role test condition on the revealed graph. For an event A of a correct guess from M equiprobable answers, Q(A)≤1/M even with an adaptive observer. Use the likelihood ratio L=dP/dQ for the *full* state and transcript, including any nuisance label. Then, for every g≥0,

    P(A) = E_Q[(L−g)1_A]+g Q(A)
         ≤ E_P[(1−g/L)_+]+g/M.
    B_n(M) = inf_{g≥0} { E_P[(1−g/L)_+]+g/M }.

The prior and unchanged parts of the data cancel. The LR for one relevant visit is (1+y μ)/(1+y ν). For full redraw and hidden signs set ν=0. For the three-way role test use ν=.72d+.06 sum_i h_i+.06r. For a single weak replacement set ν to the mean of the four candidate μ at the observed inputs. These last two choices use the same fixed one-visit mixture at each visit. They preserve independence of the auxiliary transcript and the answer. They need no posterior update.

For any fixed truth in a given family, the LR factors under P have the same distribution by permutation and sign symmetry, and are independent across visits. For ν=0 the possible magnitudes |μ| are .96,.84,.60,.48 with masses 3/8,3/8,1/8,1/8. Conditional on magnitude m the ratio is 1±m with probabilities (1±m)/2. The other laws follow by enumerating signs. Dominant-edge recovery is bounded by both the 56-way test and the three-way test with G revealed. Full-state success also implies success on G and on the dominant role.

## R6. Checks on identification and limits

At n=0 the result is 1/M. At n=1 any binary output gives at most 2/M success on a uniform target, conditional on fresh inputs independent of that target. All probabilities lie in [.02,.98]. The likelihood ratio has E_P[1/L]=1. For the uniform full redraw, the one-report information in bits is H₂(.53)−E H₂((1+|μ|)/2) because the hidden signs balance the two vote terms at fixed X and r. This is an upper bound per additional report by conditional independence and entropy subadditivity, with H₂ the binary entropy. It does not assert independent information gains after marginalizing out H.

In population, majority equals (h₁+h₂+h₃−h₁h₂h₃)/2. Orthogonality of distinct products of fair signs gives pair coefficients ±.54 on the dominant edge, ±.36 on the other two and zero elsewhere. Thus these parameters have a population identification rule. An observer knowing G already knows the optimal decision d because .72>.18+.06. Its success is (1+.72+.18/2)/2=.905 without knowing which edge is dominant. With no reports or prior correlations in a full redraw, r alone achieves .53 and is optimal. Good decisions can precede exact recovery.

## R7. Delayed observations and numerical check

For tick t=1,…,T with iid affected-region mass p, the number of delivered reports from that region since onset has law Binomial(max(0,t−2),p). The current visit is independent of this count. Average B_n under this law at t=T and across t uniformly. The latter bounds a ratio of expected counts over streams, with every affected visit weighted equally. It need not bound a mean of per-stream ratios. The attached calculation enumerates all previous-edge survival masks, response atoms, and small-sample exact likelihood products, then evaluates T=16,32,64,128. Its companion evidence record gives numerical checks.

## R8. Interpretation

The result is an upper bound for each stated observation law. An independent unrestricted draw, sign-only uncertainty, and an isolated weak exchange represent distinct priors. Comparing the ceilings alone cannot prove an advantage of any learner. A return to a known previous law, a proposal built from correlated training worlds, or a redraw forced to exclude particular matchings has its own conditional prior. Conditioning a detector evaluation on having raised an alarm also changes the sample. No impossibility claim for such cases follows.

## R9. Computable lemma

Let W=1/L and discretize each positive inverse factor on adjacent points exp(kδ), choosing weights to preserve its mean. For the product W′, E[W′ | all factors]=W by independent rounding. Convexity of (1−gW)_+ in W yields an upper approximation for every g. To bound its gap, write Z=W′/W. A factor rounded from w to endpoints a,b has relative variance (w−a)(b−w)/w² ≤ sinh²(δ/2). Hence

    0 ≤ E[(1−gW′)_+ − (1−gW)_+]
      ≤ E[(1−Z)_+] ≤ sqrt((1+sinh²(δ/2))^n−1)/2.

The middle inequality holds pointwise as an upper bound on the difference for any gW≥0. The last follows from mean one and Cauchy–Schwarz. The same uniform gap bounds the infima. Sort rounded W increasingly, accumulate w P(W′=w) up to budget 1/M and take the fraction of the crossing atom that exhausts this budget. The cumulative P mass so obtained gives the piecewise-linear minimum at g=1/w. All supports are retained. The bound concerns discretization in exact arithmetic. Floating-point evaluations have separate numerical checks.

## R10. Reuse

The executable stores last-decision and pooled bounds and a rounding allowance. These outputs can serve as reference values only under their declared prior. To handle dependence among regions or previous laws, condition on the public history, use its conditional prior in Q(A), and recompute the visit model before comparing.
