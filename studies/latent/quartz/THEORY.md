# Can the public scores tell us when to withdraw a move change?

## R1. Target
At equal cost of one nominated reply to the leading move, compare accepting every resulting change with retaining the original move selectively. This is an archived one-step test of a necessary transfer assumption. Its fitted quantities are scores, with no binary online label or transition to a new game state.

## R2. Evidence
Reuse the eligibility, unique boards and eight folds in studies/context/games/quartz_roles.py, the pinned revision 362a7d2b6ce46e55cade003a487def94212961b7 and the partial-reference identity from studies/bridge/games. The previous study found 30–37 usable switches per seven training folds in Gomoku and 52–61 in Othello. Jolliffe (1982), [A Note on the Use of Principal Components in Regression](https://ideas.repec.org/a/bla/jorssc/v31y1982i3p300-303.html), abstract, cautions that directions with little variance can matter to prediction. Geifman and El-Yaniv (2017), [Selective Classification for Deep Neural Networks](https://proceedings.neurips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html), selective risk and coverage, motivates counting acceptances along with outcomes. Here retaining the incumbent has value, so we sum changes in value over every position.

## R3. Assumptions
Let w1≥w2≥w3 be the three current minima after the initial four replies on each eligible leading choice, with absent data on a later choice handled as in the pinned loader. A single paid reply on the incumbent gives its revised minimum z1≤w1. Change is eligible exactly when z1<w2. Calibration has a second nominee producing z2≤w2. The fit target on eligible rows is the partial gain g=z2−z1. A reader sees only x=(w1,w2,w3,z1). Its use of a learned direction is unsupervised at the projection stage only. No later reply or full minimum enters the reader.

## R4. Competing maps
Retain all, accept every eligible change, accept only for positive training mean, and compare regressions using (a) the leading principal component of x, (b) all four scores, (c) the leading component after subtracting the within-position mean of x, (d) all four offset-removed scores. Use (a) vs always as primary and the others as structural controls. Center features across training positions in every fit. Normalize each projected vector by one scalar, the training root mean squared vector length before component selection. Fit by least squares with unit penalty on slopes and an unpenalized intercept. No test selection.

## R5. Derivation
For an acceptance bit h, reference gain G=R2−R1 and missing decreases Di=zi−Ri, we have hG=h(g+D1−D2). Positive conditional expectation of G is the risk-neutral switch criterion. A positive forecast of g alone justifies switching only if it remains positive after both conditional prediction error and unseen tail difference. Adding a common offset to current and later scores preserves g and G. Orthogonal projection onto the subspace perpendicular to (1,1,1,1) removes that offset. This is an imposed invariance whose usefulness is tested.

## R6. Counterexamples
If features in orthogonal coordinates are (M u,v) with independent fair signs and gain v, the first principal component for M>1 predicts no gain. Likewise with current scores (.8,.7,.4) and z1=.6, the same reader sees both full outcomes (.6,.1) and (.1,.7), giving opposite preferred decisions. Even z2=.7 in both worlds is compatible.

## R7. Lightweight checks
At M=10,20 the first component explains 100/101 and 400/401 of variance while omitting all predictive variation. A rational enumeration of R1 in {.1,.6}, R2 in {.1,.7} gave differences 0,.6,−.5,.1, all compatible with the same observed constraints.

## R8. Admission
The nominal criterion is a positive full-score gain over both fixed controls within each game. A larger proxy score alone is insufficient. Evaluate transfer in both directions separately. Previous aggregate outcomes were visible. No prospective or policy-strength inference follows.

## R9. Observable contract
Fit only switched calibration rows from seven evaluators and test on all retained rows of the excluded evaluator. Repeat training from the other game, still excluding the matching seed. First freeze all actions. Then sum h g, h G, acceptance and positive and negative counts and paired fold changes against always. Report acceptance mismatches after adding a common offset of 0.25 to all four reader inputs as an invariance diagnostic, with eligibility frozen.

## R10. Freeze
All maps and policy thresholds above are fixed before the new scoring run. A single archive cannot establish online withdrawal or its feedback delay. The prior AlphaZero-style ring experiment does not include a paired full-minimum reference to validate this surrogate.
