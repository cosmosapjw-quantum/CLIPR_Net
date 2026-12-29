# A. Numerical evidence for the separation of two rankings

## C1. Acceptance

Reproduce the homogeneous-law calculation in THEORY.md at absolute tolerance 1e−11 nats, including the robust designs. Require exact mass totals, null accuracy, nested information bounds and zero information gain for unrelated products.

## C2. Mapping

The fixed old answer d and perturbed labels in enumerate_channels.law implement R1. The indicator of agreement is c, with d(2c−1) used to reconstruct the delayed binary label in the marginal record. No time-series sampling is needed for a single released report. Conditional information gain in evaluate is the difference of the joint and baseline KL divergences from R4. certify implements the lower and upper games in R8–9. All 28 candidate products are in lexicographic order in channels.json. Change slots in each list are ordered 1, 2, 3.

## C3. Numerical design

Each observation has rational mass (100+Y times the integer percentage mean)/(512 × 200). Aggregation is integer-exact before division. Binary64 natural logarithms and compensated summation produce the main output. Independent decimal formulas use 48-digit precision, including the exact majority expansion for the full state. No grid, fitting noise or asymptotic approximation enters this check.

## C4. Resource and dependencies

The seven laws have 1,024 events each. Compute one null table, then each alternative sequentially, retaining the collapsed results. The independent check consumes the generated file. Both programs require only Python 3.11 or newer with decimal logarithms.

## C5. Reproduction

From this directory, run

    python enumerate_channels.py > replay.json
    python check.py
    cmp channels.json replay.json

The stored computation used CPython 3.12.16. The check reads channels.json and the comparison establishes whether the regenerated output matches it bitwise on the same environment. Different math libraries may vary at roundoff. Do not use optimized Python since assertions are acceptance tests.

## C6. Implementation check

Both Python commands and a comparison via standard input exited 0. Each row summed to 102,400 and all probabilities used in logarithms were positive. Repeated output matched byte for byte. Accuracy of h1 was .77 and h2,h3 each gave .68. The 24 products crossing distinct pairs gained exactly zero nats.

## C7. Numerical findings

Replacement of the second product yielded the following information in nats per report. The third column is additional to d and C, and the fourth is additional to d, C and r.

|Retained product|Marginal|Increment|Increment with r|
|---|---:|---:|---:|
|First|0|.014806|.023896|
|Second|.069401|.019117|.017669|
|Third|0|.057492|.071018|
|New|.066278|.086645|.087951|

The compressed baselines have .131518 and .137818 nats respectively. The full input, r and outcome give .394489. Hence the numbers in each increment column describe distinct alternative compressions of the same report. Summing them would generally give a different quantity.

## C8. Cost sensitivity

For single flips, equal-cost robust marginal sampling among the three old products has probabilities (.172145,.413928,.413928) and worst rate .112322. Doubling only the third cost gives .079440 per cost unit with unchanged draw probabilities. Under equal costs the robust joint rate is .550177 and the separately optimized increment is .113851. For three possible fresh replacements the corresponding marginal, joint and increment optima are .028886, .169822 and .038305. The joint and increment games both use (0,.5,.5) for each family. These normalized costs are illustrative. Timing a trained controller is a separate measurement.

## C9. Independent computation

check.py does not import the enumerator. It uses conditioned means and a 16-state expansion over the disjoint pair signs for the full-input limit. It also checks primal and adversarial inequalities for all six equal-cost games. The 1,026 numeric comparisons had maximum absolute error 3.42e−16 nats. The comparisons include repeated marginal tests in the two branches with and without r. This is an independent calculation within the same study, without an independent replication team.

## C10. Reuse

The diagnostic validates a difference between predicting and monitoring and the dependence on retained evidence. It assumes a named departure family and homogeneous input population. Extending to learned nonstationary alternatives requires fresh calibration. Any policy selecting by current signs must condition on the selection event. The programs and data are research aids.

    SHA256 enumerate_channels.py 92194fc2fe612f3e8e48c2403f43478021d94024c96a198d3c1a3224a25b6b4d
    SHA256 check.py 7ba27424848f904e3cdd06fb605ff65e29d13c6d2503478d3df3c4854c1525a1
    SHA256 channels.json 6f50edd609d252f0887b00154907261fe091ed89f879da616c7b7d3abc38d83b
