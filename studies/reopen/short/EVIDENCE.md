# Evidence for tests of every retained role

## C1. Target

Compare the marginal test and an equal mixture with a residual test, both at family error 0.05, on the same observations. Also run an aggressive restart at threshold 10. The latter has no family error guarantee. The scope is one known region with correct calibration. The baseline for the two weak votes is the single-epoch calculation in studies/probe/limits, extended to all three roles and a mixture over 64 possible starts.

## C2. Mapping

In alarms.py, votes forms the three disjoint pair products, law returns the conditional mean multiplied by 100 and factors implements R4. The detector sees cached signs, visit indicator, answer and released correctness. Only the environment sees the replacement identity, onset and unreleased sign. In simulate, three methods share the same committed answer and the very same correctness. This experiment compares alarms, with predictions left unchanged after alarm.

## C3. Numerical representation

The integer cutoff 100+mu lies in [4,196]. The uniform is an integer from 0 to 199 inclusive and signed arithmetic uses at least 16 bits. Thresholds are tested directly on binary64 products. Even the conservative bounds 0.05 to 3 per factor for 189 releases keep the products in range. Longer deployments should use log sums. step recursively adds exactly one new possible start before updating while t<64.

## C4. Bounded execution

Use one CPU process. The small grid over signs runs first. Then generate all five laws with seed 712873 and common random numbers. There are 8,192 paths per law and 191 ticks per path. Only prefixes before return enter each timed detection score. Indicators for roles which stay valid throughout are recorded over the full 191 ticks. Read the saved JSON after generation completes.

## C5. Execution

In this directory with Python 3.12.16 and NumPy 2.3.5 run

    OPENBLAS_NUM_THREADS=1 python -B alarms.py
    OPENBLAS_NUM_THREADS=1 python -B check.py

Both exited 0 in sequence. The script overwrites alarms.json. An earlier checker invocation during generation could not yet read the results file. No change to simulation or tolerances was required.

## C6. Software checks

The two-entry queue asserts issue and arrival times. The independent checker compares all per-horizon count differences with paired discordances, verifies delay bounds on raw totals, checks corrected multipliers against a separate integer-sign expression to absolute error below 2e-15, and requires explicit product and recursive means to agree within 1e-12. The 6% null smoke test in check.py is a conservative check for gross implementation failures. The analytical bound remains 5%.

## C7. Scientific checks

For each tested role, 360 oriented and signed arrangements of the other two roles were checked on all 512 sign inputs. All 1,080 nominal response identities and the three zero-control identities are exact integer equalities. Across the five laws and five coefficients, grid checks stable-edge normalization within 2e-13. The full redraw uses the edges (0,4),(1,5),(2,6). The log drifts are nats per visit.

## C8. Reading the finite experiment

For each law and method in alarms.json, divide stable_any by 8,192 for the probability of at least one false accusation among continuously valid roles. For a change of H ticks use timely_any for the number of paths detecting at least one changed role in time and timely_all for all changed roles. Divide total_capped by 8,192 for the restricted mean time to a timely first hit, in calendar ticks, counting otherwise missed or early paths at H. The maximum binomial standard error is 0.553 percentage points. For a paired change, if G and L count gains and losses, its mean is (G−L)/N and its estimated standard error is sqrt(((G+L)−(G−L)^2/N)/(N(N−1))). Short strong and weak changes must be reported separately. The mixture does not guarantee better detection in every finite window. The faster restart also raises the false alarm rate. No throughput claim follows from this study.

## C9. Independent arithmetic

A rational absorbing count recursion for the weak marginal likelihood with a known start, threshold 60 and 16 local visits agrees with enumeration of all 65,536 paths using production factors to absolute error below 1e-15. A separate scalar JavaScript product over the same paths gives the same probability within that tolerance. The maximum absolute discrepancy of the 64-start explicit product check was below 1e-12. These are independent calculations within the same study.

## C10. Scope and handoff

THEORY.md gives the assumptions and error proof, alarms.py regenerates the machine-readable result, and check.py runs the tests. The source revision is fixed by the containing Git commit. The calibrated test is retained as a reference. An uncalibrated fit, a different context distribution, overlapping signs or new epochs require new justification. The test establishes evidence against a retained response. A distinct decision and fresh evidence are required to attribute a particular replacement.
