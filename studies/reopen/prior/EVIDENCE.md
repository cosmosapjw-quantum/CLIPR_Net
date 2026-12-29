# Conditional recovery of signed relations

## C1. Acceptance

Use the same released outcomes under five priors and three prefix lengths for each change. Require all finite counts, exact ranking comparisons, explicit marginal checks and a difference smaller than 2e-16 in fresh probabilities. The criterion for support exclusion is algebraic. No claim about online speed, CPU parity or error control is inferred from this node.

## C2. Data

The response in studies/probe/trial/run.py task() at 32b434a032f9ed1416b60ed4bc5d8317a8df2133 is reproduced on independent rows within a known affected segment. The prior experiment uses named signs, marginalizes the private nuisance sign in inference, and recovers Y using the one delayed correctness bit. The incumbent emits the same prediction for all five offline analyses. Every candidate is scored using the same rows.

## C3. Arithmetic

catalogs() identifies each unordered signed triple with sorted weak edges by absolute index. observations() delays correctness by two ticks. likelihoods() encodes counts of 95,77,23 in base 33, with the count of 5 determined by n. It ranks exact products times 34 or 10114. The only rounding involved in selecting an estimate is the random uniform used to break ties. A shared uniform indexes the ordered set of posterior modes. evaluate() uses the analytic independent-row probability in THEORY.md R6.

## C4. Execution

One NumPy process, 32 trials per working block, 3072 trials for each change family, independent PCG64 seeds 758503 and 758504. Prefixes 8,16,32 reuse releases. Profiles are conditional diagnostics. An exhaustive search at each release would be costly. Each block accumulates a packed count per graph over 32 arrivals and evaluates ranks only at the three checkpoints.

## C5. Products

prior.py constructs both candidate and test catalogs, samples one test graph uniformly per trial, simulates observations and emits results.json. Each pair contains the sample mean and its sample standard error over trials, with paired differences formed before taking either statistic. Exact requires the signed dominant in the correct role. Support ignores role. Dominant scores the signed dominant alone, overlap asks for a nonempty intersection of signed edges, near counts membership in the 34-graph neighborhood. Accuracy averages the exact prospective majority success under the true graph.

## C6. Regression

An exploratory run put 100 plus a signed int8 mean before the int64 nuisance term. In NumPy 2 this can wrap 190 to −66. Discarded that output. The generator now adds the int64 term first and checks that every threshold lies between 4 and 196. verify.py additionally checks incumbent-independent reconstruction and a fresh success rate of .905 to within .005 over 131072 simulation rows.

## C7. Conditional results

All entries are percentages. The final column is the average exact population accuracy of the estimated majority, measured on fresh X and Y. Each row contains 3072 independently generated trials.

| Change | Arrivals | Prior | Exact with role | Signed set | Dominant | Any overlap | In neighborhood | Accuracy |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| one | 8 | locked | 15.40 | 15.40 | 68.16 | 100.00 | 100.00 | 70.75 |
| one | 8 | neighbors | 40.82 | 40.82 | 78.16 | 100.00 | 100.00 | 77.40 |
| one | 8 | open | 1.27 | 2.86 | 22.46 | 59.51 | 4.30 | 59.01 |
| one | 8 | mixture | 40.82 | 40.82 | 78.06 | 99.84 | 99.77 | 77.37 |
| one | 8 | informed | 79.46 | 79.46 | 90.92 | 100.00 | 100.00 | 85.73 |
| one | 16 | locked | 24.58 | 24.58 | 68.16 | 100.00 | 100.00 | 73.75 |
| one | 16 | neighbors | 73.63 | 73.63 | 94.53 | 100.00 | 100.00 | 85.15 |
| one | 16 | open | 18.78 | 31.93 | 44.17 | 85.97 | 24.15 | 72.17 |
| one | 16 | mixture | 72.30 | 72.30 | 93.07 | 98.86 | 97.85 | 84.59 |
| one | 16 | informed | 94.01 | 94.01 | 97.82 | 100.00 | 100.00 | 89.24 |
| one | 32 | locked | 31.45 | 31.45 | 68.16 | 100.00 | 100.00 | 76.40 |
| one | 32 | neighbors | 93.95 | 93.95 | 99.45 | 100.00 | 100.00 | 89.36 |
| one | 32 | open | 61.85 | 79.98 | 74.58 | 99.12 | 65.17 | 86.13 |
| one | 32 | mixture | 93.62 | 93.62 | 99.32 | 99.90 | 99.61 | 89.26 |
| one | 32 | informed | 99.12 | 99.12 | 99.84 | 100.00 | 100.00 | 90.33 |
| redraw | 8 | locked | 0.00 | 0.00 | 0.00 | 13.15 | 100.00 | 51.61 |
| redraw | 8 | neighbors | 0.00 | 0.00 | 5.76 | 19.11 | 100.00 | 52.38 |
| redraw | 8 | open | 1.27 | 3.19 | 21.58 | 56.97 | 0.20 | 58.85 |
| redraw | 8 | mixture | 0.36 | 0.98 | 11.69 | 30.99 | 73.89 | 54.39 |
| redraw | 8 | informed | 1.50 | 3.97 | 23.50 | 62.17 | 0.00 | 59.73 |
| redraw | 16 | locked | 0.00 | 0.00 | 0.00 | 19.89 | 100.00 | 52.71 |
| redraw | 16 | neighbors | 0.00 | 0.00 | 8.33 | 30.11 | 100.00 | 53.86 |
| redraw | 16 | open | 18.46 | 31.90 | 42.29 | 85.29 | 0.07 | 71.88 |
| redraw | 16 | mixture | 16.11 | 28.19 | 38.41 | 79.52 | 15.10 | 69.87 |
| redraw | 16 | informed | 20.77 | 35.58 | 43.82 | 87.30 | 0.00 | 73.18 |
| redraw | 32 | locked | 0.00 | 0.00 | 0.00 | 28.48 | 100.00 | 53.93 |
| redraw | 32 | neighbors | 0.00 | 0.00 | 12.40 | 46.26 | 100.00 | 56.01 |
| redraw | 32 | open | 62.08 | 80.57 | 74.51 | 99.09 | 0.00 | 86.19 |
| redraw | 32 | mixture | 61.85 | 80.31 | 74.22 | 98.89 | 0.75 | 86.07 |
| redraw | 32 | informed | 63.64 | 82.36 | 75.00 | 99.32 | 0.00 | 86.63 |

## C8. Precision

Mixture minus uniform global search, in percentage points with one paired Monte Carlo standard error. The two generators reverse the usefulness of transfer. This contrast does not charge for online detection.

| Change | Arrivals | Exact with role | Signed set | Accuracy |
|---|---:|---:|---:|---:|
| one | 8 | +39.55 ± 0.90 | +37.96 ± 0.91 | +18.36 ± 0.26 |
| one | 16 | +53.52 ± 0.91 | +40.36 ± 0.91 | +12.42 ± 0.26 |
| one | 32 | +31.77 ± 0.84 | +13.64 ± 0.63 | +3.13 ± 0.15 |
| redraw | 8 | -0.91 ± 0.17 | -2.21 ± 0.27 | -4.46 ± 0.17 |
| redraw | 16 | -2.34 ± 0.27 | -3.71 ± 0.34 | -2.02 ± 0.14 |
| redraw | 32 | -0.23 ± 0.09 | -0.26 ± 0.09 | -0.12 ± 0.03 |

## C9. Independent arithmetic

For a separate simulated stream, verify.py re-evaluates every graph by literal products of integers using the median of three votes. All five modes, ties and complete candidate orderings agreed at each of the three prefixes with the packed implementation. It checked 4096 population accuracy identities by averaging over all 256 inputs, plus 131072 independent-row delayed releases with the answers inverted. The incumbent-independent reconstruction matched. The empirical accuracy of the true signed majority was 0.9044418335. The verifier shares catalogs and the generator, so this checks arithmetic and semantics within one implementation family.

## C10. Reproduction and limits

In this directory run the following with Python 3.12 and NumPy 2.x.

    OPENBLAS_NUM_THREADS=1 python -B verify.py
    OPENBLAS_NUM_THREADS=1 python -B prior.py

The second command compares the complete result with results.json whenever present. The SHA256 of that record is 5438c7f61e2439ce484a0a015391fbc9a61d0a0cb823130f96f89b5d46eb4f8f. The reference environment used Python 3.12.16 and NumPy 2.3.5. Hard support rules can exclude truth forever. Finite prior odds restore eventual access, with a substantial cost at eight arrivals under complete redraw. The guaranteed comparison of correct-prior versus mismatched-prior modes concerns average role-labeled recovery. Its reported values carry sampling error. Detection, duration and latency remain separate questions.
