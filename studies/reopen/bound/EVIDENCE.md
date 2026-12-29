# Finite-window evidence

## C1. Question and acceptance

Evaluate a single-guess success ceiling in probability units. Check n=0…3 against exact rational calculation up to the grid allowance plus 10⁻¹². Check both probability sums and the delayed effective counts. Compare two resolutions within their respective one-sided error allowances. The baseline at n=0 is 1/M. Every ceiling is a prior average.

## C2. Mapping

The diagnostic DAG, SHA-256 74ff1693024bb88b67e78f63476a86653dafe79a4a3f6147aa91092b95a02d00, and the accompanying English source, SHA-256 45878c70896e4adf3c69e7c453f1f2be3340c91e7c7756294b4d96a18a8e4e34, supply the vote law. In limits.py, atoms maps each one-visit experiment to its inverse LR law, bounds implements R5 and R9, contract takes the tighter implied bounds, visits supplies R7, and evidence averages last and pooled limits. The uniform draw, fixed region mass and known onset are explicit study assumptions.

## C3. Numerics

Exact rational atoms precede double-precision convolution with no tail cut. The exponential grid spans the full range from the smallest to largest reachable rounded log inverse LR. The grid width is 0.002 in natural-log units. At n=126 the one-sided rounding allowance is below 0.00562. This does not bound looseness from choosing a particular reference law Q. The JSON stores probability estimates to nine decimal places. Use upward rounding with an additional numerical margin when quoting a ceiling.

## C4. Execution

One CPU process enumerates the signs, forms three conditional bound tables, mixes over the count law and writes deterministic JSON. A separate process verifies small finite cases and recomputes aggregated bounds at double the mesh width. No random seed, fitted model, accelerator or remote data are required. With a fixed number of atoms and horizon T, dense grid convolution uses order T²/δ arithmetic and T/δ working space.

## C5. Runnable commands

Run in this directory with Python 3.12.16 and NumPy 2.3.5 for the recorded environment.

```sh
OPENBLAS_NUM_THREADS=1 python -B limits.py > limits.json
OPENBLAS_NUM_THREADS=1 python -B check.py > checks.txt
```

## C6. Implementation checks

The initial timing wrapper tried an unavailable external time executable. The actual run used the shell keyword. The main program completed with exit status zero. It checked total probability and total weighted inverse LR at every step to 10⁻¹¹. The check program separately enumerates exact products and the delayed binomial mass. All assertions ran through the final grid comparison. The maximum absolute change was 0.000038633 in probability units. Its concise output is in checks.txt. A subsequent source hash command had a malformed path. Rechecking with the corrected path produced the identities in C2.

## C7. Scientific checks

The independently generated 512 input combinations reproduce the law of the eight fair-reference inverse LR atoms. The pair coefficients in units of 0.01 are 54, 36, 36, with the other 25 zero. Mean absolute response 0.81 gives optimal decision accuracy 0.905 at known graph. Across all signed graphs the counts sharing 0, 1, 2, 3 signed edges with a specified old graph are 2,855, 471, 33, 1. One response gives at most 0.599960 bits on average under the uniform redraw.

## C8. Finite-window results

The following are upper limits in percent rounded upward to 0.01 percentage point. All columns except pooled G are for a guess made at the last tick. Weak and signs denote separate restricted experiments. The last column is the worst discretization allowance for that last-tick row, in percentage points.

| T | Mean available | G | Full state | Dominant edge | Pooled G | Weak | Signs | Grid |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|16|4.67|1.25|0.44|33.18|0.35|76.77|82.54|0.11|
|32|10.00|19.58|10.06|59.67|4.41|93.18|98.23|0.16|
|64|20.67|81.40|65.97|73.26|29.48|99.38|99.99|0.23|
|128|42.00|99.91|86.68|86.68|62.78|100|100|0.33|

The recorded calculation took 5.83 s user and 2.12 s system CPU on a shared host. Elapsed time varied with host contention. This calculation is an offline limit and carries no claim of inference speed.

## C9. Critical review

The independent rational check still reuses the atom function for the role and weak priors. Its independent step is direct minimization over all likelihood breakpoints. The eight-sign enumeration checks the unrestricted law separately. The sharpest risk is applying the full-redraw bound to a correlated redraw or the pooled bound to conditional-on-alarm success. Those are excluded. A majority decision can already be correct while an exact support estimate remains wrong.

## C10. Handoff

The bounds are suitable for the stated synthetic experiment. Rebuild the prior and recompute before interpreting a stream with a different region distribution or a different retained-edge mechanism. The SHA-256 identities are recorded here for the finite-window calculation.

```
e3d267c61a3be7f8fa5afcc343313310150309080869794298336f3a3dfaa9a3  limits.py
b71efa3acee1a7748053c9dd8a58d6a2ce709ede2162d2992c39d419efc7ea3d  check.py
2348afa3e84a2367fb0b37825cd1e49c283cad6ccb960621431252c7d5301e16  limits.json
```
