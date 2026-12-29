# Node A execution record

Parent 15268bedf0528a8108d2ce718262282f1af01974. The derivation in THEORY.md preceded this check. It sets only a statistical reference for research.

* C1. Recover projectors and withheld signs. Require basis invariance, exact null response, a sign reversal and agreement of two orders of integration to 1e-9. Simulated error is a diagnostic rather than a zero tolerance requirement.
* C2. The generator uses two 8 by 2 orthonormal frames, four orthogonal core rows and one uniform query per training bag. The simulator alone determines the sign and the delayed bit. The reference estimator constructs cross products from the public pairs itself. It has access to a bilinear inductive bias.
* C3. In the rank-two integral of R9 set T=Q1+Q2 and B=Q1/T. T and B are independent, nT is chi-squared with 2n degrees of freedom and B has Beta(n/2,n/2) distribution. Use B=sin²(angle) and weight proportional to sin(2 angle)^(n−1) on (0,pi/2), with E[sqrt(T)] evaluated by a gamma ratio. Use double precision and nonzero, positive second singular value. The tolerance checks convergence of numerical quadrature on these inputs without certifying quadrature error generally.
* C4. One NumPy CPU thread, seed 752001, training prefixes 2048, 16384 and 131072, independent audit bags for each length. The three lengths share hidden frames. Memory is bounded by the active batch and a 4096-bag diagnostic. Whole-batch commitment and a two-index feedback shift allow a single drain. This experiment does not time an online decision.
* C5. Run the commands below from this directory. The reference does not share learner code with PyTorch.
* C6. On Python 3.12.16 and NumPy 2.3.5 both commands completed with exit 0. Independent test code checked asymmetric singular values, a fresh Gaussian sample and inversion.
* C7. Joint permutation, partner disruption, orthogonal gauge, missing-query ambiguity, rank loss, amplitude reversal, the analytic isotropic limit and the zero-law control passed. All 16 sign patterns were represented in each 4096-bag audit panel. No selection by hidden signs or use of an unqueried correctness bit in the estimator.
* C8. At n=6 the relative Frobenius errors of the four raw moment matrices were 0.631798, 0.219656 and 0.082769. Multiplication of the final error by sqrt(64) gives 0.662152, close to the first value. This describes a single generated world. Final average squared cosines of principal angles were 0.999763 and 0.999831. This diagnostic uses the true dimension two to extract projectors and cannot demonstrate autonomous rank selection. Correct latent signs numbered 15861/16384, distinct from accuracy on noisy outcomes. On the local reference host the full sampling run took roughly three seconds. This time does not enter neural speed comparisons.
* C9. Independent of the rotated simulation, verify.py uses fixed singular values (0.8,0.6) and seed 171. The maximum discrepancy between the two empirical diagonal coefficients and the integrated coefficients was 0.016130 in 8192 samples per size. Separate midpoint integration and monotone inversion recovered the ratio 0.75 within 1e-7. The recheck uses the same analytic routine as an input but evaluates its prediction by distinct methods. The scalar inversion illustrates the population calculation only. It is not used in reference.json.
* C10. Transfer the subspace and scaling conditions, without the generated labels, to nodes B and C. Rank discovery, finite-sample identifiability with missing query support and validity in games remain outside these checks. Compare rounded values with reference.json. Platform-dependent factorizations can change last digits or seeded orientations.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B moment.py | cmp - reference.json
python -B verify.py
```
