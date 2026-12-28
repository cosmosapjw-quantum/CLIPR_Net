# Observation, intervention and candidate support

These are newly derived diagnostics. The two board families intentionally enrich tactical collisions and cannot estimate their prevalence under self-play.

## WSSG transfer, R1 to R10

R1. Preserve the difference between generating a candidate and ranking it correctly.
R2. Freeze a two-element reference menu C of legal squares nearest the centre, using row-major tie resolution. This is a controlled blind spot, independent of the trained network in the full arena.
R3. A context x is a player-relative board on which equal numbers of stones have been placed. An acceptable set A(x) contains the immediate winning squares. Skip an empty A in this deliberately restricted decision problem.
R4. A missed candidate is a legal square outside C that belongs to A(x). A rescue is a new covering hit for a previously uncovered board.
R5. Allow only one additional square. Coverage improvement equals successful outside selection on unsupported boards because existing candidates are retained.
R6. The direct comparator sees raw locations with signed colours. Flatten a displacement into its dihedral orbit using sorted absolute coordinates. Use all offsets within the training board, with no supplied winning directions.
R7. Sum signed local occupancies over these offsets. Fit a contrast readout on disjoint randomized episodes on five-by-five boards and freeze it on seven-by-seven boards. Unseen offsets receive zero.
R8. Compare a degree-two direct fit to a role readout driven by observed winner-local correlations. The same learned linear score also admits an exact direct convolution, a constructive reduction.
R9. The finite family consists of disjoint homometric triples of opposite colours, each with a distinct unique winning vacancy after blocking, with both vacancies outside C. Both orientations receive equal weight. No gold square enters fitting. The diagnostic design intentionally uses acceptability to select examples.
R10. Report raw coverage, ties and paired success, without a whole-game or timing claim.

## Filtered relational geometry and witness transport, R1 to R10

R1. A fibre consists of all histories with the same observation. A coarser map forgets coordinates, a refinement retains them.
R2. A common extension outside the frozen legal menu is a hitting set over uncovered acceptable sets in each fibre. This gives an exact finite worst-case criterion.
R3. Include full legal occupancy and oriented non-wrapping two-point correlations of each colour in the observation. The occupancy is a known mask M.
R4. Laurent-polynomial reversal gives X X* = A and (M-X)(M-X)* = B.
R5. Thus the mover polynomial X solves M* X^2 - (M M* + A - B) X + M A = 0. A nonempty finite mask has at most two such solutions over the fraction field. Empty boards have one.
R6. Two alternatives can be necessary. Place equal translated triples at rows 0 and 2, columns 0 to 2. Interchanging players keeps both autocorrelations, and exchanges winning vacancies. No previous win is possible.
R7. One signed occupancy at any differing cell splits a two-element fibre. Recovering possible colourings is a separate algorithmic cost.
R8. Candidate outputs under frame changes must map together with the inputs. Transport the fixed menu rather than recomputing coordinate tie breaks after rotation. A unique equivariant selection may be obstructed at symmetric ties.
R9. For the paired intervention matrix D of conditional reward contrasts, the minimal actionable subspace is row(D). Orthogonal projection onto this subspace preserves every contrast. A minimal full-rank factorization is unique up to invertible basis change.
R10. Two independent panels identify D^T D in expectation via symmetrized cross-products, conditional on positive known action propensities, complete delayed receipts and fixed orientation distributions. An eigengap and accuracy are still required for stable numerical recovery. These are set-level checks, with no proof-assistant or higher-coherence claim.

## WSSG transfer, C1 to C10

C1. Generated all horizontal, vertical and two diagonal winning segments under the four-in-line rule in geometry.windows.
C2. Formed every partially occupied line triple and all completions as a set before blocking in geometry.family.
C3. Matched pairs by signed displacement multiset and filtered out shared stones, competing finishes, nonunique finishes and any reference coverage.
C4. Froze the centre-based reference and kept all geometries in an unordered pair exactly once. Obtained 258 small-board pairs and 2,884 large-board pairs.
C5. Committed one randomized action per independently reset episode, using seed 183071 and releasing the chosen bit eight ticks later. The training panel contains 70,176 draws and 4,182 positives.
C6. Implemented the displacement bank of all 14 nonzero dihedral offset orbits within radius four. Geometry of the board is an inductive bias. No winning-line directions enter its code.
C7. Fit the linear success-conditioned classifier and the direct quadratic regressor with 120 monomials to exactly the same panel.
C8. Verified all large-board linear scores by direct convolution to absolute error below 1e-14, a reduction witness.
C9. Evaluated coverage and both-member rescue on 5,768 held contexts. Ties are averaged uniformly and independently per board.
C10. Kept the direct quadratic advantage of 79.26% vs 74.81% and the limitations that tactical enrichment, repeated histories and immediate reward prevent general game inference. The larger board has new extent although it can contain translations of smaller local motifs.

## Filtered relational geometry and witness transport, C1 to C10

C1. Constructed exact signed displacement counts with nonperiodic boundary in geometry.corr.
C2. Exhaustively enumerated 19,683 ternary arrays on a three-by-three lattice and verified the maximum ambiguity is two.
C3. Added a counterexample with four periodic translations and the same pair counts on a ring.
C4. Exhausted all subsets of relevant moves to compute minimal hitting costs, including empty and already covered cases. Each designed pair costs exactly two before reading its orientation.
C5. Checked that the first occupied square distinguishes the two colour assignments in every constructed fibre. Confirmed occupancy and the list of relevant moves transform consistently.
C6. Transported each witness under all eight dihedral frames, checking inverse, legal vacancies and both winning continuations. All 25,136 frame checks succeeded. No claim of formal type checking.
C7. Formed the exact intervention matrix only in the independent diagnostic. Checked rank 18 by both matrix decomposition and component counting of the finite incidence graph.
C8. Perturbed the factorization by a nonorthogonal shear. Prediction change was below 1e-14. Both bases represented the same response space.
C9. Estimated symmetrized response cross-products by independent random panels at three draw counts using seeds 183071 and 183072. The largest empirical matrix has 19 directions above 1e-10. Its true-rank-truncated projector error was 0.0711 in operator norm.
C10. Executed seven regression tests including missing receipt, delay mismatch, periodic failure and duplicate-fibre guards. A numerical rank fitted from all labels is only a diagnostic. No rank or winning coordinate is fed to a selector.

## Reproduction

The report text and result are deterministic up to floating-point eigensolver differences. The timing in the test transcript varies by machine.

    OPENBLAS_NUM_THREADS=1 python -m studies.omission.roles.geometry

Run both commands from the directory containing this package.

    OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m unittest studies.omission.roles.test_geometry -v

## Relation to prior ideas

The conceptual-field project motivates preserving global role bindings and distinguishing the ability to propose a permitted candidate from the ability to rank it. The filtered-geometry project motivates keeping common witnesses over a fibre, and checking that a change of presentation transports those witnesses. The mathematical extension here is a frozen-list hitting test for missed actions, with an intervention-space diagnostic. The two-root calculation has a known-reference signal recovery antecedent in R. Beinert and G. Plonka, One-Dimensional Discrete-Time Phase Retrieval, Sec. 1.6.1, Theorem 9 (https://num.math.uni-goettingen.de/plonka/pdfs/Beinert_PlonkaSFB.pdf#page=17). The diagnostic makes no claim to have discovered phase retrieval or to have identified unique semantic coordinates.
