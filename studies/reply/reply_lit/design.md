# One omitted reply under uncertain paired values

Theory before code

1. R1. Hold the horizon, continuation, set of root moves, opponent convention and value frame fixed. Use worst-case backup for the diagnostic.
2. R2. Separate the event that a player would make a reply, success under its rollout distribution and reversal of the incumbent. Review the primary-source locations in sources.md.
3. R3. Keep the strongest rival m and the score u of an incumbent before a single omitted reply v. A tie favors the incumbent, so admissible completions obey m ≤ u.
4. R4. After inserting v only the incumbent changes, to min(u, v). Reversal is v < m and regret from ignoring the insertion is max(0,m-v) on admissible completions.
5. R5. Start with interval constraints for v, m and u. Cap the rival at min(U_m,U_u). A cap below L_m is an inconsistency.
6. R6. All m in [L_m,cap] can coexist with u = U_u. The attainable m-v interval is [L_m-U_v,cap-L_v] when only the stated constraints apply.
7. R7. Add a justified common-context bound on m-v as an explicit constraint. Intersect with the attainable interval. Its extrema are sharp in this model because every difference between the original limits is realizable. Extra dependencies can shrink the set further.
8. R8. The upper endpoint ≤ 0 rules out reversal. A strictly positive lower endpoint forces reversal. Intervals covering zero and positive values are undecided. An empty intersection means inconsistent information, never safety.
9. R9. Predicted scores alone supply no certified intervals. A visit-based tree can switch through count and time effects. A multi-reply change can modify rivals. Each case needs a separate empirical check.
10. R10. Validate sharpness and tie handling on all products of quarter-grid intervals, then include every interval of feasible pair differences. Compare with independent explicit minimax choices, keeping contradictory evidence separate.

Implementation after theory

1. C1. Encode scores by integers in quarter-point units. Work entirely with exact small integers.
2. C2. Implement interval validation, incumbent consistency and resulting difference bounds in certificate.py.
3. C3. Map signs and equality at zero to forced, safe and ambiguous statuses. Include a fourth label for inconsistency.
4. C4. Implement independent explicit priority-aware minimax choices before and after a single insertion.
5. C5. Enumerate 3,375 products of score intervals. For each retain all compatible incumbent worlds.
6. C6. Impose 45 intervals of common-context differences on each product to form 151,875 additional cases.
7. C7. Compare feasibility, reversal status and both extrema of the difference and regret in every case. All 155,250 checked.
8. C8. Exercise malformed inputs, ties, contradictory bounds and common-context restrictions. Eight unittest checks passed, including the exhaustive regeneration.
9. C9. Recover all totals with Python standard library. Run from this folder with python -B -m unittest test_certificate and python -B certificate.py | cmp - evidence.json.
10. C10. Check two English subsections and eight new bibliography items alongside the existing qdmeta entry in a small REVTeX document. The local pdfLaTeX format was unavailable. A two-pass 10-point XeLaTeX check produced two XDV pages without unresolved references or overflow. The integrated 11-point report requires its own full build.
