# Contract of a selective root search

This is an independent finite control for a game interface. It does not import or exercise any native engine. The implementation notes may be used with another backend, but the numerical counts below refer only to the enumerated trees.

## Mathematical pass

1. R1. Work in a finite, sequential, perfect-information game tree. Label terminal payoffs in the root player's units. Evaluate a deterministic adversarial zero-sum continuation by maximum at the root player's turns and minimum at the opponent's. A min node represents an adversarial opponent. A fixed stochastic policy would require an expectation instead.
2. R2. Present only unique legal handles and observable evidence to a candidate selector. A pass is an action supplied by the rules. Distinguish a terminal position from a forced pass. A nonterminal with no legal handles violates this interface. Accept a root which is already terminal without launching an evaluation of its children.
3. R3. A retained nonempty subset S of root handles defines the intervention. Apply it exactly once. A later action with the same identifier need not refer to any related option. Never reuse this root restriction below the root.
4. R4. In a deterministic unmerged tree, omitting a root edge removes its transition and the entire continuation below it. A binary one-reply node with two children costs three edges including its parent transition. An oracle's edge count does not include actual ranking, graph or cache overhead and is not a timing claim. A shared transposition may remain reachable through another parent.
5. R5. For action relabellings by bijections local to each position, transport choices and transitions together. Backward induction preserves each action value and transports sets of optimal handles. A deterministic unique tie winner cannot commute with a permutation fixing the observation and interchanging two tied actions without a fixed point. Use a carried tie key or a symmetric distribution.
6. R6. Exact utility of returned handle a is guaranteed maximal when its lower bound L(a) is at least the largest other upper bound. With all independent completions of the value intervals admissible this is necessary. The exact worst-case regret is the positive part of max U(other) minus L(a). It is only an upper bound under dependencies. Single-action regret is zero.
7. R7. If two games agree on every inspected edge but differ on an omitted subtree, they can require different winners. A uniform prior on two such games limits success to one half even for a randomized policy. Confidence in a score cannot substitute for a justified interval. The interval condition does not presuppose that a useful bound is available.
8. R8. Scores in the root frame must follow actor identity through passes and extra turns. A chance node takes a weighted mean with a normalized nonnegative law. A hard-coded sign alternation or maximization at a chance node can reverse a decision.
9. R9. In hidden-state play, indistinguishable states require a common policy. In simultaneous play an opponent cannot condition a response on a concealed current action. Such games require different information-state or joint-action adapters. A scalar two-player minimax backup cannot represent all multiplayer preferences.
10. R10. Freeze the synthetic grid before coding. Enumerate three opaque root handles and two replies under each, with six payoffs in {-1,0,1}, all eight assignments of the reply actors, seven nonempty root subsets and six root relabellings. Test all three-action rectangular intervals over the same alphabet. Reject an illegal step, a mismatch, a missed candidate certificate or a relabelling error. Keep counterexamples separate from measurements of playing strength.

## Computational pass

1. C1. Define a finite game fixture with distinct opaque strings, tuples and signed integer handles. The solver receives no board size or geometry.
2. C2. Instrument the transition function. Touching a forbidden root edge raises a failure. A single pass is a normal transition.
3. C3. Validate handles before expansion, reject cycles on the active path, and resolve terminal payoff without further action generation.
4. C4. Implement root-frame backups, including repeated turns and a rational chance law in the reference. Unsupported actor types are rejected when encountered.
5. C5. Enumerate 5,832 trees and seven nonempty root subsets. Compare the recursive calculation with the direct maximum over three independent pair calculations.
6. C6. Exercise every root relabelling, alternating action-list order and reply-list order. Count all retained edge requests within the transition routine. All 244,944 transported calls agree with the reference, including the complete set of tied winners.
7. C7. The two-branch restriction incurs 3,240 strict losses in 17,496 tree–mask pairs and saves 52,488 transitions total. This is an enumeration over masks, not a learned selector or a wall-time test.
8. C8. For 216 products of three closed intervals on the three-point alphabet, compare the analytic regret bound with every feasible completion for each selected action. 171 of 648 decisions have zero worst regret.
9. C9. Check indistinguishable omitted branches, repeated turns, nonuniform chance, information leakage, sequentialized matching pennies, symmetric ties, and the failure of exact rectangular regret under equality constraints.
10. C10. Run the standard-library test suite and regenerate the evidence independently of its stored bytes. Twelve tests pass under CPython 3.12.16. The generated file matches byte for byte. Keep native correctness claims separate.

Run in this directory with a POSIX shell.

    python -B -m unittest -v test_oracle.py
    python -B oracle.py | cmp evidence.json -

The oracle assumes a finite tree with statically valid semantics and a root-frame zero-sum convention. A production adapter must validate game-level admissibility before selection, including a branch which the search will never request.
