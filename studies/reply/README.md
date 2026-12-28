# Omitted opponent replies and the value of reconsideration

[Paired Quartz evidence and replay instructions](https://github.com/cosmosapjw-quantum/quartz/tree/0963727a8d1d4b0b64c644f2b0e6bd94b5b229ff/tools/reply).
Quartz source tree d7de8e3e277edea0b939414540c92728be29f137.
This is an experimental result. Neither package nor engine defaults change.

## Results

The first comparison consists of 1,152 games. Paired games at 7 ms on a pinned CPU gave a score of 0.500 in each game against the strong equal-depth direct search. Intervals over eight fit blocks were [0.3734,0.6266] and [0.4105,0.5895] respectively. The main criterion for improvement failed. Equivalence was never established. A terminal control in 576 independent games returned 0.4583 in both. A joint correction trained on the original calibration positions earned 0.5104 and 0.4635 against direct search on 576 further games including its controls. Opening groups differ across studies. Do not pool the scores. All 24 comparisons satisfied the specified resource tolerance at their stated amortization. This is a single CPU measurement with historic costs for the shared neural training.

A warning can be correct and useless when the opponent can refute all the alternatives. The most consequential isolated warning in the original Gomoku diagnostic was one such example. Examining every legal move verified the forced loss. The training statistics for the context-sensitive estimates did not beat the fitted constant on their respective labels. The main unresolved question is whether an economical measurement can predict relative losses under actual play.

## Evidence by step

| Step | Result or trace |
| --- | --- |
| R1 | Freeze the candidate list, horizon, prior order, deadline and intervention in the Quartz protocol. |
| R2 | See reply_lit/sources.md for direct comparison with forward pruning, game traps and value of computation. |
| R3 | The incumbent must beat the challenger before an isolated strict reversal, including a tie retained by convention in the arena. The finite example functions distinguish initially strict and tied cases. |
| R4 | Compare direct, unconditional fifth, conditional fifth and selective reranking. Separate the price of selection from the selected rank. |
| R5 | reply_info/analysis.md and decision.py derive the integrated loss and timely payoff-weighted guessing identity with correlated expiry. |
| R6 | A hidden response to the other candidate reverses the sign of the predicted gain. Uniform reductions cancel in the root comparison. |
| R7 | Cross-check 46,656 finite laws and 155,250 interval cases, including inconsistent constraints. |
| R8 | Probability alone does not determine gain. The optimal signed decoder requires information absent from one actual game outcome. |
| R9 | Quartz LOCK.md gives the conditional means, prior, trigger, prices and limits. JOINT.md defines the separate coupled target. |
| R10 | Preserve theoretical checks, counterexamples and the prospective protocol separately from post hoc controls. |
| C1 | Retain the three-level direct player and declaration of primary outcomes in Quartz. |
| C2 | Recover all 16 frozen model tables from the original fitted parameters. Keep the original generation and fitting charge. |
| C3 | Use features of direct ranks before computing residuals on at most eight omitted replies. Allocate zero or one extra tree edge. |
| C4 | Use swapped colours, fixed opening seeds, a single CPU affinity, recorded thread and wall time, and disjoint calibration and diagnostics. |
| C5 | Quartz src/reply_gate.rs and src/reply_trial.rs implement rank screening and native execution. |
| C6 | Run focused native tests and Python tests of both mathematical and score-checking code. |
| C7 | Separate model crossings from regret under all replies, fixed-count recommendations and the score in actual games. |
| C8 | Check rank and numeric agreement independently on 48 positions per diagnostic set. Compare time including setup and training under the stated scope. |
| C9 | Independently replay traces and experimental controls. Refit a joint loss using the same probes, with all timing charges, and test on fresh games. |
| C10 | Keep the experimental path opt-in. Store the signed findings, raw game transcripts, numerical checks and a cross-repository verification command. |

## Run the independent checks

Use a checkout at the pinned Quartz revision and Python 3.12 with assertions enabled. From this directory run

```sh
python -m unittest reply_info.test_decision reply_lit.test_certificate
python -m reply_info.decision | cmp - reply_info/evidence.json
python -m reply_lit.certificate | cmp - reply_lit/evidence.json
python crosscheck.py /path/to/quartz | cmp - arena.json
```

The last program hashes the Quartz evidence and independently scores all 2,304 traces including the first deadline breach, sign reflections, accounting identities and resource tests. It reads the recorded service totals for its cost arithmetic. Use the separate Quartz verifier to reconstruct times from individual decisions and replay game rules. The complete English manuscript and its source are kept privately.
