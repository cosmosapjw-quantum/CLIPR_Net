# Screening a relation before a paid projection

## Records and estimands

Each of 16 blocks contains 4,096 decisions. Exactly 128 probes per nondefault arm are placed without replacement in the first 4,088 positions. Rewards are released after eight ticks. Only the selected action is observed. Every fit uses all 512 probes of the previous block, except the two extra half-fits in the cross-fit comparator. Exploitation rewards enter the endpoint only. The charge is 0.25 points per full stream. Seeds are paired between policies but actions can differ.

The six-bit input, context law, known default and deployment processors are as in [the earlier protocol](../locked/README.md). Mixed switches from parity to dense and back. Mux replaces the outer law by a conditional selector. Reverse flips parity in the middle and restores it, tested only for the MLP. Change times and truth are private to the simulator and retrospective audit.

| method | action rule | fits per stream |
|---|---|---:|
| direct | predictor's greedy decision | 15 |
| cv | prior two half-fits, one refit and delayed adjustment | 45 |
| always | full conditional means at every arm | 15 |
| proxy | use promising proposal without checking its conditional mean | 15 |
| fresh | check each demanded key every block | 15 |
| ttl | hold each checked answer for up to three further blocks | 15 |
| reuse | hold each answer to its estimated deadline | 15 |

All methods start with a direct predictor. The full style includes the internal capsule graph. This study gates only the external conditional projection. See [internal dispatch](../early/README.md) for actual skipping before the graph. The proxy still pays for direct training. CV and reuse differ in both estimated policy and compute. Use fresh versus reuse for a memory comparison.

For arm a take the maximum absolute nonconstant Walsh coefficient b of centered logged bits, retaining its sign and support. Eligibility requires b > 0.10 + sqrt(log(126)/(2m)) for m=128. This heuristic is not a statistical certificate. Choose the best eligible signed score only when it beats 0.60 and the score of the direct decision. For each selected key (arm, signed mask, masked context), cache one accept bit based on whether the network probability averaged over the equivalence class exceeds 0.60. A hit can carry an old judgment across a refit. Do not treat it as exact memoization of the new network. The key must be requested anew. Expiration is inclusive, hits do not extend the lease and the bank resets between streams. Production use would require a shape, semantics and model contract.

For all prior eligible arm transitions, let S be the number retaining their signed mask and N the number at risk. Set r=(S+0.5)/(N+1). Keep a new record for H positive integers h up to 15 with b r^h > 0.10. This plug-in forecast assumes geometric retention and reversion to chance on loss. It does not certify an unknown future shift. The survival diagnostic counts uninterrupted repetition on distinct probe histories. The Brier comparator predicts certain continuation. Use the [bounded-shift study](../certify/README.md) for simultaneous certificates.

## Audit and reproduction

Use a clean checkout with study extras. The immutable XZ files have one metadata JSON line and one line per trial. Rows contain the actual deployed action bytes in context order, hit count, and updates for the next block. The check vector aggregates requested contexts, positive full-projection opportunities, their intersection, forgone positive reward, disagreements with a fresh decision, signed cached-minus-fresh reward, signed change from direct and changed contexts. The last reward diagnostics use sums with denominator 20 × 4096 × 64 × 15, on the full uniform context/time distribution. They are computed after the clock. Future outcomes never reach a live controller. Scores from actual reads use the chosen action and include exploration.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python studies/reuse/check.py
# Same PyTorch/CPU as the training host is recommended for exact optimizer replay
python studies/reuse/check.py --host --deep
```

The default audit reconstructs every logged hit, checks counters, exposure and gate history, and regenerates all three JSON summaries in memory. Timed records capture actions and diagnostics, not every weight. Deep mode independently refits the 96 fixed streams only. It checks every decision and diagnostic except timings. All differences use eight paired seeds, Student intervals without multiplicity correction. For new measurements copy the three scripts into a new folder and run there with the wheel installed. Only pass --write to the audit of a new folder.

```bash
python run.py timed.xz
python run.py fixed.xz --fixed
python capped.py capped.xz
python check.py --write
```

The initial measurement used one Ryzen 9 5900X logical core, PyTorch 2.11.0+cu128 CPU, 8301–8308, 0.800 s elapsed target. The reverse comparison originally failed input validation. Its permissible label was added and the 47 complete records were retained after verifying order and runtime. The remaining runs used the same settings. Ten streams exceeded 0.85 s. Do not treat this series as a strict time comparison. Fixed uses twelve full-batch steps per fit. Capped is the independent CPU replication on one EPYC core, PyTorch 2.8.0+cpu, seeds 8501–8508. It sets a CPU target of 0.8 s and credits only blocks whose read completes by 0.85 s. The denominator and exploration charge stay fixed. Dispatch, training, generation, backward pass, controller and online recording are charged. Warmup, imports, log serialization and retrospective oracle diagnostics are excluded. No padding. One stream missed its final block. The cap governs credited output, not real-time cancellation. Host load and library differences can change optimizer counts.
