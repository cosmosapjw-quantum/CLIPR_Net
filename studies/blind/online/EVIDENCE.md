# D. Applicability and failed transfer of a sign rule

C1. Generate six further worlds and train 17 combinations independently. Input arrays are shared across corresponding comparisons. Public data are shuffled object names and values, z and fallback. Separate fitting and monitor seeds. Interleave arm order by a rotation of five. The SE-only comparison was added before the integration measurements after inspecting B. STRESS.md is a further sensitivity question motivated by the main results, not a previously registered confirmatory panel.

C2. Every quadratic model compiles to a 96 by 28 coefficient array. The device performs no active recalculation of attention during a stream. The full read uses 28 terms. For a passive row the largest-weight pair and its orientation already constitute a one-term checklist. That row emits r and computes only that product. An off-state probe emits the full answer on a quarter of visits, otherwise r with no comparison. Orientation calibration computes the full response each time, emitting its negative in the second mode. A pooled arm keeps the actual prediction and removes the separation of evidence. The API validates external arrays. The timed inner loop uses an internal fast path on fixture-validated inputs after correcting a risk with duplicate names. All counts and outputs replayed after that API hardening.

C3. Upon release, the comparator won exactly when equality of the comparator and the committed answer equals the Boolean correctness bit. No other target enters monitoring. An in-flight bit from the old mode of the same segment is invalidated. The final two decisions cannot use their own reports. True intervals and audit outcomes never determine the policy.

C4. All 17 arms achieved the aggregate processor target within 2 percent, ranging from 9.847 to 9.909 seconds. Include fitting data generation, fitting, field and segment construction, decision dispatch, feedback and online scoring. Exclude fresh test fixture creation and checks, warm-up and audit. The measured clock includes short batches and evidence costs. Elapsed times are distinct. No padding. The interval construction uses paired seed differences and t with five degrees of freedom.

C5. runs.jsonl has 102 fits times four panels, 48 streams with z freshly drawn per decision. The first 224 ticks share inputs, initialization and probes within a fit. Each row in total, inside, outside and ret records decision, full, witness, off-mode and correct counts in this order. Inside and outside cover only the change segment. The stable case has no affected subset. The appended digest covers full, witness, off and correctness including clock order.

C6. The future-outcome perturbation leaves calls and mode masks unchanged for another two decisions. Passive rows always pay for exactly one of witness and full evaluation. An independent scalar reference uses epoch labels and integer sums. All 17,920 row decisions in the five modes matched, including 281 switches and 128 obsolete reports. Public API tests cover delayed signals and invalid signs or duplicate names.

C7. Distinguish the original entry and first_on fields (first visit anywhere in the affected region in the desired state) from true state crossings. The recorded-steps replay also inspects the state corresponding to a fixed point one quarter of the way through the true middle interval. The auditor alone knows this coordinate. In latency.jsonl off and back are eligible count, misses and capped delay sum for initially opposite modes at that point. This resolves the distinction without changing any decision or training length. The state at that point need not represent the entire region. The choice of point is a post-measurement diagnostic. The brief case misses withdrawal for 280 of 288 eligible streams using both neural mechanisms and one edge.

C8. The paired long-reversal gain of passive vs always is +4.75 points [2.91,6.59] for the combined neural model. The one-edge schedule loses against a full-time orientation corrector. The strongest result is the empirical moment with correction, 82.51%. Passive moment achieves 79.55%, dropping to 74.05% when evidence is pooled. Joint passive uses 83.73% full calls overall but more online CPU than continuous use. No latency claim.

C9. Replay matched parameter fingerprints and decision records. A further 72 fits with 216 panel checks replace the true middle matching with a new unrelated one, reverse a random part of the middle, or leave it unchanged. Each method consumed 7.196–7.208 CPU seconds. With new pairs direct moment calibration loses 0.48 points against always. The alternative loss detector gains 0.68 [0.31,1.06] points. Finer loss detection gains 1.45 [0.87,2.02] points on a new cut and loses 0.08 [0.04,0.12] on a stable law. For SE, the analogous cut gain is 1.04 [0.28,1.80] points with a stable loss of 0.41 [0.21,0.61]. This resolution was imposed. The new matching is not relearned online.

C10. The research extension 0.5.0 installs separately from the core. 31 tests passed against the wheel. Board ordering results belong to the frozen archive and cannot validate live sign correction. Keep neural necessity, universal minimum observations, unidentified context coordinates and production adoption unresolved.

## Replay

Use the wheel in packages/clipr-net-discovery/v0.5.0. The file scalar.py additionally checks the source tree. Python 3.12.13, torch 2.11.0 CPU, one thread. Run without optimization in this directory.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python run.py --check
python scalar.py
python replay.py | cmp - latency.jsonl
python audit.py | cmp - summary.json
python stress.py --replay
python stats.py | cmp - stress.json
```

Fresh timing commands are python run.py and python stress.py, retaining their JSON lines separately. The total-time protocol permits different fit counts across methods. For a new environment, do not replace the archived evidence. CPU timing and optimizer rounding may differ.
