# CLIPR-Net 1.0.0: independent recomputation (audit node P10)

Printed before `sealed/` was opened: `recheck.py` `90e9075894288c819ff425c046acae238a29556516af0946b9ca9a5a7d94b7c2`, `recheck.json` `6b03ad368f1d17c322af21984d534348e1f64fc7eab9262cce0385f323a18ce3` (SHA-256; a re-run gave the same bytes). Phase 2: `compare.py` `da70dda08c1add1ea14ebfb03b0a096f93a0bcee3f583d132beb147b59751143`, `compare.json` `884302979dcc64b2bbbb9156314b74267027fc8f3c91a75868abcfae2df68582`.

## What was recomputed, and how
* **P6.** All 161,792 blocks of the 10,112 streams were replayed with `world()` and `schedule()` as definitions. A plain-Python tick-by-tick replay of one stream per cell (148 streams) cross-checks the vectorised replay. Expected hits are integers 20p, all in {3, 12, 17}. On top of the replay: credit rule, scores, 148 cells, 128 registered contrasts, Holm, release rule, sample size, compliance, paid calls.
* **P5.** Row accounting of every inference configuration, and p50 ratios to `dense`.
* **P7 and P8.** My own rules and an exhaustive negamax solver (5478 states, 4520 unfinished; empty board a draw). The rules are identical to `MNK(3,3,3)` on all states. Checked: legality, soundness, kept games, per-opening rates, contrasts.

## What agrees
* **Hits.** Realized hits equal the record in every block (161,792 of 161,792). The tick-by-tick replay has 0 disagreements.
* **Stored values.** 5,922 values were compared, from the cells, contrasts, boards, decision, counts and metadata, P5 to P8, and the search and quartz summaries. Except for the 58 values listed below, every difference is at most 5.0e-7 (rounding to 6 decimals). Every SHA-256 in P5 to P8 that names a file in the kit matches it.
* **Decision.**
  * Primary (guard/mlp - proxy/mlp, mixed): -0.034888 [-0.054282, -0.015494], one-sided p 0.999738, so the test does not reject.
  * Safety (mux): lower limit -1.165468, below -0.25.
  * So the gate is not the default. Direct-table means over both tasks are mlp 69.172040 and full 64.698692, so the default is direct/mlp, as stored.
* **PROTOCOL.md.** All 16 pilot numbers reproduce, among them SD 0.104031, upper limit 0.138307 and n >= 120.766, which gives 128. The upper limit uses the lower chi2 quantile; the other reading gives 0.0834.
* **P5.** No row-accounting violation, and select 0 never has a relate phase. `certified` selects the whole batch in 12/12 CPU and 15/15 CUDA configurations. Partial selections are slower than dense in 2 of 27 CPU and 30 of 36 CUDA configurations.
* **P7 and P8.**
  * Search: 0 illegal moves in 6,912 games, and every game ends. The three search32 variants played identical games.
  * QUARTZ: 0 illegal answers in any way. `repeat` equals `moves`. `direct after attaching` = `direct`, and `gpu` = `both`, in all four fields.
  * The optimal opponent never errs, and the other reading of the quartz game order gives 134 to 150 illegal moves. Both support the order in which I read the games.

## Differences from the sealed summaries (58 values > 1e-6)
1. **Zero-variance rows (27 values).** Nine fixed-design rows (5 confirm, 4 pilot) have every paired difference exactly 0. The release stores t = 0, p_greater = 0.5 and p_two_sided = 1. In my recomputation t is undefined there.
2. **Holm (31 values).** The release enters those rows into the family with p = 1 (m = 34 per fixed file). With them left out (m = 29 or 30), 20 defined Holm values change. Examples: confirm fixed reuse-fresh mixed is 0.001149 stored against 0.000511; pilot fixed reuse-fresh mixed is 0.064514 against 0.041055, which crosses 0.05. The other 11 are the 9 zero-variance rows (undefined in my reading) and two P6 copies of these values. With p = 1 for those rows, all Holm values agree.

## Quoted numbers not reproduced
Of 366 checks, 353 agree. The other 13:
* **study_README L98 and release L25-26, "22 % to 42 %".** The low end is 21.44 % from the records (forever 9.15625 / fresh 42.7109375 paid calls, mixed). 22 % follows only from the rounded 9.2/42.7.
* **study_README L94-95 and the P6 finding, random choice "of the same size".** In confirm capped (mixed), random paid 46.921875 calls per stream against fresh's 42.7109375. The two are equal in 3311 of 3840 gate blocks (confirm fixed: 3212). So the protocol's request-volume control is not met exactly.
* **study_README L52, `always` paid calls and reused 0.0.** `always` has no gate diagnostics in the records, so these are absent values, not counts.
* **study_README L92-93, cheap score "about 1.3" on mixed.** It is 1.369.
* **study_README L178, "15 %" fewer evaluations.** It is 14.82 % (relational) and 14.41 % (cnn), from the stored effort counts.
* **study_README L120, Holm "0.0011".** Under the release's convention it is 0.001149, which agrees. With the zero-variance rows left out it is 0.000511.
* **release L54, a partial gather costs more than dense on small boards.** This is true on CUDA. On the CPU it is true in 2 of 27 partial configurations only.
* **Second-host refit (3770/70/145/69).** Cannot be checked from these records.
* **Approximate, not counted as wrong.** The relational network gets "about a ninth" of the updates: the ratio is 0.1123.

## Other findings
* **Seed 8611.** PROTOCOL.md puts seed 8611 both in the pilot range and among development seeds "never part of an estimate". It is in every pilot cell, so the pilot SD and the planned n include it. Without it the formula gives SD 0.105639, upper limit 0.141205 and n >= 130.24, which would mean 160 seeds instead of 128.
* **Identical policies (fixed design, both files).** `licensed` equals `fresh` on every seed of both tasks; `guard` equals `reuse` on mixed; `reuse` equals `fresh` on mux. In confirm fixed, `ttl` also equals `fresh` on mux. `licensed` has 0 store hits in every stream of all four files.
* **Timing (confirm capped).** 2906 of 3328 streams exceed the 0.8 s target (max 0.805 s), and none exceeds the cap. There are no late blocks. Pilot capped has 2 late blocks (cv/full); they are credited 0, and the summary agrees. The confirmatory files round `seconds` to 4 decimals and `done` to 5.
* **Records and counters.** The pilot metadata lacks `streams` and `format`. The QUARTZ memo reports unique = requests = 9040 with hits = 4520 (identical in every way); read at face value, those three counts are inconsistent. `orders` holds exactly the 628 positions with index divisible by 7 that have at least 3 stones.
* **QUARTZ `refused` (as stored).** Without an evaluator, `gpu` and `both` are refused with `evaluator_not_loaded` (server alive, fallback `direct`). With the evaluator only, `gpu` is served and `both` is refused with `way_mismatch`. The largest difference for each kind of number is in `compare.json` under `ledger`.

## Could not check
* The deep refit, and the second-host claims.
* That the seeds were generated after the lock.
* CPU times, which I took as recorded.
* Stored-only counters, which equal the raw files: QUARTZ round trips, retries, memo counters and refusals; search training, effort and certified counts.
* P5 peak memory.
* `asked`, `audits`, `head_ms`, `openings_all_sound`, `distinct_games` and `differ` were not recomputed blind. I checked them after unsealing and they agree.

## Verdicts on the mandatory conditions
* **No data leakage the records can show: holds.** The pilot seeds (8601-8632) and the confirmatory seeds (9001-9128) are disjoint. Both confirmatory files carry `14395842f2cfcea4203cfc1bfd61f85599c7e9f1`, the P6 lock. Block 0 is all-zero in all 10,112 streams. The 8611 conflict concerns the pilot only.
* **No illegal move: holds.** There are 0 in 6,912 search games, and 0 in all QUARTZ answers, repeats, order answers and 720 games.
* **The stored decision follows from the raw records under the registered rule: holds.** The values are under "Decision" above.
* **The essential results are reproducible: holds.** Hits replay exactly, and cells and contrasts agree to 5e-7. The one caveat is the convention for the nine zero-variance rows (t = 0, p = 0.5 and 1, and Holm with p = 1), which changes no registered decision.
* **Negative results are stated: holds.** All three documents give the primary result (-0.035) and the safety result (-1.083) with their sign.
