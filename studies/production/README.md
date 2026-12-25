# Studies of the first production release

**Correction to the archived study.** P7 policy-only evaluator zeros mean
unmeasured. The fixed 12 versus 36 step comparison has unequal training
costs. Withdrawal in the capped P6 design suppressed output but left 95 paid calls on flagged
blocks (52 after the first flagged block, both styles combined, all on mux). The new
implementation stops work. Use the tagged v1.0.0 runtime for historical policy
replay. The corrected registration validator accepts the original confirmatory
archive only with its complete locked design, controls and identity.

Four studies decided what release 1.0.0 supports. Each has a script, a record
that the script wrote on the workstation named below, and a node record under
`production/nodes/` with commands, hashes and findings. The package itself
needs none of these files.

| Study | Script | Record | Node |
|---|---|---|---|
| Cost of selective execution | `cost.py` | `cost_cpu.json.xz`, `cost_cuda.json.xz` | P5 |
| Registered comparison of stream policies | `run.py`, `audit.py` | `confirm_*.xz`, `confirm_*.json`, `pilot_*.json` | P6 |
| Search adapter on tic-tac-toe | `search_check.py` | `search_check.json.xz` | P7 |
| QUARTZ adapter against the real server | `quartz_check.py` | `quartz_check.json.xz` | P8 |

Host of all records: Ryzen 9 5900X, GeForce RTX 3070, Python 3.12.13, PyTorch
2.11.0+cu128, NumPy 2.4.4. The machine was shared with other jobs.

## Registered comparison (P6)

The question, the candidate, the control, the sample size, the tests and the
release rule were fixed in [PROTOCOL.md](PROTOCOL.md) and
[design.json](design.json) by commit `14395842` before any confirmatory seed
was generated. Seeds 8601 to 8632 are the exploratory pilot. Seeds 9001 to 9128
are the confirmatory run. It was run once.

Erratum, found by the independent audit (P10): PROTOCOL.md also lists seed 8611,
which lies in the pilot range, among the development seeds "never part of an
estimate". It is in every pilot cell, so the pilot SD of the primary contrast and
the planned sample size include it. Without it the planning formula gives
n >= 130.2, which would have meant 160 seeds instead of 128. The confirmatory
seeds are disjoint from both sets, and the decision does not rest on the power
calculation: the primary interval lies entirely below zero. The locked file is
left as it was.

Scores are the exact expected net score in points: 100 times the expected hit
rate of the committed tables minus the exploration charge of 0.25. Every
contrast is paired by seed, n = 128. Intervals are 95 % t intervals. Secondary
p-values are two-sided and Holm-adjusted within a design.

### Outcome

The gate did not become the default.

* Primary test, task `mixed`, equal CPU time: `guard/mlp` minus `proxy/mlp` is
  -0.035 points, interval [-0.054, -0.015], one-sided p = 0.9997. The gate is
  not ahead of the cheap score alone; it is slightly behind it.
* Safety check, task `mux`, equal CPU time: `guard/mlp` minus `direct/mlp` is
  -1.083 points, interval [-1.165, -1.000]. The margin was 0.25.
* By the registered rule the default is the direct table with the multilayer
  perceptron. Every other policy is a research feature that has to be asked for.

### Equal CPU time (capped design)

Mean expected score per policy with the multilayer perceptron, and with the
relational network where it was recorded:

| Policy | mixed | mux | Updates per stream | Paid calls | Reused |
|---|---|---|---|---|---|
| `direct` | 69.05 | 69.29 | 1574 | - | - |
| `proxy` | 70.42 | 67.30 | 1566 | 0.0 | 0.0 |
| `always` | 68.70 | 63.79 | 1571 | - | - |
| `cv` | 70.12 | 69.17 | 1517 | - | - |
| `random` | 69.68 | 68.61 | 1569 | 46.9 | 0.0 |
| `fresh` | 70.37 | 68.15 | 1562 | 42.7 | 0.0 |
| `ttl` | 70.36 | 68.16 | 1565 | 17.8 | 24.9 |
| `forever` | 70.39 | 68.18 | 1563 | 9.2 | 33.6 |
| `reuse` | 70.39 | 68.15 | 1574 | 15.2 | 27.5 |
| `licensed` | 70.36 | 68.16 | 1563 | 42.7 | 0.0 |
| `guard` | 70.39 | 68.21 | 1569 | 15.2 | 27.5 |
| `direct` (relational) | 63.74 | 65.66 | 177 | - | - |
| `guard` (relational) | 64.72 | 64.97 | 176 | 15.2 | 29.4 |

Paid calls and reuses are per stream on `mixed`. A dash marks a policy that keeps
no request counter: `always` restores every context of every arm in every block,
so its cost is not a number of requests.

| Contrast | Task | Mean | 95 % interval | Wins / ties of 128 | Holm p |
|---|---|---|---|---|---|
| `guard/mlp` minus `proxy/mlp` (primary) | mixed | -0.035 | [-0.054, -0.015] | 46 / 13 | 0.9997 (one-sided, unadjusted) |
| `guard/mlp` minus `direct/mlp` | mixed | +1.334 | [+1.268, +1.400] | 128 / 0 | < 0.0001 |
| `guard/mlp` minus `direct/mlp` | mux | -1.083 | [-1.165, -1.000] | 2 / 0 | < 0.0001 |
| `guard/mlp` minus `proxy/mlp` | mux | +0.911 | [+0.832, +0.989] | 126 / 0 | < 0.0001 |
| `proxy/mlp` minus `direct/mlp` | mixed | +1.369 | [+1.301, +1.437] | 128 / 0 | < 0.0001 |
| `proxy/mlp` minus `direct/mlp` | mux | -1.993 | [-2.105, -1.881] | 0 / 0 | < 0.0001 |
| `cv/mlp` minus `direct/mlp` | mixed | +1.070 | [+0.942, +1.197] | 116 / 0 | < 0.0001 |
| `cv/mlp` minus `direct/mlp` | mux | -0.118 | [-0.226, -0.010] | 56 / 0 | 0.3118 |
| `always/mlp` minus `direct/mlp` | mixed | -0.354 | [-0.470, -0.238] | 35 / 0 | < 0.0001 |
| `always/mlp` minus `direct/mlp` | mux | -5.498 | [-5.664, -5.332] | 0 / 0 | < 0.0001 |
| `fresh/mlp` minus `random/mlp` | mixed | +0.688 | [+0.649, +0.727] | 128 / 0 | < 0.0001 |
| `fresh/mlp` minus `random/mlp` | mux | -0.455 | [-0.503, -0.408] | 3 / 0 | < 0.0001 |
| `reuse/mlp` minus `fresh/mlp` | mixed | +0.024 | [+0.002, +0.045] | 70 / 10 | 0.3118 |
| `reuse/mlp` minus `fresh/mlp` | mux | +0.003 | [-0.014, +0.020] | 61 / 11 | 1.0000 |
| `ttl/mlp` minus `fresh/mlp` | mixed | -0.006 | [-0.026, +0.013] | 61 / 6 | 1.0000 |
| `forever/mlp` minus `fresh/mlp` | mixed | +0.021 | [-0.003, +0.046] | 76 / 5 | 0.6931 |
| `licensed/mlp` minus `fresh/mlp` | mixed | -0.003 | [-0.015, +0.010] | 58 / 10 | 1.0000 |
| `guard/mlp` minus `reuse/mlp` | mixed | -0.005 | [-0.017, +0.006] | 51 / 18 | 1.0000 |
| `guard/mlp` minus `reuse/mlp` | mux | +0.057 | [+0.021, +0.092] | 69 / 11 | 0.0218 |
| `direct/full` minus `direct/mlp` | mixed | -5.311 | [-5.818, -4.805] | 0 / 0 | < 0.0001 |
| `direct/full` minus `direct/mlp` | mux | -3.635 | [-3.776, -3.494] | 0 / 0 | < 0.0001 |

What the rows say:

* No alternative to the direct table wins on both tasks. The cheap score and the
  gate gain 1.4 and 1.3 points on `mixed` and lose 2.0 and 1.1 points on `mux`.
* The gate's choice of contexts beats a random choice of as many contexts on
  `mixed` and loses to it on `mux`. The random control asks for as many contexts
  as the gate's screen asks for on the same fit. One paid call covers every
  context that shares a key, and random contexts share fewer keys, so the
  control pays for more calls: 46.9 against 42.7 per stream on `mixed`, 11.3
  against 11.2 on `mux`. Under the time cap each policy fits on its own, and the
  number of contexts asked equals the gate's in 3503 of 3840 blocks; with the
  shared fits of the fixed design it is equal in all 3840.
* Memory neither helps nor hurts under equal time. Estimated, fixed and
  unlimited lifetimes are each equivalent to fresh computation within the margin
  of 0.25 points on both tasks. Paid calls relative to fresh span 21–42 % on mixed and 82–99 % on mux.
  In forever, ttl, reuse order these are 21.44 %, 41.78 %, 35.65 % and
  82.34 %, 91.91 %, 98.81 %. This is call volume, not elapsed time.
* The licence for reuse across refits was not earned in any stream: `licensed`
  reused nothing and behaves as fresh computation with audits.
* The guard withdrew to the direct table in 23 of 128 `mux` streams and in none
  on `mixed`. On `mux` it gains 0.06 points over the unguarded policy.
* The relational network gets about a ninth of the updates in the same time
  and ends 3.6 to 5.3 points behind the perceptron.

### Equal training amount (fixed design)

All single-fit policies share one sequence of fits, 12 updates each, so they
differ only in the table they commit. `direct3` is the direct network with 36
updates per fit.

| Contrast | Task | Mean | 95 % interval | Wins / ties of 128 | Holm p |
|---|---|---|---|---|---|
| `guard/mlp` minus `direct3/mlp` | mixed | -3.089 | [-3.400, -2.778] | 1 / 0 | < 0.0001 |
| `guard/mlp` minus `direct3/mlp` | mux | -3.667 | [-3.815, -3.519] | 0 / 0 | < 0.0001 |
| `direct3/mlp` minus `direct/mlp` | mixed | +4.074 | [+3.688, +4.459] | 128 / 0 | < 0.0001 |
| `direct3/mlp` minus `direct/mlp` | mux | +2.880 | [+2.758, +3.003] | 128 / 0 | < 0.0001 |
| `guard/mlp` minus `direct/mlp` | mixed | +0.985 | [+0.848, +1.122] | 125 / 0 | < 0.0001 |
| `guard/mlp` minus `direct/mlp` | mux | -0.787 | [-0.865, -0.708] | 5 / 0 | < 0.0001 |
| `reuse/mlp` minus `fresh/mlp` | mixed | +0.151 | [+0.075, +0.226] | 72 / 9 | 0.0011 |
| `direct/full` minus `direct/mlp` | mixed | -1.319 | [-1.495, -1.144] | 8 / 0 | < 0.0001 |
| `direct/full` minus `direct/mlp` | mux | -1.081 | [-1.173, -0.989] | 3 / 0 | < 0.0001 |

Several single-fit policies commit identical tables in this design: `licensed`
equals `fresh` on both tasks (no licence, hence no reuse), `guard` equals `reuse`
on `mixed` (no withdrawal), and `reuse` and `ttl` equal `fresh` on `mux`. Every
paired difference of such a contrast is zero. These rows are reported with t = 0
and a two-sided p of 1 and enter the Holm family with p = 1, because the protocol
adjusts every secondary row. Leaving them out would lower some adjusted values,
for example `reuse` minus `fresh` on `mixed` from 0.0011 to 0.0005 and `guard`
minus `reuse` on `mux` from 0.74 to 0.28; no registered decision depends on them.

Training the direct network three times as long is worth three to four points.
That is more than any gate adds, and it adds on both tasks. At a fixed training
amount stored answers help by 0.15 points on `mixed`; under equal time the
effect is gone.

### Check the records

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python studies/production/audit.py studies/production/confirm_capped.xz --design studies/production/design.json --board \
  | cmp - studies/production/confirm_capped.json
python studies/production/audit.py studies/production/confirm_fixed.xz --design studies/production/design.json --deep --workers 8 --board \
  | cmp - studies/production/confirm_fixed.json
```

The first command replays every recorded table against the simulator, recomputes
every score and contrast and applies the release rule. It produced the same
bytes on a second host. The second command also trains all 3840 streams of the
fixed design again. On the workstation every table came out identical. On a
second host with another processor and PyTorch build 3770 streams were
identical and 70 relational streams differed in 145 table entries, 69 of them
fits with 36 updates; `--deep --drift` lists them
([confirm_fixed_second_host.json](confirm_fixed_second_host.json)). No
registered contrast changes. The capped design measures CPU time, so its
records cannot be regenerated bit for bit and are kept as they are.

The raw pilot records are not in Git. Their SHA-256 are in the P6 node record
and the files are attached to the GitHub release.

## Cost of selective execution (P5)

`cost.py` times the direct path, the dense pass and partial selections of the
relational branch, memo lookups, host and device copies and a training step,
with warm-up kept out of the samples.

* On small boards a fixed overhead per call dominates. On the CPU, running the
  branch on 1/16 of 64 six-bit rows still costs 77 % of the dense pass; only an
  empty selection removes the cost.
* On the GPU a partial selection costs more than the dense pass in 30 of 36
  configurations: 6 % to 53 % more in every six-bit and 3x3 configuration and
  4 % to 14 % more on the 9x9 board up to batch 64. On the CPU only 2 of 27
  partial selections were slower than the dense pass, both on six-bit rows at
  batch 16. `dense_above` lets certified selection run the whole batch instead.
* Selection scales with rows once tensors are large: a 9x9 board at batch 256
  on the CPU drops from 127 ms to 45 ms at a quarter of the rows.
* A memo implemented in Python pays on the CPU and for large networks. For a
  small network on the GPU at batch 1024, building the keys costs more than
  evaluating the batch.

## Search adapter (P7)

`search_check.py` fits a policy and value network to exact minimax targets on
half of the positions of tic-tac-toe, plays from all 72 two-ply openings from
both sides against exact minimax and against a seeded random player, and
judges every move with the exact solver. The opening is the unit of analysis.

* No illegal move. With a memo per game or per match the search plays exactly
  the moves it plays without one, with 14 % to 15 % fewer evaluations per
  game and 84 % fewer per match (relational `full` network: 14.8 % and 83.5 %;
  convolutional `cnn` network: 14.4 % and 83.8 %).
* Search with 32 simulations raises the share of sound moves over the network's
  own policy: +0.032 [+0.014, +0.051] for the relational network against exact
  minimax.
* At equal simulations and at equal CPU time the relational network is not
  sounder than the convolutional one.

`python studies/production/search_check.py --judge studies/production/search_check.json.xz`
recomputes every table from the recorded moves.

## QUARTZ adapter (P8)

`quartz_check.py` drives the released QUARTZ 1.3.0 server binary through
`clipr_net.quartz` on the lane `tictactoe`: all 4520 reachable positions twice,
every seventh position again through two move orders, 144 games against exact
minimax, and a memo with crowded slots whose every hit is asked again. QUARTZ
was used as released; nothing in it was changed.

| Way | Legal | Sound moves | Repeat differs | Board vs history | Order differs | Games kept | p50 / p99 round trip |
|---|---|---|---|---|---|---|---|
| direct | 4520 | 4408 | 0 | 0 of 628 | 0 of 628 | 122 of 144 | 0.60 / 0.70 ms |
| cpu | 4520 | 4453 | 0 | 0 | 0 | 128 | 0.08 / 0.66 ms |
| gpu | 4520 | 4405 | 0 | 8 | 10 | 120 | 0.09 / 1.93 ms |
| both | 4520 | 4405 | 0 | 8 | 10 | 120 | 0.08 / 1.86 ms |

* The same request always gets the same answer, also across server processes.
* With the GPU evaluator the answer depends on the history of the request, not
  on the board alone. A cache keyed by the board would be wrong there. The memo
  keys on the whole request; all 4520 hits per way were confirmed.
* Without an evaluator, the state of a host without CUDA, `gpu` and `both` are
  refused with a typed error and the adapter can ask the direct search instead.
* With the evaluator attached, one request in several thousand was answered
  with `evaluator_call_failed` and was answered normally on the next try.
* The direct search is unchanged by attaching the evaluator.

`python studies/production/quartz_check.py --judge studies/production/quartz_check.json.xz`
recomputes the table from the recorded moves.
