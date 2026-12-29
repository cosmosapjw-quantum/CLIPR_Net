# Learning an unknown response between two unknown ports

[Design](PLAN.md) · [Theory checks](check_context.py) · [Observation design](orbits.py) · [Neural reader](../../extensions/discovery/src/clipr_discovery/context.py) · [Records](rows.jsonl) · [Follow-up](confirmation.json) · [Board test](games/PROTOCOL.md)

The base is bca7189dd14cc32d94e24e1f261616a76f14826e. The opt-in wheel in packages/clipr-net-discovery/v0.2.0 preserves the product reader and core defaults. No game action was enabled.

## What changed

The earlier experiment specified multiplication. Here each public context has a hidden coordinate in each bank and a stable unknown binary response table. Eight ports per bank independently show twelve symbols under the primary sampling design. The targets have six row and six column roles with two representatives per role. Each role responds positively to three partner roles. An independent flip corrupts 5% of outcomes in expectation. One answer per display is fixed before the exact correctness report two decisions later. All answers within one phase are precommitted. The vectorized delivery drains the queue at phase end. There is no simulation of device waiting. Calibration reads all sixteen symbols, queries read two. The simulator still generates all sixteen and the cost is charged.

The reader receives no address, table, multiplicity or role labels. It does assume the banks, a single interacting port in each, an alphabet and an observed context. It exhaustively selects the empirical least-squares table maximizing the sum of squared signed cell counts divided by occupancy. Wrong addresses have zero conditional mean under the balanced independent model. The coarsest role classes are identical response rows and columns, unique up to permutation under full support and symmetric noise below one half. There are 72 labelled admissible four-role tables but only one equivalence class under row and column permutations. With six roles there are three classes. Training uses ranks 3 and 4, evaluation uses an unseen rank-5 class.

## Tests and interpretation

| Control | What is being tested |
|---|---|
| Direct | Nonlinear map on count, balance, length-three path and higher moment features, without explicit partner selection |
| One pass | Replace four higher powers by learned profile attention and reconstruction |
| Two passes | Revise attention from a provisional completion and use it to combine original evidence |
| Exchange | Swap the attention matrices of adjacent independent contexts with labels and input statistics held fixed |
| Fixed affinity rule | Train the same readout with the two affinity coefficients fixed at initialization |
| Prior on multiplicity | Know that each role occurs twice, solve two maximum-weight matchings and vote on blocks |
| Greedy merging | No given class size. Pool rows and columns independently using the change of integrated Bernoulli likelihood. Added after seeing the matching diagnostic. |

Calibration and testing are separate in every world. A missing combination is a query at an empty true cell with both symbols individually observed. No support examples were removed to create this subset. The timed analysis uses six fits per neural method. At 192 observations all 384 addresses were found. On 25,967 missing queries the direct, one-pass and two-pass readers gave 82.87%, 86.18% and 86.24%. At equal training observations (128 updates) the same readers gave 83.27%, 85.79% and 85.33%. Only 413 queries had unseen underlying role combinations. Run-level intervals in summary.json use Student's t with five degrees of freedom. Sign randomization is two-sided and assumes symmetry of paired differences. No query-level independence, multiple-testing correction or population speed guarantee is claimed.

The initial six runs per reader took 26.54, 26.67 and 26.83 seconds in total on one logical CPU. The data, training and fixed evaluation are charged. Import, warm-up, writing, repeated diagnostic interventions and replay are separate. Four seconds per fit on the first clock to reach the ceiling, with a possible final-step overrun, precede full evaluation. There is no padding or hard deadline guarantee. See [fresh-seed design](SECONDARY.md). In that comparison one learned pass reaches 86.22%, against 83.82% for frozen coefficients and 83.18% for direct. A supplied multiplicity yields 91.35%. The neural advantage reverses under one distinct-profile control. The results support one learned restoration in a limited class. They do not establish a general need for repeated revision or superiority over an unrestricted direct function.

## Why observations connecting two descriptions matter

Assign each symbol to one of two unobserved colours, one representative per role per colour. The same sampling pattern is used at all ports. When only matching colours are observed, the rank-five table admits 24 equally likely relative alignments, with balanced predictions on every crossed cell. A third observed block can fix the alignment. The networks are tested on passive sampling with noise.

A separate exact design grants complete diagonal blocks and allows a choice of noiseless calibration cells on one off-diagonal block to predict the other. Each question requires one tick, each bit is drained after the final tick. Without waiting between those ticks, exact recovery needs 9 fixed, 6 two-decision-delayed or 5 immediately adaptive questions. For 5 delayed observations the optimum is 840/864. orbits.py enumerates fixed subsets and solves posterior recursions. certificate.py uses an independent model of a cyclic shift and three flips, lower bounds and forward simulation. check_confirm.py verifies a second six-step policy which does not use the third answer prematurely.

## Reproduce

Use a clean checkout from the repository root. A CPU build of PyTorch is sufficient. Reference runs used Python 3.12.13, NumPy 2.4.4, PyTorch 2.11.0+cu128 on the CPU of a Ryzen 9 5900X. Pin one available logical CPU where possible. Do not disable assertions.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
B=packages/clipr-net-discovery/v0.2.0
(cd "$B" && sha256sum -c SHA256SUMS)
python -m pip install "$B"/clipr_net_discovery-0.2.0-py3-none-any.whl
python -m unittest discover -s extensions/discovery/tests -v
cd studies/context
python check_context.py | cmp - context.json
python orbits.py | cmp - orbits.json
python certificate.py | cmp - certificate.json
python audit.py | cmp - summary.json
python check_confirm.py | cmp - confirmation.json
python replay.py --refit
```

The refit repeats the recorded update counts and verifies every weight, outcome summary and 128-step checkpoint. Without --refit it loads the learned weights. New clock experiments use run.py and confirm.py, each writing JSON lines to stdout. Send the streams to new paths. Timings, update counts and downstream results can vary. Run partition.py for the additional statistical comparator. It does not receive the multiplicity, target table or noise rate. Its raw timings will differ. The separate archived game scripts require the pinned Quartz checkout, see games/PROTOCOL.md. For a clean distribution rebuild use Python 3.12, setuptools 84.2.1 and packaging 26.4 with build.py and an empty output directory.

## Evidence and limits

The public evidence follows the mathematical and implementation checks. Design, literature comparison and exact enumeration precede the neural trial. Address identification, partial coverage, and the conditional information obstruction are distinct. A one-pass attention calculation can be compiled into a direct conditional statistic. The finite advantage of adaptive observation does not prove a lower bound on neural depth. The board test uses archived scores and counts acquisitions only. It cannot certify a new engine win rate or latency. Retain the core policy and withhold a deployment claim.
