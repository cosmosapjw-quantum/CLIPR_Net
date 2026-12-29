# Delayed selection and replacement on learned regions

Read THEORY.md for the assumptions. This is a CPU study of an action-independent binary target. Inputs and the diagnostic table are specific to this family.

## C1 · Endpoints

The decisive comparisons use a full training, table, inference and control CPU budget. All twenty policies had the same five conditions, eight worlds (27861 through 27868), 24 paired streams per world and 4096 ticks per condition. The independent unit for intervals is a world. Report all-condition accuracy, changed-region exact active signed support and actual elapsed time separately. Time budget tolerance is 3% across totals. No sample was added to consume idle time.

## C2 · Mapping

From the repository root the study uses studies/blind/readers/fit.py for the generator of initial pairs and cuts, stream conventions, fingerprints and training barriers. src/clipr_discovery/unpaired.py in extensions/discovery provides the PyTorch Reader and segmentation. Its independent copy is unnecessary. run.py sets the new mean, draws the changed stream and estimates the field via 128-row updates. Inputs are the ordered z cell and a permutation of signed identity numbers. The fallback is marginalized by the online law. C++ sees a correctness bit based on the old output at t-2 through release. It cannot use the retrospective alternatives, cut points or affected mask. An index number in a score table denotes a slot in the fitted matching, never a ground-truth partner. Raw kernel pointers are internal to this trusted simulator.

## C3 · State

diagnostic.py builds the finite likelihood and compiles pooled coefficients. The 96-cell partition uses price 2. The three largest greedily disjoint coefficients are kept. In diagnostic.cpp the states ACTIVE, FIT and VALIDATE increment a local version at transitions. A slot-conditional likelihood maximizer selects the extra comparison before the current signs, with one pseudo-random exploration in eight visits. Strongest and random refer to which alignment is retained alongside majority correctness. Full stores a dissent category. During fit and confirmation the issued vote is one nonsuspect slot (second if the first was suspected, otherwise first). Validation checks the proposed and old votes only on disagreements. Ordered equality returns immediately, an unordered equality may consume the validation cap. Disagreements ending in ties during numerical comparisons use a tolerance of 1e-11 for likelihood leadership. The entropy prior has twelve entries. In its one-product version the chosen value and identity travel in the lag queue only on anchor disagreement. The weak-surrogate amplitude .72 is approximate for a changed dominant vote.

## C4 · Schedule

A, C and R are separate studies with exact or conditional comparisons. Here each reader runs with frozen, rolling, error, top, random, select, full, dense, info and cycle. Error uses only decision correctness followed by dense repair. Select combines conditional observation and gated six-pair repair. Dense switches just that repair to 28 moments. Info and cycle switch it to a single posterior observation. Every rejection leads to dense repair at the next alarm. Rolling uses the most recent 192 rows, refreshed every 32. All variants share decision order and exogenous outcomes. Decisions in different conditions start from fresh state. Only the middle interval changes, beginning at tick 640 until 3200 exclusive or until 704 for short. The first and last two labels of an episode are governed by the same lag as the interior. The last two commitments are scored retrospectively and never released inside it.

## C5 · Commands

In a checkout, with the Python and GCC environment in env.txt, use one CPU thread. From the repository root run

```sh
export PYTHONPATH="$PWD/extensions/discovery/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python -m pytest -q -p no:cacheprovider extensions/discovery/tests
cd studies/probe/trial
python reference.py
python run.py replay-fixed replay-timed
python aggregate.py
python optimized.py > timing-repeat.json
```

For new timing data use a separate checkout without timed.jsonl and fixed.jsonl in this folder and run python run.py timed fixed, then aggregate.py and optimized.py. The writer refuses to overwrite an existing run. The JSONL files record processor and elapsed seconds per phase, realized steps, fit and table hashes, exact decision trace hash and compact audit counts. Aggregate stores total CPU and wall seconds and mean online milliseconds per world. The first pass is charged. The other four fixed-exposure passes are timing repeats. Fixed runs share 384 training updates within each reader and world, charged in full to each policy. Independent time-budget fits carry the remaining processor time across worlds, reserving 80 ms for rolling and 28 ms otherwise before fitting. Offline test-stream creation, post-hoc diagnostics, process start, warm-up and C++ compiler invocation are excluded. Training generation, neural backward and parameter updates, graph and table construction, queue maintenance, sampling, state changes, comparison and audit writes are included.

## C6 · Verification

The installed research wheel passed 33 tests using the runtime dependencies of the PyTorch environment. A separate build-only Python environment did not contain NumPy. Pointing the runtime at the installed wheel fixed that test setup. Both extra distribution builds matched, including a wheel from the sdist. The implementation was also tested from source. In the repair experiment two NumPy versions initially broke near-ties differently. First index within 1e-11 of the maximum produced identical JSON on both hosts. In this experiment two independent likelihood sums differed by 8.88e-16, enough to change 1,017 state rows. Consistent tie treatment restored agreement. No time values were replayed as measurements.

## C7 · Scientific checks

Moment initialization and adaptive monitoring covered 74.52% of affected visits after weak replacement with the correct active signed graph, strongest 60.28%, random 71.87%, full 74.74% and rolling 85.40%. Every weak-change stream in the adaptive moment arm had at least one such visit, versus zero of 192 short ones. Correct graph ignores slot order. The recorded delay is the first affected visit with that graph, capped at 2560 or 64. The analogous suspended-state metric is not a detection timestamp or defined as an alarm for a rolling estimator. Weak-change average accuracy increased .597 points vs strongest but decreased 1.145 on dominant replacement. The aggregate adaptive-minus-rolling accuracy gap was -.315 points [−.413,−.217]. Full minus rolling was +.001 [−.042,.044]. A paired t interval here is descriptive, without adjustment for many comparisons.

## C8 · Timing and precision

CPU totals ranged 6.389 to 6.421 seconds, spread 0.497%. Elapsed totals ranged 8.025 to 10.265 seconds on a shared workstation. These are not equal elapsed deadlines. In the fixed-exposure runs the neural adaptive arm achieved 86.91% versus its 82.19% at matched CPU. The direct moment adaptive arm had 89.02 and 89.04%, respectively. After the main design we retimed with a 256-pattern product table for rolling (optimized.py). Each of seven moment policies was executed in randomized order in ten passes per world, first untimed for the summary and compared with the original trace. Mean elapsed medians were 41.42 ms rolling, 26.99 ms select, 25.88 ms full for 491,520 decisions. Static lookup initialization excluded. The complete vote record is cheaper than selecting one in this example. Input cost and actions differ in an engine.

## C9 · Independent implementation

reference.py evaluates a second scalar law with an integer probability table and a two-region fixture. Against production of the same fixture by the compiled controller, 36,864 decoded-packed comparisons matched for SELECT and FULL, including 42 adoptions and 76 expired pending reports in total. Ten future-outcome perturbations verified decision prefixes. All 160 timed and 160 fixed configurations reproduced the model parameter, table and trace hashes and per-case outputs. These are 160 independent timed fits plus 16 shared fixed fits, not 320 independent training runs. Across both panels there are 157,286,400 committed test predictions before timing repeats.

## C10 · Disposition

Keep the extension opt-in. Direct estimates remain stronger. Full dissent is attractive when votes already exist. Information-directed retention helps one fault family, but the cost of dispatch and search is real. The graph changes online while the neural encoder and fitted region boundaries stay fixed. No real-game strength claim or production release. For a repeat in another application measure the cost of fetching a previously unavailable relation and evaluate the latency of a short event separately.
