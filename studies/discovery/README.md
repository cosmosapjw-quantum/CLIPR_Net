# Discovering two individually uninformative entries

The optional [distribution](../../extensions/discovery) lives alongside CLIPR-Net. Install the [wheel](../../packages/clipr-net-discovery/v0.1.0) from this checkout. The distribution version is independent of the engine and the core package. It changes no search defaults.

```sh
(cd packages/clipr-net-discovery/v0.1.0 && sha256sum -c SHA256SUMS)
python -m pip install ./packages/clipr-net-discovery/v0.1.0/clipr_net_discovery-0.1.0-py3-none-any.whl
clipr-discover --method bands --seed 2812
python -m unittest discover -s extensions/discovery/tests -v
python studies/discovery/check_limit.py | cmp - studies/discovery/limit.json
python studies/discovery/audit.py | cmp - studies/discovery/summary.json
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python studies/discovery/replay.py
```

## Claim and counterexample

Each of two banks holds K fresh independent fair signs. A single fixed cross-bank address and a hidden persistent sign determine a binary outcome through multiplication. The reader commits once per trial, then learns whether its answer was correct two decisions later. That bit reveals the binary label. The simulator integrates out unseen signs and drains pending feedback. Delay is logical and decisions within a phase cannot use its feedback. We supply the family of products. The discrete addresses and a scalar PyTorch coefficient are learned. This is a constrained test of discovering a useful pairing. It cannot establish autonomous discovery of a general role vocabulary.

For a particular candidate pair, under independent random reference labels, its likelihood stays one until the first joint observation fixes its sign. Each later contradiction kills that candidate. Otherwise its likelihood doubles. Denote by M the number of released pair exposures, D the number of distinct pairs, and F the number eliminated. Summing conditional contradiction probabilities gives 2 E[F] <= E[M-D] and F <= D. Since every positive likelihood is at least one, the expected maximum likelihood is at most 1 + E[F]. Divide by K squared under a uniform prior. With one pair per trial and 4,608 sign reads this gives at most 769/4096 for K=64, even with prompt feedback.

For groups of h entries per bank and r trials for each group pair, normalize sign records by their first observation. Under random labels each side samples h independent records from m=2^(r-1) possibilities. Let S count distinct left records. If q=E[(1-S/m)^h], the chance of any compatible record under the reference law is 1-q^((K/h)^2). Each compatible pair has likelihood m. Thus success is m times this chance divided by K squared. For h=32 and r=18 this gives 98.454% under the same sign budget. The two schedules consume different numbers of labels and have different durations. If the hidden sign changes independently and fairly every trial, even observing both full banks reveals no address.

## Implementation and evidence

| Stage | Reproducible check |
|---|---|
| R1–R2 | Observation contract and falsifiable prediction in [DESIGN.md](DESIGN.md), before timed tests |
| R3–R5 | Reference law, occupancy and finite optimal one-pair decisions in [check_limit.py](check_limit.py) and [limit.json](limit.json) |
| R6–R7 | For d allowed errors at least one of d+1 disjoint bands must match in a valid orientation. Verify the union, preserving the exhaustive tie rule. Fall back to tiled scores for excessive collisions. |
| R8–R9 | Fresh confirmation, null and reversal controls. Separate monotone fixed-score games from noisy product tasks. |
| R10 | Require identical paired decisions. Count both processor and elapsed time, including discarded work. |
| C1–C3 | Input validation, exhaustive readers, band matching and bounded fallback in the distribution |
| C4–C5 | Scalar PyTorch fit, delayed feedback, fixed training and independent confirmation in [experiment.py](experiment.py) |
| C6–C7 | Full matrices and raw failures in [trials.json](trials.json), followed by a stronger comparator on fresh seeds in [tiled.json](tiled.json) |
| C8 | Exact menu and archived board checks in [reply_pairs.py](reply_pairs.py) and [results.json](results.json) |
| C9–C10 | Aggregate from raw rows, replay deterministic results, build twice, compare the wheel from the source archive and run installed tests |

The clean grouped reader found 1,006 addresses out of 1,024. Individual correlation ranking found zero. For the noisy comparisons, both readers pay for the same requested signs. Verification uses exactly the same acceptance rule. Each timed task includes discovery, fit, 32 confirmation trials and 512 predictions. Cost excludes interpreter and library startup, warmup and writing files. At K=16,384, reading the discovery arrays alone costs 7,864,320 signs.

| K | Median elapsed ms, indexed / tiled | Correct of 8,192 for each | Fits completed, indexed / tiled |
|---:|---:|---:|---:|
|512|7.55 / 4.24|8,116|1,234 / 2,242|
|4,096|37.89 / 52.51|7,844|264 / 218|
|16,384|144.25 / 724.12|8,116|67 / 13|

The fixed comparison has 16 paired seeds per size. The last column uses two five-second windows per method with reversed order and shared prefixes. The clocks check deadlines cooperatively. The last task receives no credit if it crosses either limit. The largest overrun was 11.42 ms or less. The earlier full-matrix reference overshot a 2.5 s ceiling by up to 2.0762 s and cannot support a matched-time claim at the largest size. The gain at large K concerns throughput. At small K sorting costs too much. No general speedup, hard deadline, GPU result or increase in playing strength follows.

## Reproduction

Use a single pinned logical CPU and one thread per numerical library. Run experiment.py and tiled.py as separate processes and redirect JSON to fresh files. Timing varies. The archived runs used a Ryzen 9 5900X. For deterministic comparison replay.py runs 192 fixed tasks, the 1,024 clean tasks and six groups of 128 control tasks. The audit separately checks the common saved prefixes of the timed trials. It does not assert equality of unrecorded timed outcomes.

For the game replay, supply a Quartz checkout at 362a7d2b6ce46e55cade003a487def94212961b7 with its archived shallow data. Run from the repository root.

```sh
python studies/discovery/reply_pairs.py "$QUARTZ_CHECKOUT" studies/access/az.json | cmp - studies/discovery/results.json
```

A new reply can lower only the corresponding fixed move score. A reachable move must have all earlier moves lowered, so it suffices to test prefixes of that order. Stop if the best already corrected score blocks the next move under fixed tie priority. The same set of winners was recovered with 2,153 of 8,105 nominee looks on 2,048 boards. Fourteen boards contained a pair with a strict gain over the shallow choice despite neither singleton gaining. This uses a deeper audit of the same fixed menu. It does not prove that the best reachable choice can be selected in live search. Shared updates, new nominees and order-sensitive values require another argument.

To rebuild, use Python 3.12 with setuptools 84.2.1 and packaging 26.4. Run `python studies/discovery/build.py /path/to/empty-directory` from a clean checkout. Compare the files with the saved checksums. Distribution builds use the extension sources alone. The scripts, raw observations and controls remain in this study directory. The parent repository version and release policy are independent.
