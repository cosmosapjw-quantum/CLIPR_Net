# Precommitted contrasts under single observations

## Replay

Use a disposable checkout, with the package and study dependencies installed, from the repository root. The two checks regenerate CSV and JSON summaries. Record digests before and after if comparing local outputs. Training logs are exclusive-create XZ streams. The graph diagnostics use the reference CPU build of PyTorch 2.8.0 and NumPy 2.3.5. The timing, fixed-step and secondary online trials ran on PyTorch 2.11.0+cu128 in CPU mode, Python 3.12.13, NumPy 2.4.4, one logical processor of a Ryzen 9 5900X.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python studies/locked/audit.py
python studies/locked/check_online.py
python studies/locked/graph.py > /tmp/clipr-graph.json
mkdir -p .tmp
python studies/locked/run.py .tmp/timed.xz
python studies/locked/run.py --fixed .tmp/fixed.xz
python studies/locked/online.py .tmp/online.xz
```

To audit new training outputs, place those three XZ files beside copies of the two audit scripts in a separate directory. The timing runs used Linux taskset on logical processor 7. Expect variations with hardware, load and numerical libraries. The precomputed estimates are score differences in points across paired seeds. Intervals use a Student reference with seven degrees of freedom and no family-wise adjustment. See [Korean results](../../docs/locked_ko.md).

## Statistical contract

A stream has 16 blocks of 4096 reads. Four exploratory arms get 128 distinct slots each, stratified by arm and randomized without replacement from the first 4088 slots. Feedback matures after eight slots. All 512 exploration outcomes enter the next full-data fit. Non-probe results count only toward the endpoint. No final retraining is required. Each trial starts at the known default (0.6). The simulator uses independent uniform six-bit contexts. It switches at zero-based indices 17685 and 42713. Mixed uses a signed product, mux a switch between bits. The middle regime uses random signs. Net points equal 100 times accuracy minus 0.25.

The estimator targets the difference between two action tables on each arm's own randomized probe times. Let w_a be the indicator of choosing a under the restored table less that under the direct table. With m probes per arm, record

    G = sum_a [(0.5 - 0.6) mean_X w_a(X) + mean_i w_a(X_ai)(Y_ai - 0.5)]
    M = sum_a mean_X abs(w_a(X))

The context average is exact over 64 states. Conditional on the prior record, assigned times and frozen tables, G is unbiased. The current Bernoulli bit has no influence on the current pair, forecast or gate. Every centered probe summand is bounded by 1/m with variance bounded by E abs(w_a)/(4 m^2). For predictable inclusion A, apply the exponential Bernstein bound and Ville's inequality in both tails. With probability at least 0.95 simultaneously over completed prefixes of a given run, the magnitude of the cumulative selected error is at most

    log(40)/16 + 16 sum(A M) / [8 m (1 - 16/(3 m))].

The error is exactly zero at zero disagreement mass. The test also applies with A=1 for all blocks. It says nothing about future signs, an unseen logging distribution or the best method chosen after the fact. Delays are bounded here. Dropping late outcomes on the basis of their values would invalidate it.

Train two half-sample predictors on alternating observations per arm and score each on the complementary fold. Average their G values for z. Fit a third predictor on all observations for deployment. In fixed-step mode each fold is independent of the opposite fold conditional on the allocation, but the scores are dependent. A global time allocation may couple the fold sizes in optimizer steps, so wall-clock z is treated only as a forecast. Even exact cross-fitting does not remove post-selection bias. For two fair Bernoulli observations against a 0.6 default, use the alternative iff the training bit equals one. Only (1,1) yields a positive cross-fit score. Its score is +0.4 and its true gain is -0.1.

CV selects z>0. Adjust selects f=z+c>0 and updates c by 0.25 A (G-f) after maturity. The sum of A(f-g) for true gain g equals the sum of A(G-g) less 4 times the final c. This controls cumulative signed calibration on selected blocks only. Logs store scores for post-run boundary checking. A secondary run after inspecting the main results uses the sequential boundary directly. It fits once and projects every time, then adopts iff cumulative previous G on all blocks exceeds the boundary. This separate exploration reuses the same seeds.

## Raw records

timed.xz and fixed.xz contain a JSON metadata line then one JSON object per trial. The rows are chronological. The hex string stores three rows of 64 uint8 decisions in order direct, projected, internal base. Updates describe fits following that row. The audit reconstructs every selected hit, gain, gate, true mean and prefix boundary from committed tables, verifies the correction identity and checks fixed-step equality across deployment rules. It does not retrain timed networks. In online.xz each row is [take, prior lower bound, G, M, hits, hex pair, updates]. No posterior simulator probabilities enter training. Source digests are in the repository manifest.

The primary time target of 1.500 s includes generation, exploration, fitting, inference, score updates and recording. Package import, common warmup, disk writes and offline audit are excluded. Each fit gets at least one step. The learner estimates the cost of one more optimizer step from elapsed time and may overrun. No run is dropped or padded. The aggregate upper bound of 1.504 s observed for the timed streams was not a preassigned hard deadline.

## Cross-host replay

The synthetic means are integer multiples of 1/20. The offline audit uses integer counts with denominator 20 × 128 × 64 for a policy difference and checks that the generator still obeys this restriction. A matrix product on floating means previously caused cross-host differences no larger than 4.45e-15 in four retrospective CSV fields (oracle, naive, resid, internal). Raw decisions, estimated gains, scores, interval summaries and training code are unchanged. Use the current source checkout for byte-stable CSV replay. The original v0.2.0 tag preserves the first export.
