# When a different observation is necessary

The tasks separate a summary of a situation, a representation of an object's present function, and an actual read whose address can depend on the last response. The most informative positive result here is a negative control on an architectural claim. One learned dictionary over a selected triangle suffices at the stated interface. The reader can leave the neural computation graph fixed even when the active relation changes after every reply.

## Evidence and limits

The public-context fit used PyTorch CPU, 8 seeds and 3 models. A 288-weight reader attained 49,152/49,152 on the common unseen-size comparison. The matched fixed-address intervention got 30,920. Its analytic ceiling is 5/8 in expectation. In search.py the simulator keeps the gradients private until delivery. The diagnostic called count uses the target to construct an artificial display. It is a simulator sanity check and provides no evidence of learning.

The next 32 fits used 8 seeds on two distinct translated arrangements with equal two-point counts. The theoretical two-step ceiling for pair counts is 29/49. In fixed-time tests the trained pair, triangle, convolution and field readers got 59.04%, 100%, 56.87% and 58.07%. Pair collisions concern pooled cyclic statistics, not all conceivable pair features. The existing pair of arrangements is documented by [Callender and Hall](https://myweb.fsu.edu/ccallender/z-relationhandout.pdf).

An exploratory follow-up used 24 fits on fresh seeds. Freeze each spatial encoder, choose one coordinate by its unlabelled range and center and scale it, or do this on triangle counts and keep the winning count. All three solved this noiseless two-template problem. Only the last one skips most feature calculations. The strongest cheap reader transferred to a longer task. At four paid reads, each schedule calls the network four times. The one, two, three and four round schedules got 50.81%, 62.58%, 62.54% and 100% in timed tests. Addresses are learned. The schedule and sign inversion rule are supplied. Neither the number of useful roles nor access to entirely new game rules was learned.

The observed joint interaction was 5423/32768 on a fresh paired population. The theoretical value is 8/49. These contrasts are not three independent replications because the three decoders agree on the same trials. The numerical ceiling calculation assumes iid continuous random keys. Sorting keys in floating point permits rare ties.

The eight frozen self-play predictors in the ring game support a marginal comparison of two fitted root controllers. The mean advantage of a role-weighted discrepancy is four wins in 4096 held-out starts. It is unresolved, and fixed exploration won two more games at lower cost. No self-play charge is claimed for these already available weights. Quartz experiments are in [the independent engine repository](https://github.com/cosmosapjw-quantum/quartz/tree/362a7d2b6ce46e55cade003a487def94212961b7/tools/access). The finite policy is game independent within its observation and backup interface. The observed 576 games support no promotion over depth-matched direct play. No runtime default has changed.

## Reproduction

Use this directory, Python 3.12, NumPy 2.4.4, PyTorch 2.11.0, a single pinned CPU, assertions and a writable scratch directory. Set QUARTZ to the checkout at the linked commit. A study of an observed property requires regenerating the appropriate dataset. Parameter initialization, fitting and held-out generators are in the scripts. No issue-time address labels or teacher gradients are needed for training.

```sh
set -eu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
OUT=$(mktemp -d)
python bounds.py
python check_roles.py
python roles.py | cmp - results.json
python cycles.py | cmp - finite.json
python utility.py | cmp - utility.json
python check_az.py az.json
python report.py "$QUARTZ" | cmp - summary.json
taskset -c 4 python search.py "$OUT/learn.json"
taskset -c 4 python collision.py "$OUT/hidden.json"
taskset -c 4 python contrast.py "$OUT/contrast.json"
taskset -c 4 python replay.py "$OUT" "$OUT/weights" >"$OUT/interventions.json"
taskset -c 4 python rounds.py "$OUT/weights" >"$OUT/rounds.json"
taskset -c 4 python az.py >"$OUT/az.json"
```

Run on available logical cores. Historical ring measurements were taken on CPU 2. Wall-clock runs change with scheduling. The trained hidden-display tensors were also saved in a separate private archive. With that archive, replay.py accepts the archived JSON directory and weight folder directly. It performs intervention checks and compares fresh probe counts to every saved fit. The transfer test also verifies all 192 name-word pairs in each selected triangle reader. The fixed public fits are represented by observations and code only. The second family stores all trained hidden-display fits. The fixed address control uses the same trained parameters as the corresponding conditional reader. Overruns are reported in the raw times. The last over-limit serving batch earns no credit. Independent audits and archival work are excluded from service.

## Trace of the investigations

| Step | Theoretical question and result | Implementation and check |
|---|---|---|
|1|Specify common maximizers of a decision within a summary class.|Check a shared action, a conflict and a tie in roles.py.|
|2|Separate interaction of values from interaction of decisions.|Compare alternating cycles to potentials and orders in cycles.py.|
|3|Specify information available before spending a read.|Check a missing layer by enumeration of compatible worlds.|
|4|Prove the premature-link bound by conditioning on first observations.|Optimize finite batch schedules in roles.py.|
|5|Test when independent additive measurements can be ranked once.|Compare all 21,875 finite binary cases in utility.py.|
|6|Allow a third alternative to change the next useful observation.|Evaluate all sign assignments with delayed single-bit feedback.|
|7|Expose context and vary list size without retraining.|Fit direct and residual readers in search.py.|
|8|Keep every pair count constant and hide both contexts.|Run collision.py and the independent count calculation in bounds.py.|
|9|Test interaction between two useful discoveries and transfer across path length.|Calibrate contrast.py and reproduce withheld context and rounds.py results.|
|10|Distinguish an optimal query from a stronger player.|Check paired ring decisions, native game scores and both clocks with report.py.|

The exact sums, test scores, timing measurements and intervention results have different meanings. In particular an advantage under a restricted observation interface does not prove a neural architecture necessary.
