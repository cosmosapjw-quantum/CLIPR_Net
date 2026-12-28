# From one observed move to candidate support

This research directory does not change default scoring, training, installation, tags or release status. Use a clean checkout of this branch. The observed environment was CPython 3.12.13, PyTorch 2.11.0+cu128 using CPU only here, NumPy 2.4.4, SciPy 1.18.0, Ryzen 9 5900X. The separate real Quartz implementation and evidence are at https://github.com/cosmosapjw-quantum/quartz/commit/24e10259a21143dfdbdb8fdcb32a1933172016ee .

## Reproduce

Run from the repository root in Bash with the indicated dependencies and pytest installed. Do not run Python with assertions disabled. The temporary directory is for new outputs. No training weights, hidden labels or device are required to recount.

    export PYTHONPATH="$PWD/src:$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
    d=production/omission
    w=$(mktemp -d)
    sha256sum -c --quiet SHA256SUMS
    python -m pytest -q -p no:cacheprovider studies/omission
    python -m studies.omission.recount > "$w/results.json"
    python -m studies.omission.audit_second > "$w/second.json"
    python -m studies.omission.audit_common > "$w/common.json"
    python -m studies.omission.robustness > "$w/sensitivity.json"
    for f in results second common sensitivity; do cmp "$w/$f.json" "$d/$f.json"; done
    python -m studies.omission.roles.geometry > "$w/geometry.json"
    python -m studies.omission.roles.support > "$w/support.json"
    python -m studies.omission.roles.noisy > "$w/noisy.json"

See roles/theory.md and correction/experiment.md for independent numerical hypotheses and limits. The geometry output uses floating point spectral decompositions. Compare projectors, not signs of individual vectors. To regenerate delayed episodes work in a private copy, as challenge.py and fresh.py write alongside their own source.

For a full replay with the original step counts in this environment, execute

    python -m studies.omission.replay > "$w/replay.json"
    cmp "$w/replay.json" "$d/replay.json"
    python -m studies.omission.common "$d/common_lock.json" "$d/common_runs" repeat > "$w/common_refit.txt"
    cmp "$w/common_refit.txt" "$d/common_refit.txt"

These are deterministic checks including altered activations and digests. They do not replicate the clocks. For a new time-budget experiment, record a timing-only pilot and a new plan for the host before looking at results. To test the frozen plan unchanged, use three fresh nonexistent directories as below. Run one at a time without other workloads. A mismatch remains a mismatch. Never top up or drop a slow seed.

    python -m studies.omission.train "$d/lock.json" "$w/first"
    python -m studies.omission.recount "$w/first"
    python -m studies.omission.second "$d/second_lock.json" "$w/second"
    python -m studies.omission.audit_second "$w/second"
    python -m studies.omission.common "$d/common_lock.json" "$w/third"
    python -m studies.omission.audit_common "$w/third"

## Interpretation

The first plan is frozen in aa88c29 and 408b614, then the full second protocol in abad894 and the common tie rule in a31f816. Each study uses different paired seeds. CPU service is measured from raw game generation through training, entire paired arena and predictions on new random prefixes. Common process warm-up, serialization and retrospective diagnostics are outside. Wall ratios are checked separately. Include both clock checks when interpreting the primary CPU flags in the first two files. sensitivity.json charges the extra per-model diagnostics as well. They include extra incumbent games in one arm in the first study, which then fails the cost comparison. They do not include independent audit and refit costs.

In the first policy, adding the strongest outsider and then ranking by the same score is exactly equivalent to direct choice. Tactical selection instead verifies all moves at two plies. An offset network sees a complete signed scene. The second study changes keys and products jointly in its frozen perturbation. In the third only the product changes. The 9x9 list policies share an incumbent to break tactical ties. Only the unrestricted comparator can actually use every verified move. No sparse computation benefit or transfer into the native engine can be inferred here.

## Theory and implementation record

|Step|Theory before the associated run|Implementation or observation|
|---|---|---|
|1|A missing action requires a specified reference.|Frozen two-convolution evaluator and common data.|
|2|A one-action record identifies only a supported continuation.|Alternating legal trajectories with a terminal reward.|
|3|A role is identified up to changes of basis.|Signed paired responses and finite-board projectors.|
|4|A cover and a final decision have different losses.|Record all three candidates and played action.|
|5|A self-prediction by neighbours can use pre-existing local information.|Convolution, fixed skip graph, learned off-diagonal attention and lifted discrepancies.|
|6|A same-score cut has no decision effect.|Exact argmax tests and a second independently planned tactical adjudication.|
|7|A policy contrast requires a fixed intervention.|Another follow-up with common ties and product-only key rotation.|
|8|A cheap direct alternative must be able to reinvest savings.|Fitting cutoff minus pilot reserve including the unrestricted arm.|
|9|Moves sharing training are dependent.|Paired intervals, leave-one-out analysis and simultaneous sensitivity.|
|10|Inference is conditional on support and resource scope.|Full trace replay and negative decision against unrestricted play.|

Status: research only. 21,600 paid games, 41,472 paired probe positions and another 2,880 reference diagnostics. No joint superiority criterion passed. The tested limits are positive and negative results in their own right. Retain the strong direct baseline.
