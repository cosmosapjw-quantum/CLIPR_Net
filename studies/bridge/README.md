# Unmeasured response pairs and delayed inspection

This is a controlled completion experiment. It uses no engine connection. Start with PLAN.md for the observation model, PRIOR.md for the limits on priority and SECONDARY.md for the added fresh comparison. A two-step queue releases one correctness bit for each committed sign. Actions are sealed before each phase, so the implementation may drain a batch without any intervening decisions. There are no sleep calls or wall-time charges for waiting. Initial pin means and an ordered cycle mask are provided side information. Direct edge labels used for scoring cannot be requested.

## Reproduction

From the checkout, install the wheel with its prerequisites in a clean Python environment. The reference CPU runs used Python 3.12.13 and PyTorch 2.11.0+cu128 on one thread with no accelerator. Use the recorded update counts for replication. New timed runs will have different counts. From the repository root, with assertions enabled, use

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pip install packages/clipr-net-discovery/v0.3.0/*.whl
python -m pytest -q extensions/discovery/tests
cd studies/bridge
python proof_check.py | cmp - proof.json
python run.py --replay rows.jsonl
python run.py --replay confirm.jsonl
python audit.py | cmp - summary.json
python gate.py | cmp - gate.json
python compare.py | cmp - compare.json
```

A fresh measurement uses `python run.py > new.jsonl` or `python confirm.py > new_second.jsonl`. Leave the retained results unchanged. Use studies/context/build.py with a new empty destination to regenerate the distribution under setuptools 84.2.1 and packaging 26.4. The separate games directory contains instructions for the pinned Quartz data. It is not needed to run the synthetic tasks.

## What to inspect

* Each JSON line describes one independent fit or one analytic baseline. The primary clock covers construction, generation, learning, calibration, selection and one fixed test panel. The three clock pairs are cumulative CPU and elapsed seconds after training, calibration and evaluation. Import, discarded warm-up, timing pilot, offline checks and repeated replay are separate. Parameter digests are SHA-256 of the ordered contiguous tensors on the reference host. The two neural alternatives never share fitted weights.
* The training and calibration read vectors count previous reports, purchased reports and terminal feedback. Panel fields are correct decisions, target count, new probes, prior reports, unreported free components with no new probe, free components receiving two new probes after one prior, then four pairs of correct and total counts for states 0 through 3. A state equals twice pin presence plus prior-report presence. Prices are 0, 0.25, 0.6 and 1 in units of expected correct targets per reading. In the summary the three nonzero prices are indexed 0,1,2.
* The direct map reads the ten nearest steps in both directions. At length 20 the two views together still cover all other cells. The transport model shares a scalar signed link and two positive gains. In the measured fits the clipped link reached minus one. For the exact same observations the direct prefix calculation is linear in length and requires no training. The full recurrence is quadratic. No advantage for neural computation follows from a small parameter count.
* A fixed-update control uses the shared exact allocation rule. Timing is a different control. The first time mismatch remains visible. For the second series compare unrestricted and projected calibration from the same training run. The projected version assumes a symmetric error law. Its predicted gains are not distribution-free. The per-seed Student intervals are exploratory, with no simultaneous coverage or preselected equivalence margin.
* Gate results list hits, activations, paid reports, entries processed by the nonlocal solver and expected hits. Unselected rows are omitted before the prefix solver runs. These are work counts, not measured speedups. An old report is a sunk cost. The adjacent comparator uses only touching means and guesses positive on ties.

## Evidence and remaining question

The exact-state check in compare.py verifies agreement of the zero-price menus over all 64 states at the fitted error levels. In the fresh test, 33,631 reports replaced 38,743 under the unconstrained empirical estimates. The change in test accuracy was small with intervals crossing zero. The projected controller with transport scored 522,446/589,824, the same as the analytic calculation. Repeating fits from the installed distribution reproduced 24 parameter digests, decisions and diagnostics and the 12 analytic rows. The separate score audit in games measures a proxy sign reversal. It gives no prospective playing-strength comparison.

The question left open is which cheap observations can replace exact pin means under distribution change. A useful next test should allow the same aggregate to be either reliable or misleading, fit the reliability check on past reports and price it against another physical observation. Keep the exact reference and do not modify production policy without direct evidence.
