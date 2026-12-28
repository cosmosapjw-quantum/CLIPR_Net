# Quartz pattern evaluation and delayed credit, 28 December 2026

This directory is a research supplement to CLIPR-Net 1.3.0rc2 at d4a14c1b1947af5613708a7f0bcf86627a2fd847. It ships no wheel changes. The package defaults remain direct, MLP and observation only. No learned controller is promoted. The fitted 3x3 network uses fixed line geometry, so none of these results identifies autonomous role coordinates.

## Use with Quartz

Use the source tree, Linux, one unshared CUDA device and the matching Quartz 1.3 mcts_demo server. The digest check is intentional. A different engine needs new cap, response, timing and parity measurements. Do not set the digest from an unknown executable to bypass the check. The recorded environment used Python 3.12.13, NumPy 2.4.4, SciPy 1.18.0, PyTorch 2.11.0+cu128 and a GeForce RTX 3070 Ti. Commands below run from the repository root in a compatible environment.

```bash
export QUARTZ_BIN=/absolute/path/to/mcts_demo
export QUARTZ_SHA256=5c1da2fcd75a913df0d5530deafc77d1de83ccef30b7791546bd4b0cea9fbad5
printf '%s  %s\n' "$QUARTZ_SHA256" "$QUARTZ_BIN" | sha256sum -c -
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
sha256sum -c --quiet SHA256SUMS
python -m studies.followup.verify
CUDA_VISIBLE_DEVICES="" python -m pytest -q -p no:cacheprovider tests studies/rc2/tests studies/followup
```

Smoke test the optional pattern worker. Keep the context open over successive requests to amortize setup. Only the model forward is captured. The example loads a pilot checkpoint for parity, not a recommended competition model.

```python
import os
from pathlib import Path
from clipr_net.quartz_gpu import configure_deterministic_runtime
from studies.followup.graph_worker import paired

configure_deterministic_runtime(7148021, use_cuda=True)
path = Path("production/followup/pattern/terminal_0.clprw").resolve()
with paired(os.environ["QUARTZ_BIN"], path, accelerate=True,
            sizes=tuple(range(1, 17))) as (worker, server):
    server.configure("tictactoe", clear_cache=True)
    reply = server.move("tictactoe", way="gpu", moves=[0, 4], seed=123,
                        iters=64, virtual_clock_blocks=4)
    assert reply["evaluator_sha256"] == worker.weights_sha256
    print(reply["move"], reply["sims_total"], worker.graph_counts())
```

Each worker requires frozen weights, one synchronous caller, shape [N,17,3,3] and float32. Captured buffers are borrowed until the host copy. Do not share a worker between concurrent inference streams, mutate weights or invoke its model directly. With accelerate=False the existing eager GPU path runs. Uncaptured batch sizes use eager execution. A failed capture must close the worker. Restore the eager path by creating a new context. Never retry a failed decision outside its clock. The deadline harness creates a fresh server for the next decision and accounts for the restart.

## Reproduce the evidence

Use new output paths. Run timing experiments serially after warm-up. Capture or deadline comparisons require a free GPU. The first two commands create new training runs, the third reconstructs the archived models with the recorded step counts. Regenerating elapsed times byte for byte is not an objective.

```bash
out=$(mktemp -d)
python -m studies.followup.equal_train "$out/fresh"
python -m studies.followup.live "$out/live"
python -m studies.followup.score "$out/live"
python -m studies.followup.rebuild "$out/rebuilt"
python -m studies.followup.engine "$out/rebuilt" "$out/transfer.jsonl.gz"
for arm in imitation terminal ; do
  python -m studies.followup.bench_graph "$out/$arm.json" --census \
    --weights "production/followup/pattern/${arm}_0.clprw"
done
python -m studies.followup.deadline "$out/deadline.json.gz"
taskset -c 3 python -m studies.followup.deadline "$out/reverse.json.gz" --reverse
```

* **History.** Debian replay instructions are in studies/followup/debian.sh. The workstation and Debian package/restore comparison is in debian.json. It establishes temporary recovery from Git and equality to the measured backup digest. SSH recovery and a durable second copy are open. The CPU-only drift probe is in drift.json. Historical integrity uses the immutable lock and its original prior-seed population. Never pool different engines. Archived findings and their 26 claims are preserved. The new history readers replay 2,112 Quartz and 4,200 general-game records. The earlier value calibration probed the root before timing. Future wall-time evaluations now capture it in the measured search and charge the integrity check. Previous general-game results have not been retimed.
* **Inference.** science.json separates latent optimal-action accuracy from actually earned reward. feedback.json exhibits a sign reversal under nonuniform logging and a single-receipt correction. r5_isolation.json measures an opt-in row-local adapter, actual gate skipping and a zero attention score gradient with singleton softmax. Neither is evidence of a full architecture win.
* **CPU.** protocol.json was fixed before data collection. live/ and score.json cover 6,144 delayed training labels, 21,120 held-out decisions, and 320 smoke games. The policy achieved 97.32% value preservation vs 98.51% at four blocks and raised mean latency. Even a perfect binary chooser gains at most 5/4,224 on this finite table over four. Keep it off.
* **Learning.** equal_protocol.json was fixed after a separate pilot. equal/rows.jsonl.gz contains every measured training pair and standalone game. equal/rebuilt.json records exact reproduction of all 40 weights and all 10,240 games. The 20 seed-paired direct-policy score difference is +13.82 percentage points against random play. The 2,560 exploratory games in equal/transfer.jsonl.gz use exactly those weights and equal virtual caps against the CPU. The difference is +0.23 points with a 95% interval spanning zero. These are two different questions.
* **Serving.** graph_{imitation,terminal}.json.gz contain 9,040 pairs in total using the two pilot checkpoints. There is one legal history and seed per nonterminal board per checkpoint. No move, root value or simulation-count discrepancy was observed. Mean warm call speedups are 2.56 and 2.71. Medians went up by about 2 microseconds. At this mix the extra capture time alone breaks even after 249 and 214 requests. Both workers used the same fast serialization. New geometry, precision, device, binary or model requires fresh validation.
* **Deadline.** The first exploratory invocation stopped after a timed-out server exited. It yielded no complete series. The corrected harness preserves each failed observation, with no retry, then opens a fresh server. deadline.json.gz and reverse.json.gz use the same 512 boards at plies 2 through 5 for each checkpoint. The second pass reverses worker creation, model and pair order and pins the process to logical CPU 3. CPU tests were active on this host. These are sensitivity checks, not independent replications or a controlled isolation of affinity. The server has an 8 ms request limit including 1.25 ms reserve. On-time preservation requires a legal optimal move, no server miss and client move time at most 8 ms. Cache clear and recovery are separately recorded. Both clocks matter. Count a missing answer as failure with zero credited simulations. No hard-real-time guarantee.
* **Scope.** verified.json is an offline recount, not a timing or CUDA rerun. The graph adapter is the only proposed limited Quartz optimization. No public release, package-default change, general game improvement, proof of novelty or physical second-disk verification follows.
