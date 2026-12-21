# Direct-policy architecture controls

Run from this directory after installing the project with the study extra. For an uninstalled source tree, set PYTHONPATH to the repository's src directory. Use Python with assertions enabled.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python verify.py
python check.py direct.xz --deep | diff -u summary.csv -
python ablate.py rerun.xz
python check.py rerun.xz > rerun.csv
```

The first command replays all 128 trajectories, checks the table and confirms three matches to the packaged direct policy. The second refits every model and checks decisions, outcomes and probe hashes. It prints summary rows using the archived time measurements. Exact table matches can depend on the CPU libraries. The third command creates fresh measurements and refuses to overwrite an existing archive. Recorded versions are in the first JSON line of direct.xz (Python 3.12.16, NumPy 2.3.5, PyTorch 2.8.0+cpu). Each remaining line stores one seed, environment, architecture, elapsed time, SHA-256 over probe contexts and bits, per-block hit counts, and 16 by 64 locked uint8 action bytes encoded in hex.

The policy uses a common 2 by 3 grid and no external projection. Each block has 4,096 single reads with 512 randomized paid probes and a delay of eight ticks. After each of the first 15 blocks the direct policy is fit anew, using all current probes only, with six full-batch Adam updates from the same seed key across variants. No task feedback comes from unselected actions. Elapsed seconds cover world creation, probes, digesting, action selection, fitting and scoring, excluding warm-up and archive serialization. This controls update count, not CPU time. The one-thread CPU measurements characterize this host only.

The score is 100 times the observed hit fraction less 0.25 points for probing. Columns lower95 and upper95 are descriptive two-sided paired Student intervals on full minus comparator in points across eight seeds. No multiple-test correction was applied. Disagreement is the percentage of table entries differing from full after the default block, uniformly weighted over contexts. The architecture switches are in clipr_net.model. In particular, flat uses all four neighbors with uniform weights, and nohr jointly removes the signed residual path, the gate and both auxiliary objectives. This last intervention changes initialization of the correction head. Agreement of choices alone cannot prove equivalent representations.
