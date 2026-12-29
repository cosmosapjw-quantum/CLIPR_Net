# D. Integration result and reproducibility

C1. Use identical public bags and potential outcomes within each matched world and condition. The emitted answer is either paid or cheap. Never is an analytical reference and a zero-forward implementation. Always is a fast direct call on every row. Recent and adaptive pay for actual selection.

C2. stream.py checks stored parameter digests, including an independent rebuild of B's compressed control from the original count. Each world has independent public stream and probe generators. The seeds are in THEORY.md. No information from the current outcome or from observations available only to another policy enters the gate.

C3. One-thread CPU PyTorch inference, no gradient tracking. Index selected rows before calling the model. A hook counts actual forward rows in the test. Realized decisions rather than soft multipliers determine execution. Batching, elapsed inference and controller work depend on the processor and software versions.

C4. Fixed weights first. Each full panel is 896 decisions by 64 streams by six worlds, with an alternative 656-decision horizon for brief. Keep 0 and .05 as illustrative prices in correctness units. In the secondary nine-second experiment BUDGET.md assigns less fitting time to slower controllers in six further worlds. Keep all nine schedules.

C5. The files rows.jsonl and cost.jsonl contain 360 and 54 records respectively. The latter include both a long and a short panel per fit. Run with Python 3.12.13, PyTorch 2.11.0+cu128 CPU and NumPy, using the installed wheel, OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1 and MKL_NUM_THREADS=1. From this directory use

```sh
python stream.py --test
python stream.py rows.jsonl
python audit.py | cmp - summary.json
python budget.py --replay
python budget.py --summary | cmp - cost.json
```

Without arguments the two measurement scripts emit new records to stdout. Wall time need not match and the time budget gives hardware-dependent counts. Replay uses original batch counts. No hidden sign or timestamp field is supplied to the controller.

C6. The forward hook agreed with the paid mask, including no calls on the fallback arm. Reversing future outcomes starting at tick 310 left call and state masks unchanged through tick 311. Decisions used the same signs up to the two-step delay.

C7. Across every world, reader and schedule, all initial traces match. On the mixed panel the two unchanged queries reproduce the entire steady trace in each comparison. The generic controller evaluates 33.42% of affected and 99.61% of unaffected rows during the change. It preserves the actual steady trajectory including occasional false shutdowns. Neither boundaries nor question indices were discovered by the gate.

C8. Primary contrast 68.201% vs 62.336%, +5.865 percentage points (descriptive paired t interval 5.529 to 6.200). Compared with recent +2.024. Paid fraction 72.795%, process time 0.991 vs 0.634 seconds. In steady operation 10/384 streams exhibit at least one false withdrawal. No clear overall advantage for disappearance. The brief reversal costs 0.316 points and 368/382 eligible streams miss it. First-crossing delays include censored streams at the segment cap. Crossings in the first two ticks may reflect prior evidence.

C9. An independent read-through checked the conditional gain and threshold, lag and batch dispatch. Enforce the full mixed vs steady comparison in audit.py. Replay from the installed package matched all 360 decision records, all 54 secondary records excluding timing, and the original 48 main fits and 12 moment controls. Summaries use six world pairs rather than treating individual streams as independent fitted worlds.

C10. The installed research extension passed 24 tests. The new version is 0.4.0 of clipr-net-discovery, separate from the production core. Source and distribution checksums are stored in the project and package manifests. Backup and fresh-checkout reproduction are separate operations. On the second panel aggregate process time ranges from 8.998 to 9.014 seconds over six worlds per arm. Generic adaptive minus always on long reversal +5.813 points [5.331,6.295]. On brief +0.195 [−0.281,0.670]. The compressed moment and adaptive policy reach the best observed long result of 71.18%. Hold any claim of neural necessity, real-time acceleration, autonomous context discovery or game-strength improvement. See ../quartz for the mismatch in observation contracts.
