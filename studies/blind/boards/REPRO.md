# Repeating the board comparison

Use the distribution in this checkout or set PYTHONPATH to the absolute location of extensions/discovery/src in it. A separate Quartz checkout, named by QUARTZ below, must contain revision 362a7d2b6ce46e55cade003a487def94212961b7. Do not add the archive to the Python path. Read the raw manifest identities from studies/context/games/quartz_roles.py. The reader uses archived positions and outcomes only, with no launch of a Quartz engine.

Run from this directory. The packed signed predictions, boolean interventions and parameter fingerprints are sufficient to compare a count replay on the measurement platform. Each positive sign is 1, each negative sign is 0, and each stored hexadecimal string packs these bits most significant first, padding the end with zeros. Training labels are fixed by the pinned data and seeded draws. The reference host is a Ryzen 9 5900X using Python 3.12.13 and one-thread PyTorch 2.11.0+cu128 CPU. Different PyTorch builds may differ in reduction order and optimizer rounding. Assertions must be enabled.

```sh
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q -p no:cacheprovider ../../../extensions/discovery/tests/test_board_field.py
python archives.py "$QUARTZ"
python report.py "$QUARTZ" | cmp - summary.json
python measure.py "$QUARTZ" --replay
python measure.py "$QUARTZ" --fused --replay
python measure.py "$QUARTZ" --point --replay
```

For a new time allocation, omit --replay, redirect stdout to a new JSON-lines file and retain the original measurements. The original sweep, secondary attention check and further pointwise control correspond to rows.jsonl, fused.jsonl and point.jsonl in that order. A fresh copy of this directory can use the same names to run report.py. Time-dependent fits and clock readings need not match repeated counts.

## Executed stages

C1. Use all 8 fit and 8 reference evaluator blocks per game. Check manifest pins and each data file. Restore all perspective-corrected boards by legal move replay and compare against the existing canonical representation. No symmetry duplicates occurred. Two training and two test Othello boards lacked two eligible moves. Use every remaining board.

C2. Sample two distinct moves without replacement from the eligible shortlist using NumPy seed 37000+10 times side length plus the test indicator. The ordered draw itself randomizes their order. Fix a fresh fair tie coin even on a strict comparison and keep the same pair for all replays and interventions. BoardField receives the four public planes only. The fitted network cannot inspect the query, outcome or evaluator identity. The two games use separate fits.

C3. At the reader boundary take one positive or negative margin sign. Seal all 16 decisions before receiving their correctness bits using the two-index shift and batch drain. The recovered label enters the softplus loss. This is a logical delay with idle ticks at the batch boundary. Repeated visits reuse the same comparison. The clock does not simulate a real-world feedback service.

C4. Use seeds 41020 to 41023, with 900000 added for independent order generation. Rotate method order over seeds. Equal access means 40 batches of 16 per run with replay across passes. Equal CPU targets 5.6 total seconds per method per game carrying residual and evaluation reserve between seeds. No run is padded. Data extraction, static construction of potential outcomes, unrelated warm-up and post-selection diagnostics are excluded from both clocks. Keep CPU and elapsed totals independently.

C5. Train all six methods on each game and score them on disjoint boards. Keep all 96 primary records, including unmatched clocks. ATTENTION.md and CAPACITY.md justify separate checks with 32 and 16 more fits. The fused attention implementation uses the same dense mapping and remains a full attention calculation. The pointwise control has 849 parameters and one spatial convolution compared with the capsule's 855 and one.

C6. Four unit tests passed, covering output shape, gradients, changes in score origin, interchange of the two queried actions, independence from other batch rows, a uniform and zero capsule field, neighbour normalization, intervention access and attention backend consistency. The held-out panels have 521/1024 and 532/1022 positive partial outcomes for Gomoku and Othello. Include balanced accuracy and strict comparisons in summary.json.

C7. After sealing the predictions, recompute the comparison using full minima. Of 973 Gomoku and 970 Othello comparisons strict in both panels, 330 and 153 respectively reverse preference. Accuracy refers to the archived score label. It cannot establish prospective strength. Each reader receives the same one comparison even though the archive stores numerous additional values for the auditor.

C8. Report every seed, the number of optimized batches and CPU and elapsed seconds. Deliberately retain failures to meet the time gate. At test time flatten attention at each query to the same weight for every key. For channel control replace the gate vector by its within-board mean. Remove the capsule lift by replacing only its input to the head with zeros. The archive outcomes never enter those interventions. They measure sensitivity and do not constitute additional policy decisions.

C9. A second pass in report.py reconstructs the selected ordered pairs, minima, ties and signed labels directly from the source records, checks all packed predictions against stored totals, and recomputes the strict and balanced scores. Repeated training with the recorded batch counts checks the complete parameter and prediction fingerprints, excluding clock times.

C10. The result table, timing exceptions and conclusions are in RESULTS.md. Keep the archive as a retrospective test of board representations only. There are no prospective games, policy changes or performance claims about search.
