# B. Learned responses

C1. The baseline emits the cheap sign. Each of 128 single-answer decisions in a batch is sealed before the batch is drained. Two vacant ticks are allowed before the update. This implements lag by waiting at the boundary. No overlapping feedback throughput is claimed. Each independent bag contributes exactly one label.

C2. Use world.py to generate inputs. No cross product is supplied to the generic encoder. The learner reconstructs Y from the executed binary prediction and the bit. Other signs enter only the held-out audit.

C3. The module latent.ResponseField maps six unordered pairs to four scores with no terminal bias. Adam, learning rate .006, default PyTorch settings, softplus on signed wrong-way margin. QR with diagonal sign correction generates both frames. Angle comparisons use double precision after logit inference. Numerical ties use positive sign.

C4. Ryzen 9 5900X, PyTorch 2.11.0 CPU, one thread. Warm-up with an unrelated world. Rotate order. Charge setup, data generation, training and 8192 main test decisions to process time per seed. Carry timing residuals to the next seed, reserving the previous test duration. Separate mechanism and length probes are excluded. Count replay does not target identical seconds.

C5. Run from this directory using the installed extension. run.py >rows.jsonl fits and stores parameters. Use --replay rows.jsonl to avoid overwriting. control.py >control.jsonl fits the extra controls, control.py control.jsonl replays. results.py and compare.py regenerate summary.json and compare.json. Pilot files belong to the sensitivity check in CORRECTION.md.

C6. A smoke run exercised all five main algorithms. See ../../../extensions/discovery/tests/test_latent.py for shape, query and transformation checks. The audit compares compiled and original scores for both product models and checks simultaneous cyclic permutation. No main sign changed under simultaneous roll.

C7. At 32,768 observations per law the narrow and generic models scored 68.31% and 76.41%. Dense, projected and moment scored 80.68%, 82.83%, 81.07%. The narrow experiment also changes parameter count. In the timed generic fit, 91.22% of unasked signs matched, falling to 49.71% on partner disruption scored against original signs. All four matched jointly in 69.25% of bags. Doubling bag length gave 90.15% unasked agreement. Cross-moment probes recover predictive subspaces using privileged audit rank, not internal labels.

C8. Six paired worlds. Total CPU 11.993 to 12.001 seconds per method. Generic 79.11%, dense 81.10%, projected 83.16%. Projected minus dense +2.069 percentage points (descriptive paired t interval +1.716 to +2.423). Secondary raw and compressed moment estimates score 84.06% and 84.29%. The projected reader trails the compressed estimate by 1.121 points (interval −1.464 to −0.778). Equal time allows unequal sample counts. These controls are motivated by the first fixed-sample comparison and are not independent confirmation.

C9. Separate inspection found the original shared initialization and input seed. Keep the pilot, separate those seeds by 600000, and rerun all six laws. No new held-out worlds were selected. Check the paired controls from the released counts, including the unfavourable comparison above. This is an empirical diagnostic with six worlds.

C10. Freeze all 18 timed neural fits as decimal state dictionaries. Preserve the binary parameter fingerprint in each row. Send the designated generic and projected readers to the integration check. This demonstrates joint functional learning within an imposed architecture and input pairing. It does not establish an advantage over sufficient statistics or unique coordinates.
