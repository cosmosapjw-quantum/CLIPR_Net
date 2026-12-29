# A. Exact recovery under stated conditions and failure with too few observations

C1. The simulator enumerates 420 unordered matchings and all eight orientations of their multipliers. The learner in reference.py knows only how to enumerate the 28 possible object products. The interval and graph generation routines live separately in experiment.py.

C2. The public order of the names and values is reshuffled independently for each row. The reference scatters those values by name before extracting products. For sample-efficient computation it accumulates the released Y times all pair products within each cell. Every training answer is the cheap sign. An explicit two-place delay reserves the first two reports and drains the final reports before fitting. Training has no dependence on the pending bits. This is a passive batch estimator without an online throughput claim.

C3. For each run, use prefix counts and double-precision sums to evaluate every interior grid contrast. Ignore divisions by zero. Report the earliest maximizer in ties and terminate at the threshold in THEORY.md. Splitting has worst-case cost quadratic in grid length after forming cell totals. Held-out prediction uses only the selected interval and that row's public signs. The fallback handles a zero total. For verification, integrate exactly over constant intervals and all sign combinations using sorted union boundaries and both values of the cheap sign, with floating-point arithmetic for widths.

C4. Eight independent worlds, seeds 42001 through 42008 with separate spawned generators for the law, training and held-out data. Prefixes in the same world overlap. The independent held-out data are reused at each prefix. There are 131072 held-out decisions per prefix over eight worlds. Use single-thread NumPy 2.3.5 and Python 3.12.16. No cost comparison to the separate PyTorch study.

C5. The finite calculation uses int16 inner products over 256 signs, where magnitudes do not exceed 256. Exact equality holds on all 860160 signed graph and input combinations. All degree-one moments vanish. The normalized quadratic correlations are half the signed interaction indicators. Holding one graph fixed suffices for the distance check because a permutation of names and flips of single object signs map any fixed matching to the first. Distinct unsigned graphs attain 64, 96, 128, 160 or 192 disagreements in 256 cases.

C6. Independent fixtures check row permutation, duplicate identifiers, wrong delay and nonbinary reports. A noiseless two-object rule over all 128 cells gives no extraneous cuts. Reversing its orientation at zero yields exactly one cut. This is a boundary check outside the three-edge training family.

C7. Two opposite fourth-degree responses yield identical quadratic means and the reference fits an empty graph on the full four-sign design. A swap between two edges changes 64 of the 256 labels under full support but none of the 128 labels where the swapped signs coincide. A label-only KL calculation with opposite latent signs agrees with .35 ln 57 to within 1e−14. Moving a cut by .2 in the worst separated example requires at least 75 released bits at the stated tolerances, not 75 additional labels on top of a passive stream.

C8. Results measured on held-out decisions are percentages. A graph is counted only if all signs, edges and absences match. The final column conditions on correct cut count.

|Training rows per world|Correct cut count, worlds|Exact graph|Latent sign|Noisy target|Maximum cut error|
|---:|---:|---:|---:|---:|---:|
|4096|0/8|0.00|68.77|65.70|undefined|
|32768|8/8|99.61|99.80|84.80|0.008826|
|131072|8/8|99.64|99.82|84.82|0.007734|

The 4096-row case missed every true cut. Conservative thresholds intended to avoid false splits can remove all genuinely useful context differences. Even the large-sample calculation has nonvanishing grid error.

C9. A second scalar calculation independently reconstructs the truth as the median of three signs, enumerates all 256 input signs and both fallback signs and integrates over every overlap of learned and generating intervals. The maximum absolute difference between these conditional expectations and measured held-out fractions was 0.002381 or smaller at every prefix. Running experiment.py twice yielded identical JSON. check.json records the integral and raw input fingerprint.

C10. Preserve the condition of independent fair signs, visible persistent names, quadratic family and context support. No inference to arbitrary games, an unobserved context variable, unknown data collection policies or the necessity of a neural representation follows. To replay in this directory with the stated versions, run

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    python -B experiment.py | cmp - measurements.json
    python -B verify.py | cmp - check.json
