# Node records

P11 records the state at its publication attempt. GitHub subsequently published
[v1.0.0](https://github.com/cosmosapjw-quantum/CLIPR_Net/releases/tag/v1.0.0)
at 2026-12-21 10:48:15 UTC. See [the receipt](publication.json).
The original prepared text is historical evidence. The
[corrected text](v1.0.0_corrected.md) supersedes its interpretations.

The first production release was developed as twelve nodes, P0 to P11, in the
order of [docs/production_ko.md](../docs/production_ko.md). Each node has one
record in `nodes/`. A record says what the node had to establish, what would
have counted as failure, which commit and commands produced the evidence, and
what was found. Evidence files are named with their SHA-256.

```text
P0 baseline -> P1 contract -> P2 ledger ----> P4 conditional tests --\
                          \-> P3 model  ----> P5 execution cost ------> P6 comparison -> P7 search --\
                                                                                     \-> P8 QUARTZ ---> P9 candidate -> P10 audit -> P11 release
```

| Field | Content |
|---|---|
| `node`, `title`, `purpose` | what the node is for |
| `failure_conditions` | observations that would have failed it |
| `input` | commits and nodes it depends on |
| `commands`, `environment` | how the evidence was produced, and where |
| `evidence` | files with `sha256`; `tests/test_production_records.py` checks them. An item with `commit` names a file that a later node replaced and is read from that commit |
| `results`, `findings` | numbers and what they mean, negative results included |
| `scope` | what the evidence does not cover |
| `status`, `next`, `utc` | `passed`, `blocked` or `failed`; the nodes that may start |

## Corrective release records (R01–R06)

Records for [docs/roadmap_v1.3.0_ko.md](../docs/roadmap_v1.3.0_ko.md) follow
the same required fields plus `verdict_class` and the per-node provenance
fields. Public-safe baseline identities are in [identity.json](identity.json).

| Node | Record | Status | Verdict class | Key evidence |
|---|---|---|---|---|
| R01 | [nodes/R01.json](nodes/R01.json) | `passed` | `IMPLEMENTATION_VERIFIED` | [identity.json](identity.json), [publication.json](publication.json); 0/24 tampered cases accepted |
| R02 | [nodes/R02.json](nodes/R02.json) | `passed` | `IMPLEMENTATION_VERIFIED` | [evidence/R02/replay.json](evidence/R02/replay.json) (`98b1b383`); 13 findings + F1 fixed, 374 passed + 1 expected rc1 mismatch |
| R03 | [nodes/R03.json](nodes/R03.json) | `passed` | `IMPLEMENTATION_VERIFIED` | commits `d7a67a9`, `def07a8`, `165dc38`; exec (217/217 + CUDA 2/2), quartz (141/141 + B8 byte-exact + live GPU), cost (187/187 CUDA + judge rc=0) |
| R04 | [nodes/R04.json](nodes/R04.json) | `passed` | `IMPLEMENTATION_VERIFIED` | commit `f025ff4`, [evidence/R04/audit_epochs.json](evidence/R04/audit_epochs.json) (`4b79cdd1`); 13/13 criteria PASS, 93/93 independent checks, 29/29 regressions (23 failed on base) |
| R05 | [nodes/R05.json](nodes/R05.json) | `passed` | `IMPLEMENTATION_VERIFIED` | [verification_1.0.1rc2.json](verification_1.0.1rc2.json), [evidence/R05/device-record.json](evidence/R05/device-record.json), [evidence/R05/recount_summary.json](evidence/R05/recount_summary.json), [evidence/R05/search_check_summary.json](evidence/R05/search_check_summary.json); `1.0.1rc2`, E1–E8, `tests/conftest.py`, `tests/test_cuda.py` (18/18 CUDA) |
| R06 | [nodes/R06.json](nodes/R06.json) | `blocked` | `IMPLEMENTATION_VERIFIED` | [release-1.0.1.json](release-1.0.1.json); `1.0.1` candidate built/verified and branch pushed, public `v1.0.1` tag and GitHub Release held before tag pending second-host backup restore verification |

## Joint weak-term discovery records (J01–J08)

| Node | Record | Status | Verdict class | Key evidence |
|---|---|---|---|---|
| J01 | [nodes/J01.json](nodes/J01.json) | `passed` | `IMPLEMENTATION_VERIFIED` | [evidence/J01/protocol.json](evidence/J01/protocol.json) (`980a34f3`, 23,463 B, 2x byte-identical); `1.1.0.dev0`, `clipr_net.joint` DTOs/commitments/MEI, 9 generator families, `P1`–`P5` matched pairs, `RC-0`–`RC-4` leak audit, `C0`–`C6` disjoint 25-entry seed registry |
| J02 | [nodes/J02.json](nodes/J02.json) | `passed` | `NUMERICALLY_CHECKED` | [evidence/J02/support.csv](evidence/J02/support.csv) (`90ccc8a4`, 1,592 B, 2x byte-identical), [evidence/J02/scaling.json](evidence/J02/scaling.json) (`f83159f8`, 10,089 B); D3 rank-sum + energy contrast, I1/I2 post-stratification (`all N_h>=1`), random bundles (XOR 31/32 vs unary 0/32), signed sketch `(r+1)d` / Count-Sketch `rM`, streaming `d<=128` order-2 (5.85 MiB) and `d<=64` order-3 (8.38 MiB), fail-closed caps, minimax `B_c prop M_c`, G20 equal-compute interface, 12-entry disjoint seed registry |
| J03 | [nodes/J03.json](nodes/J03.json) | `passed` | `NUMERICALLY_CHECKED` | [evidence/J03/action_log.json](evidence/J03/action_log.json) (`2e433b6e`, 25,822 B), [evidence/J03/null_coverage.json](evidence/J03/null_coverage.json) (`71dc885e`, 30,785 B); pre-readout frozen score/propensity commitments, strict `pi=1/2` positivity rejection (no clipping/substitution), IPW/SN-IPW, chronological prefix-only prequential cross-prediction (0 self/future leakage), paired R1+R2 Bayes value (U1-C22 exact match), 8-state issue-order delayed ledger + `worst`-only interim + no-feedback twin, `R=40,000` null coverage (`S1res` max `CP95u=0.007752<=0.050`, `S1two_exact` uniform `0.047862<=0.055`, `S1phi` `0.003651<=0.050`, `delay worst` `0.040164<=0.050`), 14-entry disjoint seed registry |
| J04 | [nodes/J04.json](nodes/J04.json) | `passed` | `NUMERICALLY_CHECKED` | [evidence/J04/lease.csv](evidence/J04/lease.csv) (`ed06001b`, 4,441 B, 2x byte-identical), [evidence/J04/transitions.json](evidence/J04/transitions.json) (`cb668a94`, 77,816 B, 2x byte-identical); backwards-compatible `reentry.py` lease/persistence extensions (`PersistentErrorBudget` K2 fine key, atomic hash-chained WAL, single-writer lock/CAS, F1–F7 fault guards, P-pipe `alpha_tot=0.05`, KKT, e-LOND `theta>=20` clamp, `L_lo`/`C_<=` `L95=1696`, `LeaseStateMachine` D1 separation), exact 149/150 clean-audit boundary (`U_149=0.100264>0.10` vs `U_150=0.099929<=0.10`), 3-regime J01 simulation (`R=60`, 0 pre-qual transitions, 0 ordinary paid calls while withdrawn, order-stat 95% switch/return latency intervals), 12-entry disjoint seed registry |
| J05 | [nodes/J05.json](nodes/J05.json) | `passed` | `NUMERICALLY_CHECKED` | [evidence/J05/budget.csv](evidence/J05/budget.csv) (`55c2fe68`, 115,328 B), [evidence/J05/trace.json](evidence/J05/trace.json) (`6a69b161`, 45,797 B), [evidence/J05/calibration.json](evidence/J05/calibration.json) (`7d7b1f0b`, 32,381 B); 15 arms (14 required + both A2 reinvest variants per RQ-21), 19 exclusive phases across 3 separate ledgers (`cpu_ms`, `gpu_event_ms`, `wall_ms`, 0 double counting across 225 runs, 0 fallbacks, 0 ordinary paid calls while withdrawn), A6 vs A7 distinctness verified on CPU and CUDA, equal-compute vector match (9/15 matched within ±5% med / ±10% q90; 6/15 disclosed as `cost_curve_only`, efficiency verdict canceled per fail rule), separate equal-wall-time design (`103.93 ms` deadline, 19 overruns), compact CUDA `EventMeter` slice (`RTX 3070 Ti`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`), 16-entry disjoint seed registry |
| J06 | [nodes/J06.json](nodes/J06.json) | `passed` | `NUMERICALLY_CHECKED` | [evidence/J06/pilot.json](evidence/J06/pilot.json) (`7845128a`, 48,074 B), [evidence/J06/power.json](evidence/J06/power.json) (`c9074688`, 10,314 B), [evidence/J06/lock.json](evidence/J06/lock.json) (`54252f69`, 106,958 B); 12 balanced pilot seeds x 15 arms (`0` J07 seeds executed, `0` fallbacks, `0` ordinary paid calls while withdrawn), tuned `bundle_m=1`, locked `pi=0.50` (`HT var=0.9974` vs `1.3384`/`1.3134`), delay/net-gain sweeps, J05 hardening equal-compute calibration (10/15 matched on pilot; `always_reconstruct`/`cross_fitted_predictor`/`reuse` brought inside ±5%/±10%; 5 disclosed), exact Holm noncentral-t power (`alpha=0.05/3`, `delta_min=0.6025 pp` from J01 `H=65536` MEI at 1/8 support, `n_pair_max=133`, `DEFF`-adj `431` > `128` cap -> `underpowered_exploratory`, `promotion_allowed=false` per fail rule), `confirm_analysis_spec_sha256` (`6e51f340`), unopened 160-slot J07 pool (`128` main + `32` CUDA, disjoint from J01–J06 and v1.0.0) |
| J07 | [nodes/J07.json](nodes/J07.json) | `passed` | `NEGATIVE_RESULT` | [evidence/J07/raw.xz](evidence/J07/raw.xz) (`7a13d416`, 311,340 B, `4,560` rows, `0` fallbacks, `0` ordinary paid calls while withdrawn), [evidence/J07/contrasts.json](evidence/J07/contrasts.json) (`75dad4a3`, 430,789 B); locked J06 protocol executed on unopened 160-slot pool (`128` main CPU eq-compute + `128` main CPU eq-wall at `108.85 ms` + `24x5x2` sign perturbations + `32` CUDA slice on `RTX 3070 Ti`); primary equal-compute `net_gain_pct`: vs `best_unary` `+1.7101 pp` (`p_holm=0.0`, clears MEI `0.6025 pp`), vs `direct_reinvest_steps` `-1.1309 pp` (`p_holm=1.0`), vs `cheap_proxy` `-1.6763 pp` (`p_holm=1.0`); `mux` safety NI `PASS` (`-0.1744 pp`, `lb95_1s=-0.2393 > -0.25`, `n=43`); proposal-cost-included/throughput/key-surcharged unchanged; eq-compute gate `11/15` -> `canceled_cost_curve_only`; eq-wall gate `1/15`; CUDA replicates sign pattern (`+1.9958`/`-1.1576`/`-1.5352`); `direct/mlp` default retained (`promote_default=false`) |
| J08 | [nodes/J08.json](nodes/J08.json) | `blocked` | `IMPLEMENTATION_VERIFIED` | [release-1.1.0.json](release-1.1.0.json), [evidence/J08/independent_recount.json](evidence/J08/independent_recount.json) (`95d2e5b9`, `9,774` checks, `0` failures); `1.1.0rc1` candidate built/verified (`packages/v1.1.0rc1`), `joint`/`reentry` documented as research-only, `direct/mlp` default retained after J07 `NEGATIVE_RESULT` (`safety_cpu_mux=PASS`, `safety_cuda_mux=FAIL`, `canceled_cost_curve_only`); public `v1.1.0` tag and GitHub Release held before tag pending publication approval and backup host restore verification |

## Representation sufficiency records (A01–A06)

| Node | Record | Status | Verdict class | Key evidence |
|---|---|---|---|---|
| A01 | [nodes/A01.json](nodes/A01.json) | `passed` | `PROVED_WITHIN_ASSUMPTIONS` | [evidence/A01/witness.json](evidence/A01/witness.json) (`7570077e`, 26,121 B, 2x byte-identical); `1.2.0.dev0`, exhaustive pure-Python `Fraction` + NumPy/`decision` witnesses: `W1` 6-bit/4-bit role-exchange mux (`u <-> v`) matches all 1-way, 2-way, labeled deg-2 (`P_XXY`), and all 64/16 `rho_M^2` residuals entry-for-entry (d=4 Boolean fiber exact size `2`, 65,536-policy sweep exact min avg/max regret `1/16`, error `1/4`; 1-char mask `1/8`); `W2` parity (`rho_M^2` spectrum-only, 8 asymmetric masks differ, disclosed) and `W3`/`P4=(E,G)` (unlabeled deg-2 only, `{u,a}`/`{v,a}` differ, disclosed); sufficient controls `C1`–`C5` all achieve exact Bayes regret `0/1` (including non-injective `C4` with `rho_M^2=1/400 > 0`); strictly scoped to declared summary statistics (no universal GNN/MLP lower bound); `direct/mlp` default retained |
| A02 | [nodes/A02.json](nodes/A02.json) | `passed` | `NUMERICALLY_CHECKED` | [evidence/A02/intervention.json](evidence/A02/intervention.json) (`29330582`, 39,590 B, 2x byte-identical); research-only lazy-imported `clipr_net.capsule` (`import clipr_net` remains torch-free), low-rank content×role Conceptual Field with dynamic routing, Gram/adjoint unbinding, and zero-leakage masked raw decoding (replacing v1.0.0 HR mean shortcut); `float64` perm `<=3.01e-14`, `O(R)` role rotation `<=2.80e-14`, forward/autograd leak `0.0`; separated causal intervention vs held-out recovery on 5 disjoint CPU seeds (`22020101`–`22020105`): Regime A novel-rotation `acc=0.9359` / `masked_r2=0.6144` (vs eq-param `mean_hr` `0.5516`/`0.0005`, `mean_role` `0.5547`/`-0.0641`, eq-MAC `mean_role_mac` `0.5531`/`-2.1350`; swap tracks `0.9422`), Regime B mux `0.8234` (vs `0.5891`/`0.5391`/`0.5906`; swap tracks `0.8031`), Regime C mean-sufficient `acc=0.6219` / `r2=0.0061` vs `mean_hr` `0.9266`/`0.9902` (role claim honestly dropped per fail rule); routing `T=3`/residual/Gram vs `T=1`/no-res/adjoint show no gain on clean orthonormal roles (disclosed); `direct/mlp` default retained |
| A03 | [nodes/A03.json](nodes/A03.json) | `passed` | `NUMERICALLY_CHECKED` | [evidence/A03/graph_trace.json](evidence/A03/graph_trace.json) (`9154f600`, 59,410 B, 2x byte-identical), [evidence/A03/ablation.csv](evidence/A03/ablation.csv) (`23b1c2be`, 33,815 B, 183 rows, 2x byte-identical); research-only lazy-imported `clipr_net.alin` (`import clipr_net` remains torch-free) decoupling `G_latent(x)` (sparse top-k GNN + selective/full Self-Attention + fixed-graph controls) from `G_comp` (`fixed_chain`/`fixed_resnet`/`randwire_ws`/`randwire_dag`, `comp_nodes=6`); PyTorch forward hooks verify genuine sparse/gathered execution (`dense_mask_bypass=False` across all audit cases and 183 ablation rows; negative control flags dense edges and unpruned rows `True`; pruned-row forward/autograd leak `0.0`; `router_scores_computed` disclosed separately); 3 disjoint CPU seeds (`22030101`–`22030103`, 0 collisions vs 160 J01–J06 + 6 A02 + v1.0.0 seeds); fixed graphs sufficient on `local_fixed_sufficient` (`ws_cnn_none_t0=0.7930` vs dyn `0.5938`) and `static_longrange_fixed` (`ws_lin_fixed_pairs_t1=0.9753`, `20%` edges vs dyn `0.6458`; `iters_0`/`zero_latent_weights` drop to `0.5664`, `permute` `0.5612`, `swap_xprime` stays `0.9753`); on `cond_2hop_dynamic` (`N=6`), `ws_lin_dyn_t3_norew=0.8151` beats sparse fixed (`0.7266`) and `ws_lin_dyn_t3_rew=0.5964`, while dense uniform `ws_lin_fixed_all_t1=0.9609` outperforms hard top-2 due to training gradient starvation and `randwire_ws` shows no gain over `fixed_chain` (both disclosed); `direct/mlp` default retained |
| A04 | [nodes/A04.json](nodes/A04.json) | `passed` | `NUMERICALLY_CHECKED` | [evidence/A04/operator_io.json](evidence/A04/operator_io.json) (`45dd7d5d`, 60,236 B, 2x byte-identical), [evidence/A04/role_reversal.csv](evidence/A04/role_reversal.csv) (`955b0cdf`, 23,112 B, 111 rows, 2x byte-identical); `studies/arch/operators.py` exercising SFL/CRS/LC/HR on legacy `RelationalBoard` (`sfl_loss`) and research-only A02/A03 `RoleFieldOperatorNet` (zero-leakage masked cross-reconstruction + hook-verified `ALINModel`, `dense_mask_bypass=False` everywhere, 3 disjoint CPU seeds `22040101`–`22040103`, 0 collisions vs 160 J01–J06 + 6 A02 + 7 A03 + v1.0.0 seeds); Principle 8 separation (`task_utility` vs `reconstruction` never combined); legacy `held_out` proved exact affine leave-one-out mean (`max_diff=1.19e-7`, `r2=0.3505` vs OLS `0.6285`, `demoted_static`; `float32` `(sum-a)` cancellation `0.001151` at `+1e5`, `grad=0.0`, full `forward` leaks `2.34e6`/`58.52`); role-field barrier gives exact `0.0` forward/autograd leak across all 6 outputs; `rf_full` (`acc=0.6992`, `nu=+0.1770`, `mr2=0.3705`) vs `rf_drop_binding` (`0.5156`, `-0.0056`, `-0.1220`, `retained`) and `rf_drop_hr` (`0.7044`, `+0.1823`, `-2.7000`, `retained_recon_only`); `rf_sfl`/`rf_crs`/`rf_lc`/`rf_res_fb`/`rf_alin` and legacy `sfl`/`crs`/`lc`/`binding` show `<=0.02` single-operator gain (`demoted_no_gain`); `role_reversal_swap` keeps `rf_full=0.8945`/`mr2=0.9874` while `mean_ctrl_with_role` collapses (`0.6862`/`0.9565` static -> `0.4870`/`-0.5156` swap); guarded active history reuse beats cold reset pre-switch (`0.8635`/`0.8343` vs `0.7813`/`0.6835`) and resets `99.48%` at `t=8` reversal (`0.7448` vs unguarded `0.2370`, unguarded `demoted_static`); `direct/mlp` default retained |

## Resume or repeat

A new session starts from the records, not from memory:

1. `sha256sum --quiet -c SHA256SUMS` and `python -m pytest -q`.
2. Find the first node whose `status` is not `passed`, or whose evidence no
   longer matches its hash.
3. Run the `commands` of that node at the commit in `input`, compare with
   `results`, and only then continue with the nodes in `next`.

`release_1.0.0_github.md` is the text prepared for the GitHub release of 1.0.0;
the P11 record lists its attachments with their hashes.

A result that depends on time measured on one host, such as the capped design
of P6 or the latencies of P5 and P8, is evidence for that host. Repeat it as a
new measurement; do not expect the same bytes.
