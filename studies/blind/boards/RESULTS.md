# Board panel findings

Average accuracy over four initializations, in percent. Clock totals include fitting and the primary test across all four. Match is a maximum 5% deviation from 5.6 CPU seconds. The two games are fitted separately. Fixed is the 40-batch partial target. Timed and full denote the actual timed fits on partial and full targets. Flat and zero are diagnostic partial accuracies after gate equalization and removing the lift respectively. Dashes mean that the mechanism is absent. The complete per-seed and strict-label comparisons are in summary.json.

| Game | Arm | Parameters | Fixed | CPU s | Wall s | Matched | Timed | Full | Flat | Zero |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| g15 | cnn | 3228 | 51.07 | 5.608 | 5.632 | yes | 55.18 | 57.62 | — | — |
| g15 | graph | 828 | 51.83 | 5.602 | 5.611 | yes | 51.86 | 54.35 | — | — |
| g15 | transformer | 1512 | 52.12 | 6.579 | 6.580 | no | 52.25 | 52.49 | 51.68 | — |
| g15 | capsule | 855 | 51.59 | 5.601 | 5.612 | yes | 51.78 | 53.00 | — | 51.73 |
| g15 | capsule_se | 967 | 51.10 | 5.575 | 5.657 | yes | 51.34 | 52.61 | 51.71 | 51.54 |
| g15 | capsule_attn | 1503 | 50.90 | 7.680 | 7.686 | no | 49.78 | 51.34 | 50.27 | 49.95 |
| g15 | pointwise | 849 | 50.59 | 5.600 | 5.606 | yes | 51.29 | 53.39 | — | — |
| g15 | transformer_fused | 1512 | 52.12 | 5.606 | 5.607 | yes | 52.22 | 53.39 | 52.20 | — |
| g15 | capsule_attn_fused | 1503 | 50.90 | 5.586 | 5.587 | yes | 51.78 | 52.86 | 50.78 | 51.90 |
| o8 | cnn | 3228 | 52.62 | 5.600 | 5.601 | yes | 54.31 | 52.98 | — | — |
| o8 | graph | 828 | 51.35 | 5.599 | 5.602 | yes | 54.26 | 52.25 | — | — |
| o8 | transformer | 1512 | 51.20 | 5.593 | 5.599 | yes | 54.16 | 52.10 | 51.76 | — |
| o8 | capsule | 855 | 50.81 | 5.600 | 5.603 | yes | 52.98 | 52.59 | — | 52.20 |
| o8 | capsule_se | 967 | 51.13 | 5.603 | 5.607 | yes | 53.64 | 52.72 | 53.50 | 53.42 |
| o8 | capsule_attn | 1503 | 51.27 | 5.610 | 5.614 | yes | 53.42 | 53.23 | 51.37 | 53.57 |
| o8 | pointwise | 849 | 51.88 | 5.602 | 5.602 | yes | 54.23 | 53.25 | — | — |
| o8 | transformer_fused | 1512 | 51.20 | 5.604 | 5.606 | yes | 53.55 | 51.93 | 51.91 | — |
| o8 | capsule_attn_fused | 1503 | 51.27 | 5.605 | 5.606 | yes | 53.38 | 53.72 | 51.74 | 53.30 |

The explicit attention matrix for 225 squares exceeded the timing gate on both affected methods. As documented in ATTENTION.md, both secondary implementations meet the timing criterion. There is no corresponding time failure at 64 squares. Replaying all 144 records with recorded update counts reproduced parameter digests, predictions and interventions. The rows use four optimization seeds on one split per game. They are not independent draws of games.

For the main capsule minus CNN comparison the four differences in percentage points are −5.66, −1.37, −2.44, −4.10 in Gomoku and −2.54, +1.37, −1.27, −2.84 in Othello. The plain residual CNN has a wider receptive field and more parameters. In the additional pointwise comparison the capsule minus pointwise differences average +0.49 and −1.25. No consistent architecture advantage is identified.

Fused dense attention in the capsule changed 10.67% and 30.16% of decisions when its weights were equalized. Relative to that equalized variant it improved partial accuracy by 1.00 and 1.64 points. Channel equalization changed 2.03% and 2.74%, and the fitted channels contributed −0.37 and +0.15 points. These effects are conditional on an already fitted model. Flattening can put features outside their training distribution. Neither attention variant skipped a single input row or channel.
