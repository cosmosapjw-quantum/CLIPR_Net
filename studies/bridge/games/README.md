# When a change of winner helps

Consider the two paid replies from the [previous experiment](../../context/games/PROTOCOL.md).
Keep the frozen archives, exclusions, original move priority, pairing and calibration folds.
Each game is analysed separately. No new games or new engine timing runs are implied.

## Two different scores

Order the current scores as w1 ≥ w2 ≥ w3 ≥ … . A reply on candidate i
lowers its score to zi or leaves it unchanged. The best-ranked candidate wins
with ties favouring the incumbent and then the original direct order.
The calibration record contains two nominees, which give the proxy score
vector q = (z1,z2,w3,…). Let S denote the event z1 < w2. Scoring the winners
after 0, 1 or 2 paid probes against that same vector gives successive gains

    g1 = 1[S] (z2 − z1)
    g2 = 1[S] max(0, max(z1,w3) − z2).

With no switch the incumbent still wins when only the runner-up can fall.
If there is a switch the runner-up wins temporarily. Its loss relative to
the largest proxy score is precisely g2. This argument includes ties. In the
band w3 ≤ z1 < w2 the incumbent can return, even though a third winner is
impossible. The second gain is nonnegative on this proxy scale.

Let Ri be the minimum score over all opponent replies from the sealed archive
and Di = qi − Ri ≥ 0. A switch i to j gives

    Rj − Ri = (qj − qi) + Di − Dj.

For example let w = (.8,.7,.4) and z = (.6,.5). The runner-up wins after
the first inspection and the incumbent returns after the second. If
R = (.6,.5,.4) the return gains .1. If R = (.1,.5,.4) it loses .4.
These records agree on all the accessible scores. No estimator that sees
only the two nominees can distinguish these particular completions.

## Decision and audit

Each pair of positions receives exactly two inspections. The split control
uses one per position. The other policies start at the smaller normalized
gap as in the previous study, breaking ties toward the first position.
Their respective rules for spending the second inspection on that same
position are as follows.

* Third requires z1 < w3.
* Switch requires S.
* Ridge requires S and a larger predicted g2 there than predicted g1 on
  the remaining position. A tie goes to the other position.

Fit both predictions on the other seven evaluator calibration sets within
the game, without the sealed reference vector. Minimize the sum of squared
errors plus the squared norm of all coefficients, including the constant.
For g1 use the previous eleven public features. For g2 train only on switches,
append the flags for z1 < w3 and z1 = w3 and the ratio
(w2 − max(z1,w3))/(w2 − z1), and clip negative predictions to zero.
The denominator is positive on this subset. The first choice is shared
to isolate the effect of the follow-up. Forcing a split when S fails avoids
spending an inspection on a reply that cannot alter the winner. This policy
does not optimize abstention when the alternative has negative expected value.

Seal all plans within each fold before scoring. The audit tabulates actual
second winner changes over all eligible positions, including actions a policy
did not take. A strict reversal requires a positive proxy gain and a negative
all-reply gain. The policy tables use changes from no additional inspection
and include a separate paired difference from splitting. Changes relative to
splitting include the effect of the displaced read. No independence across
evaluators or confidence claim about future games is assumed. The archive
with a single binary allocation in the earlier self-play experiment has no
second nominee outcome. The same two-read comparisons cannot be identified
from that record.

## Reproduce

Use the pinned Quartz checkout and NumPy environment of the previous study,
with assertions enabled. The script checks the earlier scalar rules, manifests,
data and the previously measured split and third policies.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B certify.py
python -B reversals.py "$QUARTZ" | cmp - reversals.json
```

The small enumeration checks 243 visible cases, 1,025 compatible
full-value vectors and invariance of the inspection plans to changes
in the second nominee and the held-back score.
