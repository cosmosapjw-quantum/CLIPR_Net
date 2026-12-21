# Exact pre-call and memory checks

Run from this directory using Python 3.10+ and NumPy 1.26+.

```bash
python seven.py | cmp - exact.json
python sensor.py | cmp - sensor.json
```

The generated JSON is deterministic. These checks use integer counts and rational arithmetic. Matrix sizes and price denominators are bounded by the finite grid in the scripts. They are not a general arbitrary-precision solver.

## Contract

The first task has two independent uniform two-bit displacements. They move an address by XOR. An updater has one bit of persistent state. Both displacements are seen on arrival. At the last update an independent refresh may also reveal the true final translation. Only the updated bit survives. The terminal scene consists of seven independent fair signs. Three of them address the other four using a binary tree of depth two. The target is the sign at the translated leaf. Declining returns 1/2 in expectation. Buying the experiment gives a total of three single-address correctness queries in at most one, two, or three batches, with replies available only between batches or before the final prediction. The purchase charge is fixed. There are no refunds. This is a small exact analogue with its own feedback clock. It does not measure a learned model's wall time.

The grid checks the seven-address formulas in *What a sleeping network must remember*, third edition, Sections V–VII. For each setting, enumerate 16 first maps, 256 second maps without a refresh and 16 second maps on refresh. For a fixed continuation, the best map with a refresh needs only the revealed translation, since the new task scene and signal noise are independent of earlier history. Every bit map on these domains is included. Deduplicating identical masses avoids repeating an optimization. At every partial query record, the unsigned value at the end is the absolute total of the signed targets over all compatible scenes and frames. At an earlier step, maximize the sum of child values over all remaining query batches. Subtract price after taking the expectation over query results, then allow decline per retained symbol. Grid checks compare the resulting values against separate algebraic formulas, including a row-only register, an exact-or-reject register with resets, and late row refinement.

## Additional priced signal

The last refresh indicator is fair. A decoder may buy a noisy copy of this metadata bit after seeing the register symbol, before deciding whether to call the expensive observer. The metadata channel is an additional assumption. It gives no second task label. The decoder observes this copy once only if it pays. Error probability is e in [0, 1/2], its fee is c ≥ 0, the three-batch fee is 3/16. The optimum over the direct value is

    1/16 + max(0, (1−3e)/128 − 5c/8).

The attaining map tracks the first address bit until the last displacement. On refresh, keep symbol one only on the identity translation. Otherwise keep symbol one for the first row. Purchase the metadata only on symbol zero and only when its incremental value covers its fee. The two copies of the continuation in sensor.py are weighted by the probability of the metadata output, each 1/2. The contribution of the register symbol's probability is already inside each continuation.

The exact maximum over all maps is checked at four points. Pure plans have affine payoff in (e,c) because the metadata fee is decided before seeing its value. Convexity bounds the optimum within the triangle with vertices (0,0), (1/3,0), (0,1/80). On the remaining domain, monotonicity in the fee and interpolation along the two flat lower edges bound the value by 1/16. This certifies the upper bound across the entire price plane. Two off-vertex checks bracket the price transition at e = 1/4.

The final high-price example in seven.py changes the register size to three and disables refresh. It enumerates the surviving marked paths over ages 0–6 in an independent uniform stream. The controller compares a nonrefundable 1/64 reservation with the prospective benefit of tracking two exact labels. This prior purchase decision does not justify discarding an already-paid record. It is not a universal time discount.
