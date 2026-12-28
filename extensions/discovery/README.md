# CLIPR-Net discovery

This optional distribution studies one hidden binary interaction and the moves that can become preferred after observing a reply. It installs separately from the CLIPR-Net core and makes no changes to its default policy. Use Python 3.10 or newer, NumPy and a CPU-capable PyTorch. The package itself needs no network or model download. From the repository root run

```sh
python -m pip install ./extensions/discovery
clipr-discover --method bands --seed 2812
clipr-discover --method dense --condition reverse
```

## Measure a hidden relationship

```python
import numpy as np
from clipr_discovery.model import fit

# One observed rectangle, eight distinct trials, two entries per bank.
rng = np.random.default_rng(301)
x, z = rng.choice([-1, 1], size=(2, 1, 8, 2))
labels = -x[..., 1] * z[..., 0]
result, model = fit(x, z, labels, errors=0)
if model is not None:
    c = result.candidate
    print(c.left, c.right, c.sign, result.verified)
    print(model.predict([1, -1], [1, 1]))
```

Input arrays have dimensions (groups squared, rows, width). Job k uses group k // groups of the left bank and k % groups of the right. These are paid observations from distinct independent worlds. The model assumes a stable signed product of a single pair. Labels are the binary answer emitted by the environment, recoverable from one's own sign and an exact yes/no correctness bit. Feeding counterfactual game results violates this interpretation.

The screen ranks candidates up to an unknown overall sign. With d allowed mistakes among at most 64 trials, split the record into d+1 disjoint parts. At least one part must agree with a correct orientation. Sort and join both orientations, then check full residuals for the union. Prefer fewer errors, then smaller global left and right indices. No match returns None. If a rectangle generates more than max_hits preliminary matches (default 262144), switch to an exhaustive tiled pass for it. The tiled matrix has up to 128 rows of scores. The explicit dense reference uses a full square matrix. A caller may supply check, a zero-argument callback that raises TimeoutError to stop between blocks and tiles. The method does not suppress a real pair that meets the specified tolerance. Sensitivity to larger noise is left to the caller. Check a fresh independent sample before using a fitted relation.

## Inspect only necessary replies

```python
from clipr_discovery import reachable
scores = [1, .95, .8, .7]
replies = [.9, .7, .2, .5]
assert reachable(scores, [0, 1, 2, 3], replies.__getitem__) == (0, 1)
```

The callback supplies the value of one additional opponent reply. A move's corrected score is its minimum with the old score. With independent optional corrections and fixed priority, all reachable winners are determined by prefixes of the original ranking. Ties favor the original first winner, then smaller list indices. This contract excludes shared tree updates and coupled admission decisions. A reachable move need not be best under all replies.

## Audit

Run `python -m unittest discover -s extensions/discovery/tests` after installation. Reproduction scripts in studies/discovery explain how to train with delayed feedback and compare equal budgets. The command above performs one illustrative simulation. The demo is CPU based. Its clock excludes import and warm-up. All acquisitions in a phase are precommitted. Selection changes between phases only. A model sees one product once chosen, and learns one scalar by torch differentiation. No latent role labels are used.
