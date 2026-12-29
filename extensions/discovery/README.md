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

## Discovering a categorical response (0.2.0)

The optional context module uses NumPy and CPU PyTorch. Each batch element is an independent public context. Supply observations as integer symbols with shape (contexts, trials, 2, ports) and the released binary outcomes as a matrix of signs. The example constructs a score field and shows a single optimization step. It is a shape check. Fit on independent worlds before using predictions.

```python
import numpy as np
import torch
from clipr_discovery.context import Field, locate

g = np.random.default_rng(0)
x = g.integers(12, size=(4, 192, 2, 8))
y = g.choice([-1, 1], size=(4, 192))
address, counts = locate(x, y, symbols=12)
model = Field(rounds=1)
opt = torch.optim.Adam(model.parameters(), lr=0.012)
logits = model(counts)
# Toy query of the selected pair at symbol values (0, 1) in each context.
# Replace this placeholder sign vector by feedback on committed answers.
labels = torch.tensor([1., -1., 1., -1.])
opt.zero_grad()
torch.nn.functional.softplus(-labels * logits[:, 0, 1]).mean().backward()
opt.step()
```

Use Field(0) for direct balance and path features, Field(1) for affinity-weighted reconstruction, and Field(2) for a revision. The zero-based address columns are the elected left and right ports. The two channels of counts are signed sums and occupancies. The returned scores have shape (contexts, symbols, symbols). The exchange option is for interventions on adjacent contexts only. Costs of locating the address are quadratic in the number of ports. No deployment threshold, board-game logic or role identifiers are built in. The neural path in studies/context/run.py uses only counts and queried values, keeping the audit information separate. Fit logs include parameter snapshots.

## Resolving previously unmeasured pairs (0.3.0)

The optional module clipr_discovery.bridge requires PyTorch. A batch has shape
(number of worlds, cycle length). Row i denotes a world. Column j is an edge
between vertices j and j+1 in cyclic order. The public summary at vertex j is
the mean of the two incident signs. Reports are zero for absence or ±1 for an
independent noisy reading. The exact rule requires compatible summaries, fair
alternating orientations and a common binary symmetric channel for Bayes claims.
The reader returns scores, with zero indicating a tie.

```python
import torch
from clipr_discovery.bridge import allocate, exact_rates, solve
z = torch.zeros(1,8)
reports = z.clone()
reports[0,0] = 1.
assert solve(z,reports).tolist() == [[1.,-1.,1.,-1.,1.,-1.,1.,-1.]]
state = torch.tensor([[0,3,1]])  # twice pin presence plus old report presence
assert allocate(state,[4,8,12],exact_rates(.25)).tolist() == [[0,0,2]]
```

Direct and Transport are untrained modules. The global map takes a window
in each direction up to its configured length limit. The transport rule
ties a signed link across steps. Both require the cyclic incidence order.
The analytic solve uses a linear prefix scan. The recurrent implementation
performs quadratic work per active cycle. The one_path controller returns the
index of at most one selected cycle, a probe count and an estimated gross
benefit. Pass only the selected rows to the expensive solver as illustrated
in studies/bridge/gate.py. See studies/bridge for training and exact checks.
This is a controlled task with public aggregate information. No default
engine option or policy is changed.

## Recovering responses and suspending their use

The latent module fits response fields from matched pairs, and retire.Gate
selects the rows to evaluate before seeing each current example. These are
research APIs. An outcome must be binary and unaffected by the answer.
It is unsafe to treat a game's unplayed move as a labelled alternative.
See studies/latent for assumptions, fitting, reproducible weights and costs.

```python
import numpy as np
import torch
from clipr_discovery.latent import ResponseField
from clipr_discovery.retire import Gate

gate = Gate(64, seed=123)
net = ResponseField("generic").eval()  # initialize, then load a fitted state

@torch.inference_mode()
def tick(pairs, queries, cheap, delayed):
    # CPU pairs [64,n,2,8], integer queries [64], cheap numpy signs [64].
    # delayed is None for t<2 and a bool vector for t-2 thereafter.
    use = gate.choose(delayed)
    ix = torch.from_numpy(np.flatnonzero(use))
    out = cheap.copy()
    if len(ix):
        logits = net(pairs[ix]).gather(1, queries[ix,None]).squeeze(1)
        out[use] = torch.where(logits >= 0, 1., -1.).numpy()
    gate.commit(out, cheap)
    return out
```

## Inferring unidentified partners and areas of validity

For a controlled binary experiment, unpaired.Reader maps eight named signs
in any order plus one scalar context to a score. Jointly learn pair weights
and infer segments from the fitted response matrix. With kind="both" the
pair reader uses contextual self-attention and channel excitation. Use
studies/blind/readers to fit from one lagged answer. Keep trained models
frozen while testing new observations.

```python
from clipr_discovery.unpaired import regions
from clipr_discovery.monitor import Monitor

def prepare(trained_reader, n, seed):
    # The raw MLP has only a diagnostic quadratic projection.
    if trained_reader.kind == "raw":
        raise ValueError("choose a reader scored directly in pair products")
    table = trained_reader.eval().field().detach().cpu().numpy()
    return Monitor(table, regions(table), n, "passive", seed)
```

For each tick call monitor.step(names, signs, z, r, feedback) with two
[n,8] NumPy arrays, two [n] vectors and a Boolean [n] vector of correctness
at t-2 (None for the first two calls). Outputs are the one answer, full-read
mask, single-edge mask and suspended-mode flag. Input names must be a
permutation of 0..7 per row. A passive witness continues to cost one
interaction. Use this delayed comparison only for action-independent
binary outcomes. It cannot identify arbitrary changes to latent structure.

board_field.BoardField compares convolutional, graph, Transformer and
convolutional capsule models on [batch,4,side,side] arrays. See
studies/blind/boards for splits and response definitions. Neither the
game engine nor the production defaults use this research extension.

## Monitor one delayed report

The optional diagnostic module tabulates the log likelihood ratios of a majority decision and a retained comparison under a three-vote replacement model. It also compiles signed disjoint votes from an ordered response field. The installed package includes diagnostic.cpp as C++17 source for the study harness. Compilation is explicit and the default import requires no compiler. See studies/probe/trial for an executable comparison with a rolling estimator. The harness assumes trusted contiguous arrays from its own simulator. It is a research benchmark for action-independent binary targets.

## Revisiting retained relations

The optional 0.7.0 study adds a shared sign-equivariant neural response,
a symmetry-pooled direct predictor, and two-tick single-answer replay.
See studies/reopen/stream for the checked experiment, assumptions and
test commands. The native source reopen.cpp is reference code for that
harness, not a checked foreign-function interface. It assumes signed
permutations of eight names, disjoint nonzero signed edge indices from
1 to 28 in magnitude, cell numbers from 0 to 95 and valid region
indices. Use only the fixed test design. Stored likelihoods have a
floor and are rounded to micro-nats. Online resets and provisional
mixtures carry no nominal false-alarm guarantee. No engine defaults change.
