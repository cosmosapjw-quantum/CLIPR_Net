First production release, 2026-12-21. It puts a tested interface around the
research code of 0.3.0 and sets the defaults by a comparison that was
registered before its data existed.

## The decision

The selective gate is **not** the default.

The registered comparison ran 128 unseen seeds under a common CPU-time budget.
On the primary task the gate (`guard/mlp`) scored 0.035 points below the cheap
score alone (95 % interval [-0.054, -0.015]; the one-sided test for superiority
gives p = 0.9997). On the second task it scored 1.083 points below the direct
table ([-1.165, -1.000]), far outside the margin of 0.25. By the rule fixed in
advance, the default is the direct table with the multilayer perceptron, and
every gated or reusing policy is a research feature that has to be asked for.

Other results of the same run, all in
[studies/production/README.md](https://github.com/cosmosapjw-quantum/CLIPR_Net/blob/v1.0.0/studies/production/README.md):

* No alternative to the direct table wins on both tasks.
* Training the direct network three times as long gains three to four points,
  more than any gate, on both tasks.
* Reusing paid answers is neutral under equal time: equivalent to computing
  them anew within 0.25 points, with 21 % to 42 % of the paid calls.
* The licence for reuse across refits was not earned in any stream.
* The relational network trails the perceptron on this stream at equal updates
  and at equal time.

## What is supported

"Supported" means a stable interface whose stated property was verified. It is
not a claim that the feature improves a learner.

| Module | Supported | Evidence |
|---|---|---|
| `contract` | Tick stream with an enforced information boundary and a counterfactual leak check | P1 |
| `ledger` | Exactly-once feedback with expiry, reset generations and crash recovery | P2 |
| `board` | Direct path and a relational branch that can be skipped per row; certified selection keeps every decision of the dense pass | P3 |
| `gate`, `cache` | Decision-value arithmetic, mismatch monitor, exact memo of identical outputs | P4 |
| `cost` | Phase meter for selective execution | P5 |
| `stream`, `policies` | Six-bit stream runner; default `direct` with `mlp` | P6 |
| `games`, `search` | Game interface and deterministic PUCT with memoized evaluation; verified on the 8-site ring and tic-tac-toe | P7 |
| `quartz` | Client of the QUARTZ server, API 1.x; lane `tictactoe`, ways `direct`, `cpu`, `gpu`, `both`, verified against server 1.3.0 on Linux | P8 |

Research features, off unless requested:

| Feature | Why it is not a default |
|---|---|
| Stream policies `always`, `proxy`, `fresh`, `ttl`, `reuse`, `forever`, `random`, `licensed`, `guard` | Not ahead of the strongest simple control on the primary task; behind the direct table on the second task |
| Network styles other than `mlp` on the stream | Behind the perceptron at equal updates and at equal time |
| `cache.TransferReuse` | The licence was never earned within a 16-block stream |
| Selective execution as a speed-up | On a GPU a partial selection was slower than the dense pass in 30 of 36 measured configurations, every small-board one among them. On the CPU it saved time in 25 of 27, but a sixteenth of the rows still cost 27 % to 95 % of the dense pass |

Not supported:

* QUARTZ lanes other than `tictactoe`, and server versions other than 1.3.0
  with API 1.1.
* Platforms other than Linux on x86-64. They were not tested, and
  `clipr_net.quartz` needs POSIX pipes.
* Bit-identical refits across processors or PyTorch builds. Records are exact
  on the host that produced them. On a second host 3770 of 3840 streams of the
  fixed design were identical and 70 relational streams differed in a few table
  entries; no registered contrast changed.
* Any claim of playing strength, or of a general advantage of selective
  recovery.

## Install and check

```bash
python -m pip install clipr_net-1.0.0-py3-none-any.whl     # needs NumPy and PyTorch
clipr check        # ten checks of the installed copy; exit status 1 on failure
clipr info         # defaults, support table, environment
clipr stream       # one stream with the release default
clipr stream --policy guard --research     # a research feature, by request
```

From a checkout, `python -m pip install '.[study,test]'` and
`python -m pytest -q` run the full suite. Verify the checkout with
`sha256sum --quiet -c SHA256SUMS` and the release files with
`sha256sum -c SHA256SUMS` inside `packages/v1.0.0/`.

Tested combinations are listed in `production/nodes/P9.json`.

## Reproduce the decision

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python studies/production/audit.py studies/production/confirm_capped.xz --design studies/production/design.json --board \
  | cmp - studies/production/confirm_capped.json
python studies/production/audit.py studies/production/confirm_fixed.xz --design studies/production/design.json --deep --workers 8 --board \
  | cmp - studies/production/confirm_fixed.json
python studies/production/search_check.py --judge studies/production/search_check.json.xz
python studies/production/quartz_check.py --judge studies/production/quartz_check.json.xz
```

The first command needs a minute and no training. The second trains 3840
streams again and is exact only on a host like the one that produced the
records; elsewhere add `--drift` and drop the `cmp`.

## Build

```bash
python tools/build_release.py <commit>              # wheel and source distribution into packages/v1.0.0/
python tools/build_release.py --verify packages/v1.0.0   # build the recorded commit again and compare
bash tools/checksums.sh                             # SHA256SUMS for every tracked file
```

The build exports the commit with `git archive`, takes the commit time as
`SOURCE_DATE_EPOCH`, pins setuptools and runs in the interpreter that runs the
script. `BUILD.json` beside the two files names the commit, the interpreter and
its zlib. A second build has the same members with the same bytes, times and
modes; the files themselves are identical when the zlib is the same. `tests/test_release_artifacts.py` fails when a shipped source file
differs from the release files or a tracked file from the checksum list.

## Known limits

* One synthetic stream family, two tasks, one host. The time-budgeted design
  measures CPU time on a machine that other jobs shared.
* The search study and the QUARTZ check use tic-tac-toe, a small solved game.
* With the QUARTZ GPU evaluator attached, about one request in several
  thousand was answered with the typed error `evaluator_call_failed` and was
  answered normally when repeated. The client passes the error on by default.
* With that evaluator the server's answer depends on the history of the
  request, not on the board alone. The memo therefore stores raw-board requests
  only and keys on the whole request.
* No package was published to a package registry.
* Contrasts whose paired differences are all zero are reported with t = 0 and
  a two-sided p of 1, and they stay in the Holm family. Leaving them out would
  lower some adjusted values; no registered decision changes.
* Erratum to the locked protocol: seed 8611 is listed both in the pilot range
  and among the development seeds. It is part of the pilot; without it the
  planned sample size would have been 160 seeds instead of 128. The
  confirmatory seeds are disjoint from both sets.

An independent audit (P10) recomputed the numbers of this release from the raw
records and found every mandatory condition met; its scripts, outputs and
report are in [studies/production/audit](https://github.com/cosmosapjw-quantum/CLIPR_Net/blob/v1.0.0/studies/production/audit/README.md).

## Going back to 0.3.0

```bash
python -m pip install --force-reinstall --no-deps packages/v0.3.0/clipr_net-0.3.0-py3-none-any.whl
```

The tag `v0.3.0` is unchanged, and the six research modules of 0.3.0 were not
modified in 1.0.0. See [migration.md](https://github.com/cosmosapjw-quantum/CLIPR_Net/blob/v1.0.0/docs/migration.md). A Korean summary of this
page is in [release_1.0.0_ko.md](https://github.com/cosmosapjw-quantum/CLIPR_Net/blob/v1.0.0/docs/release_1.0.0_ko.md).

## Files

| File | What | SHA-256 |
|---|---|---|
| `clipr_net-1.0.0-py3-none-any.whl` | wheel | `077b53174e9a8e9e4d0255e854cf54cfedbda7deb01f1d256c22a7a05339790b` |
| `clipr_net-1.0.0.tar.gz` | source distribution | `f7880616f6f5dc80c6bec032f7645379cad2a5f4996b97196f631f221c2e6dc8` |
| `SHA256SUMS` | checksums of the wheel and the source distribution | `e7288a5be15b8a4d417a51ad36fb88766122cc95ee60603c030411e830fe217e` |
| `BUILD.json` | commit, interpreter, zlib and builder of the two files | `0cd76c82e11613a920955cdcace55a8fe0130a3bca175bff50ab455a85a725b6` |
| `pilot_fixed.xz` | raw records of the exploratory pilot, fixed design (hash in production/nodes/P6.json) | `060401fc85fca15fd796cef468d12eb8792ebe010d361a1aab67be8a037b3ab3` |
| `pilot_capped.xz` | raw records of the exploratory pilot, time-capped design (hash in production/nodes/P6.json) | `00153732b25ee6643030d4a7787319ec67c5c7b0d9cb7e5359f57e3f378e8341` |

`sha256sum -c SHA256SUMS` checks the wheel and the source distribution. The tag `v1.0.0` holds the same two
files under `packages/v1.0.0/`, and `python tools/build_release.py --verify packages/v1.0.0` rebuilds them
from the recorded commit.

## Open issues

* Refits of long relational fits are bit-identical only on the host that produced a record (70 of 3840
  streams differed on a second host; no registered contrast changed).
* With the QUARTZ GPU evaluator attached, about one request in several thousand returns
  `evaluator_call_failed`; the client passes it on unless a fallback is requested.
* The locked protocol lists seed 8611 both as a pilot seed and as a development seed (erratum; no decision
  changes).
* Contrasts whose paired differences are all zero are reported with t = 0 and p = 1 and kept in the Holm
  family.
* Platforms other than Linux on x86-64 were not tested.
