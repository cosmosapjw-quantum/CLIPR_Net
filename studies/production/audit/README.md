# Independent audit of the release candidate (P10)

Before the release, an auditor that had seen neither the implementation's
analysis code nor its tests or results recomputed the numbers of the release
from the raw records. The auditor wrote every scoring, statistical and solving
step anew. From the package it imported only `clipr_net.world`,
`clipr_net.decision` and `clipr_net.games` (and, through `games`,
`clipr_net.contract`), as definitions of the simulator and of the game rules.
These modules are unchanged in 1.0.0.

## The kit

The kit was assembled from commit `4c7479e`:

* `records/`: the raw stream records `confirm_fixed.xz` and `confirm_capped.xz`
  (in this folder's parent) and `pilot_fixed.xz` and `pilot_capped.xz` (attached
  to the GitHub release), the cost records `cost_cpu.json.xz` and
  `cost_cuda.json.xz`, and `search_check.raw.json` and `quartz_check.raw.json`,
  which are `search_check.json.xz` and `quartz_check.json.xz` without their
  `summary` field;
* `PROTOCOL.md` and `design.json`;
* `package/`: the unpacked wheel;
* `sealed/`: the stored summaries `confirm_*.json` and `pilot_*.json`, the node
  records P5 to P8, `search_check.json.xz`, `quartz_check.json.xz`, and the
  documents `README.md`, `studies/production/README.md` (as `study_README.md`)
  and `docs/release_1.0.0.md` as they stood at `4c7479e`.

## Two phases

```bash
python recheck.py KIT > recheck.json          # blind: never opens KIT/sealed
python compare.py KIT recheck.json > compare.json
```

`recheck.py` replays every block of every stream and recomputes the scores,
cells, contrasts, Holm adjustments, the release rule, the sample size,
compliance, paid calls, the accounting of the cost records, and the search and
QUARTZ checks with its own solver. The SHA-256 of the script and of its output
were printed before `sealed/` was opened. `compare.py` compares every number that
both sides have, at a tolerance of 1e-6, and checks the numbers quoted in the
three documents. Line numbers in `REPORT.md` and `compare.py` refer to the
documents at `4c7479e`. The auditor ran Python 3.13.18, NumPy 2.5.3 and SciPy
1.18.1.

| File | SHA-256 |
|---|---|
| `recheck.py` | `90e9075894288c819ff425c046acae238a29556516af0946b9ca9a5a7d94b7c2` |
| `recheck.json` (in `recheck.json.xz`) | `6b03ad368f1d17c322af21984d534348e1f64fc7eab9262cce0385f323a18ce3` |
| `compare.py` | `da70dda08c1add1ea14ebfb03b0a096f93a0bcee3f583d132beb147b59751143` |
| `compare.json` (in `compare.json.xz`) | `884302979dcc64b2bbbb9156314b74267027fc8f3c91a75868abcfae2df68582` |

## Outcome

All five mandatory conditions hold (last section of [REPORT.md](REPORT.md)): no
leakage the records can show, no illegal move, the decision follows from the
records under the registered rule, the essential results reproduce, and the
negative results are stated.

Of 5,922 stored values, 58 differ from the auditor's. All of them come from the
convention for contrasts whose paired differences are all zero (t = 0, p = 0.5
and 1, and such rows kept in the Holm family with p = 1); with that convention
every value agrees. The convention is now stated in the study README. Of 366
quoted numbers, 353 agree. The others were corrected where they were written,
or are stated as approximate or as checked elsewhere; seed 8611 is recorded as
an erratum. [P10.json](../../../production/nodes/P10.json) lists each finding
with its resolution.
