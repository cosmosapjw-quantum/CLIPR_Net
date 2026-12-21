# Moving from 0.3.0 to 1.0.0

## What keeps working

Nothing of the 0.3.0 interface was removed or changed.

* `from clipr_net import action, proposal, recover, advantage, estimate, radius`
* `clipr_net.decision`, `world`, `experiment`, `locked`, `reuse`, `model`: no
  line of these modules changed.
* `clipr demo`, `clipr study`, `clipr locked`, `clipr reuse`, with the same
  options. For a given seed they give the same tables, hits and diagnostics as
  under 0.3.0; only measured times differ from run to run.
* Every archived record under `studies/` and `results/` replays as before
  (`sha256sum --quiet -c SHA256SUMS`, `python studies/reuse/check.py`).

Dependencies are the same: NumPy and PyTorch for the package, SciPy and
Matplotlib only for the scripts under `studies/` and `tools/` (extra `study`),
pytest for the tests (extra `test`).

## What to change in your code

| If you used | Use now | Why |
|---|---|---|
| `clipr reuse --mode reuse` as the way to run a stream | `clipr stream` | The stream goes through the contract-checked driver and uses the release default. `clipr reuse` stays a research command |
| `reuse.trial(seed, kind, style, mode, steps=k)` to get a policy's result | `stream.run(seed, kind, policy=..., style=..., steps=k, research=True)` | Same tables for the same seed and number of updates; the runner adds the information boundary, the safe path and a decision hash. The cross-fitted mode `cv` and time-budgeted fits stay in `reuse.trial` |
| a gate or reuse policy as the default of your own loop | `policies.DEFAULT` (the direct table) and an explicit `research=True` for anything else | The registered comparison did not support a gate as default |
| `model.CliprBoard(1, 2, 3, 4, style)` | `board.RelationalBoard(BoardConfig.legacy(1, 2, 3, 4, style))` | Same parameters, outputs and gradients; adds per-row selection, per-component switches and checks of shape and numerics |
| your own dictionary as a cache of network outputs | `cache.ExactMemo` with `cache.state_key` | Full keys are compared, so a digest collision cannot return another input's output |
| a stored decision reused after a refit | `cache.TransferReuse(consent=True, monitor=gate.MismatchMonitor(...))` | Reuse across model versions is a transplant; it needs a licence from audits and is off by default |

## Behaviour to know about

* `stream.run` refuses every policy but `direct` and every style but `mlp`
  unless `research=True`. The command line has `--research`.
* When a research policy raises or returns something that is not an action
  table, the block gets the direct table and the event is in `fallbacks`. Pass
  `strict=True` to get the exception instead.
* `clipr check` verifies an installation without the source checkout.
* The records of the fixed design are exact on the host that produced them. On
  another processor or PyTorch build a close decision of a long relational fit
  can differ; `audit.py --deep --drift` reports such differences.

## Going back

1.0.0 adds modules and leaves the six research modules of 0.3.0 as they were;
`cli.py` gained commands and `__init__.py` the new version. Going back is an
install of the earlier artifact:

```bash
python -m pip install --force-reinstall --no-deps packages/v0.3.0/clipr_net-0.3.0-py3-none-any.whl
python -c "import clipr_net; print(clipr_net.__version__)"   # 0.3.0
clipr reuse --mode reuse --kind mixed --steps 2 --seed 8501   # as before
```

`--no-deps` leaves NumPy and PyTorch as they are; both releases need the same
two. After the step back no 1.0.0 module remains and `clipr stream` is no
longer a command. The tag `v0.3.0` and its artifacts under `packages/v0.3.0/`
are unchanged.
