"""Command line entry point. A smoke run never overwrites the archived results.

``stream``, ``info`` and ``check`` are the commands of release 1.0.0. ``stream``
runs the release default unless a research feature is asked for by name and
with ``--research``. ``demo``, ``study``, ``locked`` and ``reuse`` are the
research commands of the 0.x releases, unchanged.
"""

import argparse
import json
import sys


def _release(parser, opts):
    """The commands added in 1.0.0. Returns False when ``opts`` names an older one."""
    if opts.command == "info":
        from .release import describe

        print(json.dumps(describe(), indent=2))
        return True
    if opts.command == "check":
        from .selfcheck import run as run_checks

        results = run_checks()
        for r in results:
            mark = {True: "ok  ", False: "FAIL", None: "skip"}[r["ok"]]
            print(f"{mark} {r['name']}: {r['detail']} ({r['seconds']} s)")
        failed = [r["name"] for r in results if r["ok"] is False]
        print(json.dumps(dict(passed=sum(r["ok"] is True for r in results), failed=failed,
                              skipped=[r["name"] for r in results if r["ok"] is None])))
        if failed:
            sys.exit(1)
        return True
    if opts.command == "stream":
        import torch

        from . import stream
        from .contract import ContractError

        if opts.seed < 0:
            parser.error("seed must be nonnegative")
        torch.set_num_threads(1)
        try:
            out = stream.run(opts.seed, opts.kind, policy=opts.policy, style=opts.style, steps=opts.steps,
                             blocks=opts.blocks, research=opts.research, strict=opts.strict)
        except ContractError as error:
            parser.error(str(error).replace("Pass research=True", "Add --research"))
        if not opts.tables:
            del out["tables"]
        print(json.dumps(out))
        return True
    return False


def main():
    from .experiment import MODES, run, suite
    from .policies import DEFAULT, DEFAULT_STYLE, SINGLE_FIT
    from .stream import STYLES

    parser = argparse.ArgumentParser(prog="clipr")
    commands = parser.add_subparsers(dest="command", required=True)
    flow = commands.add_parser("stream", help="One six-bit stream through the contract-checked driver")
    flow.add_argument("--policy", choices=SINGLE_FIT, default=DEFAULT)
    flow.add_argument("--style", choices=STYLES, default=DEFAULT_STYLE)
    flow.add_argument("--kind", choices=("mixed", "mux", "reverse"), default="mixed")
    flow.add_argument("--seed", type=int, default=9200)
    flow.add_argument("--steps", type=int, default=12, help="updates per fit")
    flow.add_argument("--blocks", type=int, default=16)
    flow.add_argument("--research", action="store_true", help="allow a policy or style other than the default")
    flow.add_argument("--strict", action="store_true", help="raise instead of taking the safe path")
    flow.add_argument("--tables", action="store_true", help="include the committed tables in the output")
    commands.add_parser("info", help="Version, defaults, support table and environment as JSON")
    commands.add_parser("check", help="Quick checks of this installation; exit status 1 on failure")
    demo = commands.add_parser(
        "demo", help="Run one sequence with a fixed update count"
    )
    demo.add_argument("--mode", choices=MODES, default="Value")
    demo.add_argument("--seed", type=int, default=1700)
    demo.add_argument("--steps", type=int, default=8)
    batch = commands.add_parser(
        "study", help="Run the host-timed or fixed-update study"
    )
    batch.add_argument("output", type=str)
    batch.add_argument("--fixed", action="store_true")
    lock = commands.add_parser(
        "locked", help="One delayed stream with precommitted action tables"
    )
    lock.add_argument("--style", choices=("mlp", "cnn", "full"), default="full")
    lock.add_argument("--kind", choices=("mixed", "mux"), default="mixed")
    lock.add_argument("--mode", choices=("direct", "cv", "adjust"), default="adjust")
    lock.add_argument("--seed", type=int, default=7101)
    lock.add_argument("--steps", type=int, default=6)
    reuse = commands.add_parser(
        "reuse", help="Screen contexts and reuse a paid acceptance bit"
    )
    from .reuse import POLICIES

    reuse.add_argument("--mode", choices=POLICIES, default="reuse")
    reuse.add_argument("--style", choices=("mlp", "cnn", "full"), default="mlp")
    reuse.add_argument("--kind", choices=("mixed", "mux", "reverse"), default="mixed")
    reuse.add_argument("--seed", type=int, default=8501)
    reuse.add_argument("--steps", type=int, default=12)
    opts = parser.parse_args()
    if _release(parser, opts):
        return
    if opts.command == "reuse":
        import torch
        from .reuse import trial

        if opts.seed < 0 or opts.steps < 1:
            parser.error("steps must be positive and seed must be nonnegative")
        torch.set_num_threads(1)
        print(
            json.dumps(
                trial(opts.seed, opts.kind, opts.style, opts.mode, steps=opts.steps)
            )
        )
        return
    if opts.command == "locked":
        import torch
        from .locked import run_trial

        if opts.steps < 1 or opts.seed < 0:
            parser.error("steps must be positive and seed must be nonnegative")
        torch.set_num_threads(1)
        v = run_trial(opts.seed, opts.kind, opts.style, opts.mode, steps=opts.steps)
        print(json.dumps(v))
        return
    if opts.command == "demo":
        if opts.steps < 1 or opts.seed < 0:
            parser.error("steps must be positive and seed must be nonnegative")
        import torch

        torch.set_num_threads(1)
        result, _ = run(opts.seed, "mixed", opts.mode, 0, opts.steps)
        print(json.dumps(result, indent=2))
    else:
        from pathlib import Path

        path = Path(opts.output)
        if (path / ("fixed.csv" if opts.fixed else "clock.csv")).exists():
            parser.error("choose a new output path to preserve the existing run")
        suite(path, opts.fixed)


if __name__ == "__main__":
    main()
