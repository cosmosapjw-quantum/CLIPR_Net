"""Command line entry point. A smoke run never overwrites the archived results."""

import argparse
import json


def main():
    from .experiment import MODES, run, suite

    parser = argparse.ArgumentParser(prog="clipr")
    commands = parser.add_subparsers(dest="command", required=True)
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
