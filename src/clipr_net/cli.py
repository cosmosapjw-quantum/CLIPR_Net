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
    opts = parser.parse_args()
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
