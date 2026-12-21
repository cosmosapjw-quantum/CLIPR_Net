"""Run in a fresh folder, single thread. No clock-based exclusions."""

import argparse, json, lzma, platform, random
from pathlib import Path
import numpy as np
import torch
from clipr_net.locked import run_trial, STYLES, MODES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--fixed", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for st in STYLES:
        run_trial(6100, "mixed", st, "adjust", steps=1)
    cells = [
        (s, k, st, m)
        for s in range(7101, 7109)
        for k in ("mixed", "mux")
        for st in STYLES
        for m in MODES
        if not args.fixed or (m != "direct" and st in ("full", "mlp"))
    ]
    random.Random(324).shuffle(cells)
    with lzma.open(args.out, "xt", preset=3) as out:
        out.write(
            json.dumps(
                dict(
                    torch=str(torch.__version__),
                    numpy=np.__version__,
                    python=platform.python_version(),
                    fixed=args.fixed,
                )
            )
            + "\n"
        )
        for i, cell in enumerate(cells):
            v = run_trial(*cell, steps=6 if args.fixed else 0)
            out.write(json.dumps(v, separators=(",", ":")) + "\n")
            print(
                i + 1,
                cell,
                round(v["elapsed"], 4),
                sum(sum(row["updates"]) for row in v["rows"]),
                flush=True,
            )


if __name__ == "__main__":
    main()
