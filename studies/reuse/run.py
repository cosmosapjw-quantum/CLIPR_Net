"""Paired randomized order. Archive is exclusive-create."""

import argparse, json, lzma, platform, random
from pathlib import Path
import numpy as np
import torch
from clipr_net.reuse import trial, POLICIES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument("--prefix", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for st in ("mlp", "full"):
        trial(8150, "mixed", st, "reuse", steps=1)
    cells = [
        (s, k, st, m)
        for s in range(8301, 8309)
        for k in ("mixed", "mux", "reverse")
        for st in ("mlp", "full")
        for m in POLICIES
        if (k != "reverse" or st == "mlp")
        and (
            not args.fixed or (m in ("fresh", "ttl", "reuse", "proxy") and st == "mlp")
        )
    ]
    random.Random(449).shuffle(cells)
    completed = []
    if args.prefix:
        with lzma.open(args.prefix, "rt") as old:
            meta = json.loads(next(old))
            if meta != dict(
                torch=str(torch.__version__),
                python=platform.python_version(),
                numpy=np.__version__,
                fixed=args.fixed,
            ):
                raise ValueError("Mismatched runtime")
            completed = list(old)
            for idx, r in enumerate(completed):
                z = json.loads(r)
                if (
                    tuple(z[k] for k in ("seed", "kind", "style", "mode")) != cells[idx]
                    or len(z["rows"]) != 16
                ):
                    raise ValueError("Not a matching complete prefix")
    with lzma.open(args.path, "xt", preset=3) as f:
        f.write(
            json.dumps(
                dict(
                    torch=str(torch.__version__),
                    python=platform.python_version(),
                    numpy=np.__version__,
                    fixed=args.fixed,
                )
            )
            + "\n"
        )
        for j, cell in enumerate(cells):
            if j < len(completed):
                f.write(completed[j])
                continue
            z = trial(*cell, steps=12 if args.fixed else 0)
            f.write(json.dumps(z, separators=(",", ":")) + "\n")
            if j % 10 == 0 or j + 1 == len(cells):
                print(j + 1, cell, z["seconds"], flush=True)


if __name__ == "__main__":
    main()
