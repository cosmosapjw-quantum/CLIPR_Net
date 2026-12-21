"""Independent resource replication with a predeclared CPU cutoff per stream."""

import json, lzma, os, platform, random, sys
from time import process_time
from unittest.mock import patch
import numpy as np
import torch
from clipr_net import locked, reuse, world

TARGET = 0.8
CAP = 0.85


def main(path):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for st in ("full", "mlp"):
        reuse.trial(8150, "mixed", st, "reuse", steps=2)
    cells = [
        (s, k, st, m)
        for s in range(8501, 8509)
        for k in ("mixed", "mux", "reverse")
        for st in ("mlp", "full")
        for m in reuse.POLICIES
        if k != "reverse" or st == "mlp"
    ]
    random.Random(502).shuffle(cells)
    with (
        lzma.open(path, "xt", preset=3) as f,
        patch.object(locked, "clock", process_time),
        patch.object(reuse, "clock", process_time),
    ):
        f.write(
            json.dumps(
                dict(
                    torch=str(torch.__version__),
                    python=platform.python_version(),
                    numpy=np.__version__,
                    fixed=False,
                    cap=CAP,
                    target=TARGET,
                    cpu=sorted(os.sched_getaffinity(0)),
                )
            )
            + "\n"
        )
        for j, cell in enumerate(cells):
            times = []

            def timed_read(*args):
                out = world.block(*args)
                times.append(round(process_time() - start, 7))
                return out

            with (
                patch.object(locked, "block", timed_read),
                patch.object(reuse, "block", timed_read),
            ):
                start = process_time()
                z = reuse.trial(*cell, budget=TARGET)
            z["finished"] = times
            f.write(json.dumps(z, separators=(",", ":")) + "\n")
            if j % 20 == 0 or j == len(cells) - 1:
                print(j + 1, cell, z["seconds"], times[-1], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
