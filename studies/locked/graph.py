"""Count input-dependent graph supports after six fixed updates on all probes.

Run with 'PYTHONPATH=src python studies/locked/graph.py > /tmp/graph.json'.
The seed and data of these direct fits match the full refits of the fixed
cross-fit runs, because the randomized exploration schedule is exogenous.
"""

import json
from typing import ClassVar
from unittest.mock import patch

import numpy as np
import torch

from clipr_net import locked


class Inspector(locked.CliprBoard):
    records: ClassVar[list] = []

    def forward(self, x, *, details=False):
        result = super().forward(x, details=details)
        if not torch.is_grad_enabled():
            aux = result[1]
            edges = aux["index"].sort(-1).values.flatten(1)
            roles = aux["role"].argmax(-1)
            weights = aux["weight"][:, :, 0]
            self.records.append(
                [
                    len(edges.unique(dim=0)),
                    len(roles.unique(dim=0)),
                    (weights.max() - weights.min()).item(),
                ]
            )
        return result


def measure(kind):
    Inspector.records.clear()
    with patch.object(locked, "CliprBoard", Inspector):
        for seed in range(7101, 7109):
            locked.run_trial(seed, kind, "full", "direct", steps=6)
    obs = np.array(Inspector.records)
    assert obs.shape == (8 * (locked.B - 1), 3)
    return {
        "fits": len(obs),
        "varying_support": int((obs[:, 0] > 1).sum()),
        "varying_role_argmax": int((obs[:, 1] > 1).sum()),
        "median_distinct_supports": float(np.median(obs[:, 0])),
        "median_distinct_role_maps": float(np.median(obs[:, 1])),
        "median_top_weight_range": float(np.median(obs[:, 2])),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    report = {
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "device": "cpu",
        "steps": 6,
    }
    for kind in ("mixed", "mux"):
        report[kind] = measure(kind)
    print(json.dumps(report, indent=2))
