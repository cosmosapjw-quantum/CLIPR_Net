"""Run the relational branch only on the rows whose decision it could change.

    python examples/selective_board.py
"""

import torch

from clipr_net.board import BoardConfig, RelationalBoard, decide
from clipr_net.cost import Meter

torch.manual_seed(0)
torch.set_num_threads(1)

# A 9 x 9 board with 4 input planes and 82 outputs. With bound set, the branch can move a logit by 0.15 at most.
net = RelationalBoard(BoardConfig(4, 9, 9, 82, hidden=32, bound=0.15)).eval()
with torch.no_grad():
    # The weights are untrained. Scaling the direct head stands in for training: it gives part of the rows a
    # margin that the bounded update cannot overturn. With the initial weights every row would be uncertain.
    net.base[-1].weight.mul_(25)
x = torch.randn(64, 4, 9, 9)
legal = torch.rand(64, 82) > 0.3
legal[:, 0] = True

with torch.no_grad():
    dense = net(x)
    meter = Meter()
    lazy, aux = net(x, "certified", legal=legal, details=True, meter=meter)
    direct = net(x, torch.empty(0, dtype=torch.long))

rows = aux["rows"].numel()
same = bool((decide(dense, legal) == decide(lazy, legal)).all())
moved = int((decide(direct, legal) != decide(dense, legal)).sum())
print(f"branch ran on {rows} of {len(x)} rows; decisions equal to the dense pass: {same}")
print(f"rows that the direct path alone would have decided differently: {moved}")
for name, rec in meter.summary().items():
    print(f"  {name:8s} rows {rec['rows']:4d}  {rec['wall_ms']:.3f} ms")
assert same and 0 < rows < len(x) and (dense - lazy).abs().max() <= 0.15 + 1e-6
print("ok")
