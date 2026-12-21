"""One six-bit stream with the release default, then a research policy by request.

    python examples/stream_default.py
"""

import torch

from clipr_net import stream
from clipr_net.contract import ContractError

torch.set_num_threads(1)

# The default: the direct table of the multilayer perceptron. Four blocks keep the example short.
plain = stream.run(seed=9300, kind="mixed", blocks=4)
print(f"default  {plain['policy']}/{plain['style']}: {plain['hits']} hits, score {plain['score']:.2f}")

# Anything else is a research feature and has to be asked for.
try:
    stream.run(seed=9300, kind="mixed", policy="guard", blocks=4)
except ContractError as error:
    print("refused:", str(error).split(":")[0])

gated = stream.run(seed=9300, kind="mixed", policy="guard", blocks=4, research=True)
print(f"research {gated['policy']}/{gated['style']}: {gated['hits']} hits, fallbacks {len(gated['fallbacks'])}")

# Both runs read the same stream; only the committed tables can differ.
changed = sum(a != b for a, b in zip(plain["tables"], gated["tables"]))
print(f"ok: {changed} of {len(plain['tables'])} tables differ between the two policies")
