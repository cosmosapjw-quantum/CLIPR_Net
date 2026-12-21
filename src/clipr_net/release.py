"""Scope of the corrective candidate based on release 1.0.0, what it ships as a research feature, and what it does not claim.

Each entry names the node record under ``production/nodes`` of the source
checkout that holds its evidence. "Supported" means the interface is stable
and its stated property was verified; it is not a claim that the feature makes
a learner better.
"""

from __future__ import annotations

import platform

from .policies import DEFAULT, DEFAULT_STYLE
from .policies import RESEARCH as RESEARCH_POLICIES

__all__ = ["NOT_SUPPORTED", "RESEARCH", "SUPPORTED", "describe"]

SUPPORTED = (
    ("contract", "Tick stream with isolated observations and original legal masks and a counterfactual leak check", "P1"),
    ("ledger", "Exactly-once feedback ledger with expiry, reset generations and crash recovery", "P2"),
    ("board", "Board model with a direct path and a relational branch that can be skipped per row; "
              "the certificate covers skipped rows. Use strict for a dense reference on uncertain batches", "P3"),
    ("gate, cache", "Decision-value arithmetic, mismatch monitor and exact memo of identical outputs", "P4"),
    ("cost", "Phase meter for selective execution", "P5"),
    ("stream, policies", f"Six-bit stream runner; default policy {DEFAULT!r} with style {DEFAULT_STYLE!r}", "P6"),
    ("games, search", "Game interface and deterministic PUCT with memoized evaluation; "
                      "verified on the 8-site ring and on tic-tac-toe", "P7"),
    ("quartz", "Client of the QUARTZ server, API 1.x; lane tictactoe, ways direct, cpu, gpu and both, "
               "verified against server 1.3.0 on Linux", "P8"),
)

RESEARCH = (
    ("policies", "Every stream policy other than the default: " + ", ".join(RESEARCH_POLICIES)
                 + ". Not ahead of the strongest simple control on the primary task; behind the direct table on "
                   "the second task. Needs research=True.", "P6"),
    ("stream", "Network styles other than 'mlp' on the six-bit stream. Behind the perceptron at equal updates "
               "and at equal time. Needs research=True.", "P6"),
    ("cache.TransferReuse", "Reuse of a decision across model versions under an audit licence. Off without consent; "
                            "the licence was never earned within a 16-block stream.", "P4, P6"),
    ("board", "Selective execution as a speed-up. On a GPU a partial selection was slower than the dense pass in "
              "30 of 36 measured configurations, every small-board one among them; on the CPU it saved time in 25 of "
              "27, but a sixteenth of the rows still cost 27 % to 95 % of the dense pass.", "P5"),
)

NOT_SUPPORTED = (
    "QUARTZ lanes other than tictactoe: no position mapping is shipped",
    "QUARTZ server versions other than 1.3.0 with API 1.1: not tested",
    "Platforms other than Linux on x86-64: not tested; clipr_net.quartz needs POSIX pipes",
    "Bit-identical refits across processors or PyTorch builds: exact on the host that produced a record; "
    "elsewhere a close decision of a long relational fit can differ",
    "Any claim of playing strength or of a general advantage of selective recovery",
)


def describe():
    """Version, defaults, support table and the environment that is running."""
    from . import __version__

    env = dict(python=platform.python_version(), platform=platform.system())
    try:
        import numpy

        env["numpy"] = numpy.__version__
    except ImportError:  # pragma: no cover - numpy is a hard dependency
        env["numpy"] = None
    try:
        import torch

        env.update(torch=str(torch.__version__), cuda=bool(torch.cuda.is_available()))
    except ImportError:  # pragma: no cover - torch is a hard dependency
        env.update(torch=None, cuda=False)
    return dict(
        version=__version__,
        default=dict(policy=DEFAULT, style=DEFAULT_STYLE),
        research_policies=list(RESEARCH_POLICIES),
        supported=[dict(modules=m, what=w, record=r) for m, w, r in SUPPORTED],
        research=[dict(modules=m, what=w, record=r) for m, w, r in RESEARCH],
        not_supported=list(NOT_SUPPORTED),
        environment=env,
    )
