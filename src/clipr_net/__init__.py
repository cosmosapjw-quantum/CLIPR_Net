"""CLIPR-Net: single-read delayed feedback, selective relational recovery and search adapters.

The names below are the estimator of the original study. The modules of
release 1.0.0 are imported on first use:

contract   tick stream with an enforced information boundary
ledger     exactly-once feedback ledger
board      direct path and skippable relational branch
gate       decision-value arithmetic and the mismatch monitor
cache      exact memo and licensed reuse
cost       phase meter
policies   block policies and the release default
stream     six-bit stream runner
games      game interface, tic-tac-toe family and the ring game
search     PUCT with memoized evaluation
quartz     client of the QUARTZ server
reentry    opt-in randomized audits of a withdrawn guard
release    support table
joint      research-only two-arm probe/release DTOs, commitments, and MEI helpers
capsule    research-only content x role conceptual field (lazy-imported)
alin       research-only decoupled latent GNN and RandWire DAG (lazy-imported)
game_contract  research-only observation contracts and 7-key memo partitioning (lazy-imported)
quartz_gpu     research-only CLIPR PyTorch GPU QZ173 worker for QUARTZ (lazy torch import)
quartz_cpu     research-only CPU feedback controller for QUARTZ telemetry (lazy torch import)
"""

from .decision import action, advantage, estimate, proposal, radius, recover

__all__ = ["action", "proposal", "recover", "advantage", "estimate", "radius"]
__version__ = "1.3.0rc2.dev0"
