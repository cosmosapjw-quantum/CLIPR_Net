"""Opt-in discovery and selective acquisition, independent of engine defaults."""
from .screen import Candidate, Result, screen
from .menu import reachable

__version__ = "0.1.0"
__all__ = ["Candidate", "Result", "screen", "reachable"]
