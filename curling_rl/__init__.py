"""Gymnasium + ctypes integration for DigitalCurling."""

from curling_rl.envs import CurlingMiniEnv
from curling_rl.robot import Policy, TeeGreedyPolicy
from curling_rl.tactics import APITacticAdapter, AdapterConfig, HybridActionProjector

__version__ = "0.1.0"
__all__ = [
    "CurlingMiniEnv",
    "Policy",
    "TeeGreedyPolicy",
    "APITacticAdapter",
    "AdapterConfig",
    "HybridActionProjector",
    "__version__",
]
