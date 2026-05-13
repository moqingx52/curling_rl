"""Gymnasium + ctypes integration for DigitalCurling."""

from curling_rl.envs import CurlingGameEnv, CurlingMiniEnv, FlattenGameObservation
from curling_rl.robot import APIRulePolicy, OpponentPool, Policy, TeeGreedyPolicy
from curling_rl.tactics import APITacticAdapter, AdapterConfig, HybridActionProjector

__version__ = "0.1.0"
__all__ = [
    "APIRulePolicy",
    "CurlingMiniEnv",
    "CurlingGameEnv",
    "FlattenGameObservation",
    "OpponentPool",
    "Policy",
    "TeeGreedyPolicy",
    "APITacticAdapter",
    "AdapterConfig",
    "HybridActionProjector",
    "__version__",
]
