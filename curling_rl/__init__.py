"""Gymnasium + ctypes integration for DigitalCurling."""

from curling_rl.envs import CurlingMiniEnv
from curling_rl.robot import Policy, TeeGreedyPolicy

__version__ = "0.1.0"
__all__ = ["CurlingMiniEnv", "Policy", "TeeGreedyPolicy", "__version__"]
