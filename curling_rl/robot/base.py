"""Abstract policy interface for Gymnasium-compatible agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import numpy as np


class Policy(ABC):
    """Maps observations (and optional info) to a flat action vector."""

    @abstractmethod
    def reset(self, *, seed: Optional[int] = None) -> None:
        """Called at the start of each episode."""

    @abstractmethod
    def act(self, obs: np.ndarray, info: Dict[str, Any]) -> np.ndarray:
        """Return action with same shape/dtype as the env action_space."""
