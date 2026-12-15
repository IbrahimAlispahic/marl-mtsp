"""Training loop (DQN / REINFORCE). See CONTRACTS.md §5. (being implemented by orchestrator)"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from marl_mtsp.config import TrainConfig


def run_training(cfg: TrainConfig, run_name: str | None = None,
                 should_stop: Callable[[], bool] | None = None) -> dict[str, Any]:
    raise NotImplementedError
