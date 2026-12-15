"""Success-gated curriculum over (N agents, M targets) ranges."""

from __future__ import annotations

from collections import deque

import numpy as np

from marl_mtsp.config import CurriculumConfig


class Curriculum:
    def __init__(self, cfg: CurriculumConfig, fixed: tuple[int, int] | None = None) -> None:
        self.cfg = cfg
        (a_lo, a_hi), (t_lo, t_hi) = cfg.n_agents, cfg.n_targets
        self.lo = (a_lo, t_lo)
        self.levels: list[tuple[int, int]] = []
        if fixed is not None or not cfg.enabled:
            self.levels = [fixed or (a_hi, t_hi)]
            self.lo = fixed or (a_lo, t_lo)
        else:
            a, t = min(cfg.start_n_agents_max, a_hi), min(cfg.start_n_targets_max, t_hi)
            while True:
                self.levels.append((a, t))
                if (a, t) == (a_hi, t_hi):
                    break
                a, t = min(a + cfg.agents_increment, a_hi), min(t + cfg.targets_increment, t_hi)
        self.level = 0
        self.window: deque[bool] = deque(maxlen=cfg.window)
        self.episodes_at_level = 0

    @property
    def max_n(self) -> tuple[int, int]:
        return self.levels[-1]

    @property
    def current(self) -> tuple[int, int]:
        return self.levels[self.level]

    def sample(self, rng: np.random.Generator) -> tuple[int, int]:
        a_hi, t_hi = self.current
        return int(rng.integers(min(self.lo[0], a_hi), a_hi + 1)), int(
            rng.integers(min(self.lo[1], t_hi), t_hi + 1)
        )

    def update(self, success: bool) -> bool:
        """Record an episode outcome; returns True if the level advanced."""
        self.window.append(success)
        self.episodes_at_level += 1
        c = self.cfg
        if (
            self.level < len(self.levels) - 1
            and self.episodes_at_level >= c.min_episodes_per_level
            and len(self.window) == self.window.maxlen
            and float(np.mean(self.window)) >= c.success_threshold
        ):
            self.level += 1
            self.window.clear()
            self.episodes_at_level = 0
            return True
        return False

    @property
    def success_rate(self) -> float:
        return float(np.mean(self.window)) if self.window else 0.0
