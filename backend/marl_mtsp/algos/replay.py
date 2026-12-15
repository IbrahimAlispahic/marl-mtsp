"""Shared replay buffer: every agent's transition goes into one ring buffer."""

from __future__ import annotations

import numpy as np


class ReplayBuffer:
    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        seed: int | None = None,
        prioritized: bool = False,
        alpha: float = 0.6,
    ) -> None:
        self.cap, self.size, self.ptr = capacity, 0, 0
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), np.float32)
        self.act = np.zeros(capacity, np.int64)
        self.rew = np.zeros(capacity, np.float32)
        self.done = np.zeros(capacity, np.float32)  # terminated only; truncation bootstraps
        self.rng = np.random.default_rng(seed)
        self.prioritized, self.alpha = prioritized, alpha
        self.prio = np.zeros(capacity, np.float64) if prioritized else None
        self.max_prio = 1.0

    def add(
        self, obs: np.ndarray, act: np.ndarray, rew: np.ndarray, next_obs: np.ndarray, done: np.ndarray
    ) -> None:
        n = len(obs)
        idx = (self.ptr + np.arange(n)) % self.cap
        self.obs[idx], self.act[idx], self.rew[idx] = obs, act, rew
        self.next_obs[idx], self.done[idx] = next_obs, done
        if self.prio is not None:
            self.prio[idx] = self.max_prio
        self.ptr = int((self.ptr + n) % self.cap)
        self.size = min(self.size + n, self.cap)

    def sample(self, batch: int, beta: float = 0.4) -> tuple[np.ndarray, ...]:
        if self.prio is None:
            idx = self.rng.integers(0, self.size, batch)
            w = np.ones(batch, np.float32)
        else:
            # ponytail: O(size) proportional sampling; swap for a sum-tree if PER becomes the default
            p = self.prio[: self.size] ** self.alpha
            p /= p.sum()
            idx = self.rng.choice(self.size, batch, p=p)
            w = ((self.size * p[idx]) ** (-beta)).astype(np.float32)
            w = (w / w.max()).astype(np.float32)
        return self.obs[idx], self.act[idx], self.rew[idx], self.next_obs[idx], self.done[idx], w, idx

    def update_priorities(self, idx: np.ndarray, td: np.ndarray) -> None:
        if self.prio is not None:
            pr = np.abs(td) + 1e-3
            self.prio[idx] = pr
            self.max_prio = max(self.max_prio, float(pr.max()))
