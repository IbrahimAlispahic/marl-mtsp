"""Batched multi-agent TSP environment (CONTRACTS.md §2).

`VecMtspEnv` is the only implementation: B independent envs, padded to (n_max agents, m_max targets)
with masks. `MtspEnv` is a thin B=1 wrapper whose N and M can change on every reset.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from marl_mtsp.config import EnvConfig, RewardConfig

OBS_VERSION = 1
_D = 1.0 / math.sqrt(2.0)
# index: 0 stay, 1 up(+y), 2 down, 3 left, 4 right, 5 up-left, 6 up-right, 7 down-left, 8 down-right
ACTIONS_9 = np.array(
    [[0, 0], [0, 1], [0, -1], [-1, 0], [1, 0], [-_D, _D], [_D, _D], [-_D, -_D], [_D, -_D]], dtype=np.float32
)
ACTIONS_4 = ACTIONS_9[1:5].copy()  # up, down, left, right
ACTION_NAMES_9 = ["stay", "up", "down", "left", "right", "up-left", "up-right", "down-left", "down-right"]
ACTION_NAMES_4 = ACTION_NAMES_9[1:5]


def action_vectors(action_set: int) -> np.ndarray:
    return ACTIONS_9 if action_set == 9 else ACTIONS_4


def action_names(action_set: int) -> list[str]:
    return ACTION_NAMES_9 if action_set == 9 else ACTION_NAMES_4


def obs_dim(k_targets: int = 8, k_agents: int = 4) -> int:
    return 15 + 6 * k_targets + 6 * k_agents


def max_steps_for(cfg: EnvConfig, n: int, m: int) -> int:
    return min(cfg.max_steps_base + cfg.max_steps_per_target * math.ceil(m / n), cfg.max_steps_cap)


@dataclass
class Layout:
    agents: np.ndarray  # (N, 2)
    targets: np.ndarray  # (M, 2)

    def to_json(self) -> dict[str, list[list[float]]]:
        return {"agents": self.agents.tolist(), "targets": self.targets.tolist()}


def _sample_points(
    rng: np.random.Generator, k: int, min_d: float, lo: float = 0.1, hi: float = 0.9
) -> np.ndarray:
    # ponytail: sequential rejection sampling; relaxes min_d by 10% if it jams (only near 50 targets)
    pts = np.empty((k, 2), dtype=np.float64)
    n = 0
    fails = 0
    while n < k:
        cand = rng.uniform(lo, hi, size=(64, 2))
        before = n
        for c in cand:
            if n == 0 or np.min(np.sum((pts[:n] - c) ** 2, axis=1)) >= min_d * min_d:
                pts[n] = c
                n += 1
                if n == k:
                    break
        fails = 0 if n > before else fails + 1
        if fails > 50:  # 3200 rejected candidates in a row: jammed
            min_d *= 0.9
            fails = 0
    return pts


def sample_layout(rng: np.random.Generator, n: int, m: int, cfg: EnvConfig) -> Layout:
    targets = _sample_points(rng, m, 2 * cfg.visit_radius)
    agents = _sample_points(rng, n, 2 * cfg.collision_radius)
    return Layout(agents=agents.astype(np.float32), targets=targets.astype(np.float32))


def seeded_layout(seed: int, n: int, m: int, cfg: EnvConfig) -> Layout:
    return sample_layout(np.random.default_rng(seed), n, m, cfg)


@dataclass
class EpisodeStats:
    n_agents: int
    n_targets: int
    length: int
    success: bool
    collisions: int
    total_reward: float  # summed over agents
    path_length: float  # summed over agents
    makespan_path: float  # max over agents
    targets_visited: int


@dataclass
class StepInfo:
    final_obs: np.ndarray | None = None  # (B, n_max, D) obs before auto-reset (valid where done)
    episodes: list[tuple[int, EpisodeStats]] = field(default_factory=list)  # (env index, stats)
    collisions_step: np.ndarray | None = None  # (B,) colliding pairs this step
    visits: np.ndarray | None = None  # (B, n_max) targets visited by each agent this step


Sampler = Callable[[np.random.Generator], tuple[int, int]]


class VecMtspEnv:
    """B envs in batched NumPy. Arrays are padded; use agent_mask / target_mask."""

    def __init__(
        self,
        num_envs: int,
        n_max: int,
        m_max: int,
        env_cfg: EnvConfig | None = None,
        reward_cfg: RewardConfig | None = None,
        seed: int | None = None,
        auto_reset: bool = True,
        sampler: Sampler | None = None,
        layout_seed: int | None = None,
    ) -> None:
        self.cfg = env_cfg or EnvConfig()
        self.rcfg = reward_cfg or RewardConfig()
        self.B, self.n_max, self.m_max = num_envs, n_max, m_max
        self.rng = np.random.default_rng(seed)
        self.auto_reset = auto_reset
        self.sampler: Sampler = sampler or (lambda _rng: (n_max, m_max))
        self.layout_seed = layout_seed  # if set: every reset uses this fixed layout ("seeded" mode)
        self.moves = action_vectors(self.cfg.action_set) * self.cfg.step_size
        self.n_actions = len(self.moves)
        self.obs_dim = obs_dim(self.cfg.k_targets, self.cfg.k_agents)
        B, N, M = num_envs, n_max, m_max
        self.pos = np.zeros((B, N, 2), np.float32)
        self.vel = np.zeros((B, N, 2), np.float32)
        self.tpos = np.zeros((B, M, 2), np.float32)
        self.visited = np.ones((B, M), bool)  # padding slots count as visited
        self.agent_mask = np.zeros((B, N), bool)
        self.target_mask = np.zeros((B, M), bool)
        self.n = np.zeros(B, np.int64)
        self.m = np.zeros(B, np.int64)
        self.t = np.zeros(B, np.int64)
        self.max_steps = np.ones(B, np.int64)
        self.assigned = -np.ones((B, N), np.int64)
        self.active = np.ones(B, bool)
        self.cum_reward = np.zeros((B, N), np.float32)
        self.path_len = np.zeros((B, N), np.float32)
        self.collisions = np.zeros(B, np.int64)
        self.layouts: list[Layout] = [Layout(np.zeros((0, 2)), np.zeros((0, 2)))] * B
        self.obs = np.zeros((B, N, self.obs_dim), np.float32)

    # ---------------- reset ----------------
    def reset(self, layouts: list[Layout] | None = None, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        for i in range(self.B):
            self._reset_one(i, layouts[i] if layouts is not None else None)
        self._assign()
        self.obs = self._observe()
        return self.obs.copy()

    def _new_layout(self) -> Layout:
        n, m = self.sampler(self.rng)
        if self.layout_seed is not None:
            return seeded_layout(self.layout_seed, n, m, self.cfg)
        return sample_layout(self.rng, n, m, self.cfg)

    def _reset_one(self, i: int, layout: Layout | None) -> None:
        lay = layout if layout is not None else self._new_layout()
        n, m = len(lay.agents), len(lay.targets)
        if not (1 <= n <= self.n_max and 1 <= m <= self.m_max):
            raise ValueError(f"layout {n}x{m} exceeds env capacity {self.n_max}x{self.m_max}")
        self.layouts[i] = lay
        self.n[i], self.m[i] = n, m
        self.pos[i] = 0.0
        self.pos[i, :n] = lay.agents
        self.vel[i] = 0.0
        self.tpos[i] = 0.0
        self.tpos[i, :m] = lay.targets
        self.visited[i] = True
        self.visited[i, :m] = False
        self.agent_mask[i] = False
        self.agent_mask[i, :n] = True
        self.target_mask[i] = False
        self.target_mask[i, :m] = True
        self.t[i] = 0
        self.max_steps[i] = max_steps_for(self.cfg, n, m)
        self.active[i] = True
        self.cum_reward[i] = 0.0
        self.path_len[i] = 0.0
        self.collisions[i] = 0

    # ---------------- dynamics ----------------
    def _raw_target_dists(self) -> np.ndarray:
        return np.linalg.norm(self.pos[:, :, None, :] - self.tpos[:, None, :, :], axis=-1)

    def _target_dists(self, d: np.ndarray | None = None) -> np.ndarray:
        """(B, N, M) agent-target distance, inf where agent invalid or target visited/padding.
        `d`: precomputed `_raw_target_dists()` for the current positions."""
        d = self._raw_target_dists() if d is None else d
        ok = self.agent_mask[:, :, None] & ~self.visited[:, None, :]
        return np.where(ok, d, np.inf)

    def _assign(self, D: np.ndarray | None = None) -> None:
        D = self._target_dists() if D is None else D
        B, N, M = D.shape
        assigned = -np.ones((B, N), np.int64)
        W = D.copy()
        rows = np.arange(B)
        for _ in range(N):
            flat = W.reshape(B, -1)
            k = np.argmin(flat, axis=1)
            ok = np.isfinite(flat[rows, k])
            if not ok.any():
                break
            b, a, t = rows[ok], k[ok] // M, k[ok] % M
            assigned[b, a] = t
            W[b, a, :] = np.inf
            W[b, :, t] = np.inf
        has = np.isfinite(D.min(axis=2)) if M else np.zeros((B, N), bool)
        left = (assigned < 0) & has
        if left.any():
            assigned[left] = np.argmin(D, axis=2)[left]
        self.assigned = assigned

    def _assigned_dist(self) -> np.ndarray:
        idx = np.clip(self.assigned, 0, None)
        tp = np.take_along_axis(self.tpos, idx[:, :, None].repeat(2, axis=2), axis=1)
        return np.linalg.norm(tp - self.pos, axis=-1)

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StepInfo]:
        cfg, rc = self.cfg, self.rcfg
        live = self.agent_mask & self.active[:, None]
        actions = np.asarray(actions, dtype=np.int64)
        move = self.moves[np.clip(actions, 0, self.n_actions - 1)]
        move[~live] = 0.0
        has_target = self.assigned >= 0
        d_old = self._assigned_dist()
        remaining_before = (~self.visited).sum(axis=1)

        old = self.pos
        raw = old + move
        new = np.clip(raw, 0.0, 1.0)
        hit_wall = np.any(np.abs(new - raw) > 1e-9, axis=-1) & live
        self.pos = new.astype(np.float32)
        delta = self.pos - old
        self.vel = delta / cfg.step_size
        self.path_len += np.linalg.norm(delta, axis=-1)
        d_new = self._assigned_dist()

        # 1. visits: closest agent within radius gets each unvisited target
        raw_d = self._raw_target_dists()  # positions are fixed from here on: compute once per step
        D = self._target_dists(raw_d)
        D = np.where(self.active[:, None, None], D, np.inf)
        if self.m_max:
            closest = np.argmin(D, axis=1)  # (B, M)
            newly = D.min(axis=1) < cfg.visit_radius
        else:
            closest = np.zeros((self.B, 0), np.int64)
            newly = np.zeros((self.B, 0), bool)
        visits = ((closest[:, None, :] == np.arange(self.n_max)[None, :, None]) & newly[:, None, :]).sum(
            axis=2
        )
        self.visited |= newly

        # 3. collisions (pairs closer than collision_radius)
        pd = np.linalg.norm(self.pos[:, :, None, :] - self.pos[:, None, :, :], axis=-1)
        pair = (pd < cfg.collision_radius) & live[:, :, None] & live[:, None, :]
        pair &= ~np.eye(self.n_max, dtype=bool)[None]
        coll_agent = pair.sum(axis=2)
        coll_pairs = pair.sum(axis=(1, 2)) // 2
        self.collisions += coll_pairs

        # rewards
        r = np.full((self.B, self.n_max), rc.step, np.float32)
        r += rc.visit * visits
        shaped = live & has_target
        if rc.progress_mode == "sign":
            away = np.where(remaining_before[:, None] == 1, rc.progress_away_last, rc.progress_away)
            prog = np.where(
                d_new < d_old - 1e-9, rc.progress_closer, np.where(d_new > d_old + 1e-9, away, 0.0)
            )
            r += np.where(shaped, prog, 0.0).astype(np.float32)
        elif rc.progress_mode == "potential":
            prog = rc.potential_coef * (d_old - rc.potential_gamma * d_new)
            r += np.where(shaped, prog, 0.0).astype(np.float32)
        r += rc.boundary * hit_wall
        r += rc.collision * coll_agent
        if rc.team_lambda > 0:
            mean = (r * live).sum(axis=1, keepdims=True) / np.maximum(live.sum(axis=1, keepdims=True), 1)
            r = (1 - rc.team_lambda) * r + rc.team_lambda * mean
        r = np.where(live, r, 0.0).astype(np.float32)
        self.cum_reward += r

        # 2. assignment for next step, time, termination
        D = self._target_dists(raw_d)
        self._assign(D)
        self.t += self.active
        terminated = self.active & self.visited.all(axis=1)
        truncated = self.active & ~terminated & (self.t >= self.max_steps)
        self.obs = self._observe(D)

        info = StepInfo(collisions_step=coll_pairs, visits=visits)
        done = terminated | truncated
        if done.any():
            for i in np.flatnonzero(done):
                info.episodes.append((int(i), self._stats(int(i), bool(terminated[i]))))
            if self.auto_reset:
                info.final_obs = self.obs.copy()
                for i in np.flatnonzero(done):
                    self._reset_one(int(i), None)
                self._assign()
                self.obs = self._observe()
            else:
                self.active &= ~done
        return self.obs.copy(), r, terminated, truncated, info

    def _stats(self, i: int, success: bool) -> EpisodeStats:
        n = int(self.n[i])
        return EpisodeStats(
            n_agents=n,
            n_targets=int(self.m[i]),
            length=int(self.t[i]),
            success=success,
            collisions=int(self.collisions[i]),
            total_reward=float(self.cum_reward[i, :n].sum()),
            path_length=float(self.path_len[i, :n].sum()),
            makespan_path=float(self.path_len[i, :n].max()),
            targets_visited=int(self.visited[i, : int(self.m[i])].sum()),
        )

    # ---------------- observation (CONTRACTS.md §2.4) ----------------
    def _observe(self, D: np.ndarray | None = None) -> np.ndarray:
        cfg = self.cfg
        B, N, M = self.B, self.n_max, self.m_max
        Kt, Ka = cfg.k_targets, cfg.k_agents
        pos = self.pos
        parts: list[np.ndarray] = [
            pos,
            self.vel,
            (self.t / self.max_steps)[:, None, None].repeat(N, axis=1).astype(np.float32),
        ]
        # assigned target (dx, dy, dist)
        has = (self.assigned >= 0)[:, :, None]
        idx = np.clip(self.assigned, 0, None)
        atp = np.take_along_axis(self.tpos, idx[:, :, None].repeat(2, axis=2), axis=1)
        arel = np.where(has, atp - pos, 0.0)
        parts += [arel, np.linalg.norm(arel, axis=-1, keepdims=True)]

        # K nearest unvisited targets
        D = self._target_dists() if D is None else D
        if M < Kt:
            D = np.concatenate([D, np.full((B, N, Kt - M), np.inf)], axis=2)
        tpos = np.concatenate([self.tpos, np.zeros((B, max(Kt - M, 0), 2), np.float32)], axis=1)
        order = np.argsort(D, axis=2, kind="stable")[:, :, :Kt]
        d = np.take_along_axis(D, order, axis=2)
        valid = np.isfinite(d)
        tp = tpos[np.arange(B)[:, None, None], order]  # (B, N, Kt, 2)
        rel = np.where(valid[..., None], tp - pos[:, :, None, :], 0.0)
        is_me = (order == self.assigned[:, :, None]) & valid
        cnt = np.zeros((B, tpos.shape[1]), np.int64)
        bi, ai = np.nonzero(self.assigned >= 0)
        np.add.at(cnt, (bi, self.assigned[bi, ai]), 1)
        cnt_k = np.take_along_axis(cnt[:, None, :].repeat(N, axis=1), order, axis=2)
        is_other = ((cnt_k - is_me) > 0) & valid
        tfeat = np.concatenate(
            [
                rel,
                np.where(valid, d, 0.0)[..., None],
                is_me[..., None],
                is_other[..., None],
                valid[..., None],
            ],
            axis=-1,
        )
        parts.append(tfeat.reshape(B, N, Kt * 6))

        # K nearest other agents
        pd = np.linalg.norm(pos[:, :, None, :] - pos[:, None, :, :], axis=-1)
        okp = self.agent_mask[:, :, None] & self.agent_mask[:, None, :] & ~np.eye(N, dtype=bool)[None]
        pd = np.where(okp, pd, np.inf)
        apos, aatp, ahas = pos, atp, self.assigned >= 0
        if N - 1 < Ka:
            padn = Ka - (N - 1)
            pd = np.concatenate([pd, np.full((B, N, padn), np.inf)], axis=2)
            apos = np.concatenate([pos, np.zeros((B, padn, 2), np.float32)], axis=1)
            aatp = np.concatenate([atp, np.zeros((B, padn, 2), np.float32)], axis=1)
            ahas = np.concatenate([ahas, np.zeros((B, padn), bool)], axis=1)
        order = np.argsort(pd, axis=2, kind="stable")[:, :, :Ka]
        d = np.take_along_axis(pd, order, axis=2)
        valid = np.isfinite(d)
        bidx = np.arange(B)[:, None, None]
        orel = np.where(valid[..., None], apos[bidx, order] - pos[:, :, None, :], 0.0)
        ovalid_t = valid & ahas[bidx, order]
        otgt = np.where(ovalid_t[..., None], aatp[bidx, order] - pos[:, :, None, :], 0.0)
        afeat = np.concatenate([orel, np.where(valid, d, 0.0)[..., None], otgt, valid[..., None]], axis=-1)
        parts.append(afeat.reshape(B, N, Ka * 6))

        # global context + walls
        remaining = (~self.visited).sum(axis=1) / np.maximum(self.m, 1)
        g = np.stack([remaining, self.n / 10.0, self.m / 50.0], axis=1)[:, None, :].repeat(N, axis=1)
        walls = np.concatenate([pos[..., :1], 1 - pos[..., :1], pos[..., 1:], 1 - pos[..., 1:]], axis=-1)
        parts += [g, walls]
        obs = np.concatenate([p.astype(np.float32) for p in parts], axis=-1)
        obs[~self.agent_mask] = 0.0
        return obs

    # ---------------- UI helpers ----------------
    def frame(self, i: int = 0) -> dict[str, Any]:
        n, m = int(self.n[i]), int(self.m[i])
        return {
            "step": int(self.t[i]),
            "max_steps": int(self.max_steps[i]),
            "positions": self.pos[i, :n].tolist(),
            "velocities": self.vel[i, :n].tolist(),
            "targets": self.tpos[i, :m].tolist(),
            "visited": self.visited[i, :m].tolist(),
            "assignments": self.assigned[i, :n].tolist(),
            "cum_rewards": self.cum_reward[i, :n].tolist(),
            "path_lengths": self.path_len[i, :n].tolist(),
            "collisions": int(self.collisions[i]),
            "n_visited": int(self.visited[i, :m].sum()),
        }


class MtspEnv:
    """Single env; N and M are chosen at each reset."""

    def __init__(
        self,
        env_cfg: EnvConfig | None = None,
        reward_cfg: RewardConfig | None = None,
        seed: int | None = None,
    ):
        self.cfg = env_cfg or EnvConfig()
        self.rcfg = reward_cfg or RewardConfig()
        self.rng = np.random.default_rng(seed)
        self.vec: VecMtspEnv | None = None

    def reset(
        self,
        n_agents: int = 4,
        n_targets: int = 20,
        mode: str = "random",
        layout_seed: int | None = None,
        layout: Layout | None = None,
        seed: int | None = None,
    ) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if mode == "manual":
            if layout is None:
                raise ValueError("manual mode requires a layout")
            lay = Layout(np.asarray(layout.agents, np.float32), np.asarray(layout.targets, np.float32))
        elif mode == "seeded":
            lay = seeded_layout(int(layout_seed or 0), n_agents, n_targets, self.cfg)
        else:
            lay = sample_layout(self.rng, n_agents, n_targets, self.cfg)
        self.vec = VecMtspEnv(1, len(lay.agents), len(lay.targets), self.cfg, self.rcfg, auto_reset=False)
        return self.vec.reset([lay])[0]

    @property
    def env(self) -> VecMtspEnv:
        assert self.vec is not None, "call reset() first"
        return self.vec

    @property
    def layout(self) -> Layout:
        return self.env.layouts[0]

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool, bool, StepInfo]:
        obs, r, term, trunc, info = self.env.step(np.asarray(actions)[None])
        return obs[0], r[0], bool(term[0]), bool(trunc[0]), info

    def state(self) -> dict[str, Any]:
        return self.env.frame(0)
