"""Inference policies: learned models and the non-learning baselines (CONTRACTS.md §5)."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn

from marl_mtsp.config import EnvConfig, PolicySpec
from marl_mtsp.env import Layout, VecMtspEnv, action_vectors

BASELINES = ["random", "greedy", "classical"]
ScoreKind = Literal["q", "probs"] | None


class Policy:
    name: str = "policy"
    score_kind: ScoreKind = None
    action_set: int = 9

    def __init__(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(seed)

    def reset(self, env: VecMtspEnv) -> None:  # noqa: B027 - optional hook
        pass

    def act(self, env: VecMtspEnv, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        raise NotImplementedError


def select_actions(
    scores: np.ndarray,
    selection: str,
    temperature: float,
    epsilon: float,
    rng: np.random.Generator,
    kind: str = "q",
) -> np.ndarray:
    """scores (..., A) -> actions (...). For kind == 'probs' softmax samples from probs^(1/T)."""
    if selection == "argmax":
        return scores.argmax(-1)
    if selection == "epsilon":
        greedy = scores.argmax(-1)
        rand = rng.integers(0, scores.shape[-1], size=greedy.shape)
        return np.where(rng.random(greedy.shape) < epsilon, rand, greedy)
    t = max(float(temperature), 1e-3)
    logits = np.log(np.clip(scores, 1e-12, None)) if kind == "probs" else scores
    z = logits / t
    z = z - z.max(-1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(-1, keepdims=True)
    u = rng.random(p.shape[:-1] + (1,))
    return np.minimum((p.cumsum(-1) < u).sum(-1), scores.shape[-1] - 1)


class ModelPolicy(Policy):
    def __init__(
        self, net: nn.Module, meta: dict[str, Any], spec: PolicySpec, seed: int | None = None
    ) -> None:
        super().__init__(seed)
        self.net, self.meta, self.spec = net, meta, spec
        self.name = spec.name
        self.action_set = int(meta["action_set"])
        self.score_kind = "probs" if meta["algo"] == "reinforce" else "q"

    @torch.no_grad()
    def act(self, env: VecMtspEnv, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        out = self.net(torch.as_tensor(obs)).numpy()
        if self.score_kind == "probs":
            out = np.exp(out - out.max(-1, keepdims=True))
            out /= out.sum(-1, keepdims=True)
            sel, temp = self.spec.selection, self.spec.temperature
            # REINFORCE policies sample from pi at T=1 unless the user moved the slider
            acts = select_actions(out, sel, temp, self.spec.epsilon, self.rng, "probs")
        else:
            acts = select_actions(
                out, self.spec.selection, self.spec.temperature, self.spec.epsilon, self.rng
            )
        return acts, out


class RandomPolicy(Policy):
    name = "random"

    def act(self, env: VecMtspEnv, obs: np.ndarray) -> tuple[np.ndarray, None]:
        return self.rng.integers(0, env.n_actions, size=(env.B, env.n_max)), None


def _toward(env: VecMtspEnv, goal: np.ndarray, has: np.ndarray) -> np.ndarray:
    """Action minimising distance to goal (B,N,2); 'stay'/first action where has is False."""
    cand = env.pos[:, :, None, :] + env.moves[None, None]  # (B,N,A,2)
    cand = np.clip(cand, 0, 1)
    d = np.linalg.norm(cand - goal[:, :, None, :], axis=-1)
    return np.where(has, d.argmin(-1), 0)


class GreedyPolicy(Policy):
    """Move toward the assigned target along the best discrete direction."""

    name = "greedy"

    def act(self, env: VecMtspEnv, obs: np.ndarray) -> tuple[np.ndarray, None]:
        idx = np.clip(env.assigned, 0, None)
        goal = np.take_along_axis(env.tpos, idx[:, :, None].repeat(2, axis=2), axis=1)
        return _toward(env, goal, env.assigned >= 0), None


# ---------------- classical: k-means partition + NN + 2-opt tours ----------------


def _path_len(pts: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()) if len(pts) > 1 else 0.0


def _tour(start: np.ndarray, targets: np.ndarray) -> list[int]:
    """Open path from start through all targets: nearest neighbour then 2-opt. Returns target order."""
    m = len(targets)
    if m == 0:
        return []
    left = list(range(m))
    order: list[int] = []
    cur = start
    while left:
        j = min(left, key=lambda k: float(np.sum((targets[k] - cur) ** 2)))
        order.append(j)
        left.remove(j)
        cur = targets[j]
    pts = np.vstack([start[None], targets[order]])
    improved = True
    while improved:  # ponytail: O(m^2) per sweep, fine for m <= 50
        improved = False
        for i in range(1, len(pts) - 1):
            for k in range(i + 1, len(pts)):
                a, b = pts[i - 1], pts[i]
                c = pts[k]
                d_next = pts[k + 1] if k + 1 < len(pts) else None
                old = np.linalg.norm(a - b) + (np.linalg.norm(c - d_next) if d_next is not None else 0.0)
                new = np.linalg.norm(a - c) + (np.linalg.norm(b - d_next) if d_next is not None else 0.0)
                if new < old - 1e-9:
                    pts[i : k + 1] = pts[i : k + 1][::-1].copy()
                    order[i - 1 : k] = order[i - 1 : k][::-1]
                    improved = True
    return order


def plan_routes(layout: Layout, seed: int = 0) -> list[list[int]]:
    """Partition targets among agents (k-means seeded at agent positions, Hungarian cluster->agent), then tours."""
    A, T = np.asarray(layout.agents, float), np.asarray(layout.targets, float)
    n, m = len(A), len(T)
    k = min(n, m)
    cent = A[:k].copy() if k == n else T[np.random.default_rng(seed).choice(m, k, replace=False)]
    for _ in range(30):
        lab = np.linalg.norm(T[:, None] - cent[None], axis=-1).argmin(1)
        new = np.array([T[lab == c].mean(0) if (lab == c).any() else cent[c] for c in range(k)])
        if np.allclose(new, cent):
            break
        cent = new
    rows, cols = linear_sum_assignment(np.linalg.norm(A[:, None] - cent[None], axis=-1))
    routes: list[list[int]] = [[] for _ in range(n)]
    for a, c in zip(rows, cols, strict=True):
        ids = np.flatnonzero(lab == c)
        routes[a] = [int(ids[j]) for j in _tour(A[a], T[ids])]
    return routes


def classical_routes(layout: Layout, env_cfg: EnvConfig | None = None) -> list[list[list[float]]]:
    A, T = np.asarray(layout.agents), np.asarray(layout.targets)
    return [[A[a].tolist()] + [T[j].tolist() for j in r] for a, r in enumerate(plan_routes(layout))]


def planned_length(layout: Layout) -> float:
    return sum(_path_len(np.array(r)) for r in classical_routes(layout))


class ClassicalPolicy(Policy):
    name = "classical"

    def reset(self, env: VecMtspEnv) -> None:
        self.routes = [plan_routes(env.layouts[i]) for i in range(env.B)]

    def act(self, env: VecMtspEnv, obs: np.ndarray) -> tuple[np.ndarray, None]:
        goal = np.zeros((env.B, env.n_max, 2), np.float32)
        has = np.zeros((env.B, env.n_max), bool)
        for b in range(env.B):
            for a, route in enumerate(self.routes[b]):
                nxt = next((j for j in route if not env.visited[b, j]), None)
                if nxt is not None:
                    goal[b, a], has[b, a] = env.tpos[b, nxt], True
        acts = _toward(env, goal, has)
        if env.n_actions == 4:
            acts = np.where(has, acts, 0)
        return acts, None


def make_policy(spec: PolicySpec, env_cfg: EnvConfig | None = None, seed: int | None = None) -> Policy:
    if spec.kind == "baseline":
        cls = {"random": RandomPolicy, "greedy": GreedyPolicy, "classical": ClassicalPolicy}.get(spec.name)
        if cls is None:
            raise ValueError(f"unknown baseline {spec.name!r}")
        p: Policy = cls(seed)
        p.action_set = env_cfg.action_set if env_cfg else 9
        return p
    from marl_mtsp.registry.models import load_net

    net, meta = load_net(spec.name)
    return ModelPolicy(net, meta, spec, seed)


__all__ = [
    "BASELINES",
    "Policy",
    "make_policy",
    "classical_routes",
    "planned_length",
    "plan_routes",
    "select_actions",
    "action_vectors",
]
