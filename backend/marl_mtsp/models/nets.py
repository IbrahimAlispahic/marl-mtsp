"""Shared-parameter networks: one net serves every agent (obs is agent-centric, fixed size)."""

from __future__ import annotations

import torch
from torch import nn

from marl_mtsp.config import EnvConfig, NetConfig


def mlp(sizes: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for a, b in zip(sizes[:-1], sizes[1:], strict=True):
        layers += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*layers)


class Head(nn.Module):
    """Linear head, optionally dueling: Q = V + A - mean(A)."""

    def __init__(self, d_in: int, n_out: int, dueling: bool) -> None:
        super().__init__()
        self.dueling = dueling
        self.adv = nn.Linear(d_in, n_out)
        self.val = nn.Linear(d_in, 1) if dueling else None

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        a = self.adv(h)
        if self.val is None:
            return a
        return self.val(h) + a - a.mean(dim=-1, keepdim=True)


class MLPNet(nn.Module):
    """obs -> hidden... -> n_actions. Used as QNet (Q-values) and PolicyNet (logits)."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: list[int], dueling: bool = False) -> None:
        super().__init__()
        self.trunk = mlp([obs_dim, *hidden])
        self.head = Head(hidden[-1], n_actions, dueling)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(obs))


class AttnNet(nn.Module):
    """Set encoder: shared slot MLP for target/agent slots, single-head attention with own state as query."""

    def __init__(
        self, obs_dim: int, n_actions: int, hidden: list[int], k_t: int, k_a: int, dueling: bool
    ) -> None:
        super().__init__()
        self.k_t, self.k_a, d = k_t, k_a, 64
        self.own_dim = obs_dim - 6 * (k_t + k_a)
        self.own = mlp([self.own_dim, d, d])
        self.tslot = mlp([5, d, d])
        self.aslot = mlp([5, d, d])
        self.q = nn.Linear(d, d)
        self.trunk = mlp([3 * d, *hidden])
        self.head = Head(hidden[-1], n_actions, dueling)

    def _pool(self, own: torch.Tensor, slots: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        att = torch.einsum("bd,bkd->bk", self.q(own), slots) / 8.0
        att = att.masked_fill(mask < 0.5, -1e9)
        w = torch.softmax(att, dim=-1) * (mask.sum(-1, keepdim=True) > 0)
        return torch.einsum("bk,bkd->bd", w, slots)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        lead = obs.shape[:-1]
        x = obs.reshape(-1, obs.shape[-1])
        t0, a0 = 8, 8 + 6 * self.k_t
        ts = x[:, t0:a0].reshape(-1, self.k_t, 6)
        as_ = x[:, a0 : a0 + 6 * self.k_a].reshape(-1, self.k_a, 6)
        own = self.own(torch.cat([x[:, :t0], x[:, a0 + 6 * self.k_a :]], dim=-1))
        tp = self._pool(own, self.tslot(ts[..., :5]), ts[..., 5])
        ap = self._pool(own, self.aslot(as_[..., :5]), as_[..., 5])
        out = self.head(self.trunk(torch.cat([own, tp, ap], dim=-1)))
        return out.reshape(*lead, -1)


def build_net(
    net_cfg: NetConfig, obs_dim: int, n_actions: int, dueling: bool, env_cfg: EnvConfig
) -> nn.Module:
    if net_cfg.arch == "attention":
        return AttnNet(obs_dim, n_actions, net_cfg.hidden, env_cfg.k_targets, env_cfg.k_agents, dueling)
    return MLPNet(obs_dim, n_actions, net_cfg.hidden, dueling)
