"""DQN learner with parameter sharing (Double DQN, dueling, soft/hard target, Huber, grad clip, optional PER)."""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from marl_mtsp.algos.replay import ReplayBuffer
from marl_mtsp.config import DQNConfig


class DQNLearner:
    def __init__(self, net: nn.Module, cfg: DQNConfig) -> None:
        self.net, self.cfg = net, cfg
        self.target = copy.deepcopy(net).requires_grad_(False)
        self.opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.updates = 0

    def set_progress(self, frac: float) -> float:
        """Cosine LR decay to lr_final (if set). Returns the current lr."""
        c = self.cfg
        lr = (
            c.lr
            if c.lr_final is None
            else c.lr_final + 0.5 * (c.lr - c.lr_final) * (1 + math.cos(math.pi * frac))
        )
        for g in self.opt.param_groups:
            g["lr"] = lr
        return lr

    def update(self, buf: ReplayBuffer, beta: float = 0.4) -> tuple[float, float]:
        c = self.cfg
        o, a, r, o2, d, w, idx = buf.sample(c.batch_size, beta)
        o_t, o2_t = torch.from_numpy(o), torch.from_numpy(o2)
        a_t = torch.from_numpy(a)
        q = self.net(o_t).gather(1, a_t[:, None]).squeeze(1)
        with torch.no_grad():
            if c.double:
                a2 = self.net(o2_t).argmax(1, keepdim=True)
                q2 = self.target(o2_t).gather(1, a2).squeeze(1)
            else:
                q2 = self.target(o2_t).max(1).values
            y = torch.from_numpy(r) + c.gamma * (1.0 - torch.from_numpy(d)) * q2
        td = q - y
        per_sample = F.huber_loss(q, y, reduction="none") if c.loss == "huber" else F.mse_loss(q, y, reduction="none")
        loss = (torch.from_numpy(w) * per_sample).mean()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), c.grad_clip)
        self.opt.step()
        self.updates += 1
        if c.target_update == "soft":
            with torch.no_grad():
                for p, tp in zip(self.net.parameters(), self.target.parameters(), strict=True):
                    tp.lerp_(p, c.tau)
        elif self.updates % c.hard_update_every == 0:
            self.target.load_state_dict(self.net.state_dict())
        if buf.prioritized:
            buf.update_priorities(idx, td.detach().numpy())
        return float(loss.item()), float(q.detach().mean().item())


def epsilon_at(cfg: DQNConfig, frac: float) -> float:
    """Linear decay from eps_start to eps_end over the first eps_fraction of training."""
    if cfg.eps_fraction <= 0:
        return cfg.eps_end
    return cfg.eps_start + (cfg.eps_end - cfg.eps_start) * min(frac / cfg.eps_fraction, 1.0)


def eps_greedy(q: np.ndarray, eps: float, rng: np.random.Generator) -> np.ndarray:
    greedy = q.argmax(-1)
    rand = rng.integers(0, q.shape[-1], size=greedy.shape)
    return np.where(rng.random(greedy.shape) < eps, rand, greedy)
