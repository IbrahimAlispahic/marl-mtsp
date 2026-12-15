"""REINFORCE with parameter sharing: full on-policy episodes, per-agent discounted returns,
mean-return baseline, entropy bonus."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from marl_mtsp.config import ReinforceConfig


def discounted_returns(rewards: np.ndarray, live: np.ndarray, gamma: float) -> np.ndarray:
    """rewards, live: (T, B, N) -> returns (T, B, N); returns are zero where not live."""
    out = np.zeros_like(rewards)
    g = np.zeros(rewards.shape[1:], np.float32)
    for t in range(len(rewards) - 1, -1, -1):
        g = np.where(live[t], rewards[t] + gamma * g, 0.0)
        out[t] = g
    return out


class ReinforceLearner:
    def __init__(self, net: nn.Module, cfg: ReinforceConfig) -> None:
        self.net, self.cfg = net, cfg
        self.opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)

    def update(self, obs: np.ndarray, actions: np.ndarray, returns: np.ndarray) -> tuple[float, float]:
        """Flat arrays over live (t, b, agent) samples. Returns (loss, entropy)."""
        adv = returns - returns.mean()
        adv = adv / (adv.std() + 1e-6)
        logits = self.net(torch.from_numpy(obs))
        logp = torch.log_softmax(logits, dim=-1)
        lp_a = logp.gather(1, torch.from_numpy(actions)[:, None]).squeeze(1)
        ent = -(logp.exp() * logp).sum(-1).mean()
        loss = -(lp_a * torch.from_numpy(adv.astype(np.float32))).mean() - self.cfg.entropy_coef * ent
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.grad_clip)
        self.opt.step()
        return float(loss.item()), float(ent.item())
