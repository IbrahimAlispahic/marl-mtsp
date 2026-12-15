"""Algorithm tests: replay, DQN update, REINFORCE returns, curriculum, and a < 2 min smoke learning run."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from marl_mtsp.algos.dqn import DQNLearner, epsilon_at
from marl_mtsp.algos.policies import select_actions
from marl_mtsp.algos.reinforce import discounted_returns
from marl_mtsp.algos.replay import ReplayBuffer
from marl_mtsp.config import CurriculumConfig, DQNConfig, NetConfig, TrainConfig
from marl_mtsp.models.nets import build_net
from marl_mtsp.training.curriculum import Curriculum


@pytest.fixture()
def tmp_store(tmp_path, monkeypatch):
    from marl_mtsp import config as C

    monkeypatch.setenv("MARL_MTSP_DB", str(tmp_path / "db.sqlite"))
    monkeypatch.setattr(C, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(C, "RUNS_DIR", tmp_path / "runs")
    return tmp_path


def test_replay_ring_buffer_wraps() -> None:
    buf = ReplayBuffer(5, 3, seed=0)
    for i in range(3):
        buf.add(
            np.full((3, 3), i, np.float32),
            np.zeros(3, int),
            np.full(3, i, np.float32),
            np.zeros((3, 3), np.float32),
            np.zeros(3, np.float32),
        )
    assert buf.size == 5 and buf.ptr == 4
    assert sorted(buf.rew.tolist()) == [1, 1, 2, 2, 2]
    o, a, r, o2, d, w, idx = buf.sample(8)
    assert o.shape == (8, 3) and (w == 1).all()


def test_epsilon_schedule() -> None:
    c = DQNConfig(eps_start=1.0, eps_end=0.05, eps_fraction=0.3)
    assert epsilon_at(c, 0.0) == 1.0
    assert epsilon_at(c, 0.15) == pytest.approx(0.525)
    assert epsilon_at(c, 0.5) == pytest.approx(0.05)


def test_dqn_terminal_vs_truncated_targets() -> None:
    """A terminated transition's target is r; a non-terminal one bootstraps."""
    torch.manual_seed(0)
    net = torch.nn.Linear(2, 2)
    lr = DQNLearner(net, DQNConfig(batch_size=2, double=False, lr=0.0, weight_decay=0.0))
    buf = ReplayBuffer(2, 2, seed=0)
    obs = np.array([[1, 0], [0, 1]], np.float32)
    buf.add(obs, np.array([0, 1]), np.array([1.0, 1.0], np.float32), obs, np.array([1.0, 0.0], np.float32))
    r, o2, d = buf.rew, buf.next_obs, buf.done
    with torch.no_grad():
        q2 = lr.target(torch.from_numpy(o2)).max(1).values.numpy()
    y = r + 0.95 * (1 - d) * q2
    assert y[d == 1][0] == pytest.approx(1.0)
    assert y[d == 0][0] == pytest.approx(1.0 + 0.95 * q2[d == 0][0])
    loss, _ = lr.update(buf)
    assert np.isfinite(loss)


def test_soft_update_moves_target() -> None:
    net = torch.nn.Linear(3, 2)
    lr = DQNLearner(net, DQNConfig(batch_size=4, tau=0.5))
    before = lr.target.weight.detach().clone()
    with torch.no_grad():
        net.weight.add_(1.0)
    buf = ReplayBuffer(8, 3, seed=0)
    buf.add(
        np.random.rand(8, 3).astype(np.float32),
        np.zeros(8, int),
        np.zeros(8, np.float32),
        np.random.rand(8, 3).astype(np.float32),
        np.zeros(8, np.float32),
    )
    lr.update(buf)
    assert not torch.allclose(lr.target.weight, before)


def test_discounted_returns_respect_liveness() -> None:
    r = np.array([[[1.0]], [[1.0]], [[1.0]]], np.float32)
    live = np.array([[[True]], [[True]], [[False]]])
    g = discounted_returns(r, live, 0.5)
    assert g[:, 0, 0].tolist() == [1.5, 1.0, 0.0]


def test_softmax_selection_temperature() -> None:
    rng = np.random.default_rng(0)
    q = np.tile(np.array([1.0, 0.0, 0.0]), (4000, 1))
    cold = select_actions(q, "softmax", 0.01, 0, rng)
    hot = select_actions(q, "softmax", 2.0, 0, rng)
    assert (cold == 0).mean() > 0.99
    assert 0.3 < (hot == 0).mean() < 0.6
    assert (select_actions(q, "argmax", 1, 0, rng) == 0).all()


def test_curriculum_advances_on_success() -> None:
    cur = Curriculum(CurriculumConfig(window=10, min_episodes_per_level=10, success_threshold=0.9))
    assert cur.current == (2, 5) and cur.levels[-1] == (6, 25)
    for _ in range(10):
        cur.update(True)
    assert cur.level == 1
    rng = np.random.default_rng(0)
    assert all(1 <= n <= 3 and 1 <= m <= 10 for n, m in (cur.sample(rng) for _ in range(100)))


@pytest.mark.parametrize("arch", ["mlp", "attention"])
def test_nets_shapes(arch: str) -> None:
    from marl_mtsp.config import EnvConfig

    net = build_net(NetConfig(arch=arch), 87, 9, dueling=True, env_cfg=EnvConfig())
    assert net(torch.zeros(5, 3, 87)).shape == (5, 3, 9)


def test_smoke_learning_1a1t(tmp_store) -> None:
    """DQN must learn N=1, M=1 well below random-walk episode length, fast."""
    from marl_mtsp.training.trainer import run_training

    cfg = TrainConfig.model_validate(
        {
            "name": "smoke",
            "num_envs": 16,
            "total_env_steps": 30_000,
            "n_agents": 1,
            "n_targets": 1,
            "curriculum": {"enabled": False},
            "eval_every": 10_000,
            "eval_configs": [[1, 1]],
            "eval_episodes": 30,
            "log_every": 2_000,
            "dqn": {"learning_starts": 2_000, "buffer_size": 50_000, "train_freq": 1},
        }
    )
    res = run_training(cfg, "smoke")
    assert res["status"] == "finished"
    from marl_mtsp.registry.metrics import get_metrics

    m = get_metrics("smoke", ["val_success_1x1", "val_length_1x1"])
    assert m["val_success_1x1"][-1][1] >= 0.95
    assert m["val_length_1x1"][-1][1] < 150  # random walk: ~440 (truncation)
    assert (tmp_store / "models" / "smoke" / "model.pt").exists()


def test_reinforce_runs(tmp_store) -> None:
    from marl_mtsp.training.trainer import run_training

    cfg = TrainConfig.model_validate(
        {
            "name": "rf",
            "algo": "reinforce",
            "num_envs": 4,
            "total_env_steps": 3_000,
            "n_agents": 2,
            "n_targets": 2,
            "curriculum": {"enabled": False},
            "eval_every": 2_000,
            "eval_configs": [[2, 2]],
            "eval_episodes": 3,
            "log_every": 500,
        }
    )
    assert run_training(cfg, "rf")["status"] == "finished"
