"""Pydantic v2 config schema. Single source of truth (see CONTRACTS.md §3)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = Path(os.environ.get("MARL_MTSP_MODELS_DIR", REPO_ROOT / "models"))
RUNS_DIR = Path(os.environ.get("MARL_MTSP_RUNS_DIR", REPO_ROOT / "runs"))
CONFIGS_DIR = REPO_ROOT / "backend" / "configs"
DATA_DIR = REPO_ROOT / "data"

N_AGENTS_MAX = 10
N_TARGETS_MAX = 50


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EnvConfig(_Base):
    step_size: float = 0.01
    visit_radius: float = 0.05
    collision_radius: float = 0.03
    max_steps_base: int = 400
    max_steps_per_target: int = 40  # multiplied by ceil(M/N)
    max_steps_cap: int = 3000
    action_set: Literal[9, 4] = 9
    k_targets: int = 8
    k_agents: int = 4


class RewardConfig(_Base):
    step: float = -0.05
    visit: float = 20.0
    progress_mode: Literal["sign", "potential", "none"] = "sign"
    progress_closer: float = 0.2
    progress_away: float = -0.5
    progress_away_last: float = -5.0  # used when only one target remains
    potential_coef: float = 10.0  # c in c*(gamma*phi(s') - phi(s)), phi = -dist_to_assigned
    potential_gamma: float = 0.95
    boundary: float = -1.0
    collision: float = -1.0
    team_lambda: float = 0.0


class LayoutConfig(_Base):
    mode: Literal["random", "seeded"] = "random"
    seed: int = 0  # layout seed for mode == "seeded"


class CurriculumConfig(_Base):
    enabled: bool = True
    n_agents: tuple[int, int] = (1, 6)  # final inclusive range
    n_targets: tuple[int, int] = (1, 25)
    start_n_agents_max: int = 2
    start_n_targets_max: int = 5
    agents_increment: int = 1
    targets_increment: int = 5
    success_threshold: float = 0.9
    window: int = 200  # episodes in success-rate window
    min_episodes_per_level: int = 300


class DQNConfig(_Base):
    buffer_size: int = 1_000_000
    batch_size: int = 256
    lr: float = 1e-3
    lr_final: float | None = None  # cosine decay target, None = constant
    weight_decay: float = 1e-4
    gamma: float = 0.95
    tau: float = 0.005
    target_update: Literal["soft", "hard"] = "soft"
    hard_update_every: int = 1000  # gradient steps, when target_update == "hard"
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_fraction: float = 0.3
    learning_starts: int = 10_000  # transitions
    train_freq: int = 4  # vectorised env steps per gradient update round
    gradient_steps: int = 1
    double: bool = True
    dueling: bool = False
    prioritized: bool = False
    per_alpha: float = 0.6
    per_beta: float = 0.4
    grad_clip: float = 10.0
    loss: Literal["huber", "mse"] = "huber"


class ReinforceConfig(_Base):
    lr: float = 3e-4
    gamma: float = 0.95
    entropy_coef: float = 0.01
    grad_clip: float = 10.0


class NetConfig(_Base):
    arch: Literal["mlp", "attention"] = "mlp"
    hidden: list[int] = Field(default_factory=lambda: [256, 256])


class TrainConfig(_Base):
    name: str = "dqn_run"
    algo: Literal["dqn", "reinforce"] = "dqn"
    seed: int = 0
    num_envs: int = 32
    total_env_steps: int = 2_000_000  # agent transitions (sum over agents and envs)
    wall_time_s: float | None = None  # optional wall-clock budget
    torch_threads: int = 2
    warm_start: str | None = None  # model name in models/
    eval_every: int = 200_000  # agent transitions between validations
    eval_episodes: int = 50  # per validation config
    eval_configs: list[tuple[int, int]] = Field(default_factory=lambda: [(1, 5), (4, 20)])
    eval_selection: Literal["softmax", "argmax"] = "softmax"
    eval_temperature: float = 0.3
    log_every: int = 2_000  # agent transitions between scalar logs
    env: EnvConfig = Field(default_factory=EnvConfig)
    reward: RewardConfig = Field(default_factory=RewardConfig)
    layout: LayoutConfig = Field(default_factory=LayoutConfig)
    curriculum: CurriculumConfig = Field(default_factory=CurriculumConfig)
    net: NetConfig = Field(default_factory=NetConfig)
    dqn: DQNConfig = Field(default_factory=DQNConfig)
    reinforce: ReinforceConfig = Field(default_factory=ReinforceConfig)
    # fixed N/M (used when curriculum disabled)
    n_agents: int = 4
    n_targets: int = 20


def load_config(path: str | Path) -> TrainConfig:
    with open(path) as f:
        return TrainConfig.model_validate(yaml.safe_load(f) or {})


def dump_config(cfg: TrainConfig, path: str | Path) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(cfg.model_dump(mode="json"), f, sort_keys=False)


# ---- inference / simulation ----

Selection = Literal["softmax", "argmax", "epsilon"]


class PolicySpec(_Base):
    kind: Literal["model", "baseline"] = "model"
    name: str = "dqn_general"  # model name or one of: random, greedy, classical
    selection: Selection = "softmax"
    temperature: float = 0.3
    epsilon: float = 0.05
