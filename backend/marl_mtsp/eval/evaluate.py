"""Batch evaluation on deterministic held-out layouts (CONTRACTS.md §5)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from functools import cache
from typing import Any

import numpy as np

from marl_mtsp.algos.policies import Policy, make_policy
from marl_mtsp.config import EnvConfig, PolicySpec, RewardConfig
from marl_mtsp.env import EpisodeStats, Layout, VecMtspEnv, seeded_layout

EVAL_SEED = 10_000


@dataclass
class EvalRow:
    policy: str
    n_agents: int
    n_targets: int
    episodes: int
    success_rate: float
    median_length: float
    mean_length: float
    mean_path_length: float
    optimality_gap: float
    collisions_mean: float
    reward_mean: float
    lengths: list[int] = field(default_factory=list)


def eval_layouts(
    n: int, m: int, episodes: int, seed: int = EVAL_SEED, env_cfg: EnvConfig | None = None
) -> list[Layout]:
    cfg = env_cfg or EnvConfig()
    return [seeded_layout(seed + 1000 * n + 100_000 * m + k, n, m, cfg) for k in range(episodes)]


@cache
def _planned(n: int, m: int, episodes: int, seed: int) -> tuple[float, ...]:
    """Reference path length per layout: the classical planner's executed total path (visit radius aware)."""
    from marl_mtsp.algos.policies import ClassicalPolicy

    cfg = EnvConfig()
    stats = run_episodes(ClassicalPolicy(seed), eval_layouts(n, m, episodes, seed, cfg), cfg)
    return tuple(s.path_length for s in stats)


def run_episodes(
    policy: Policy,
    layouts: list[Layout],
    env_cfg: EnvConfig,
    reward_cfg: RewardConfig | None = None,
    batch: int = 100,
    seed: int = 0,
) -> list[EpisodeStats]:
    out: list[EpisodeStats] = []
    for s in range(0, len(layouts), batch):
        chunk = layouts[s : s + batch]
        n = max(len(lay.agents) for lay in chunk)
        m = max(len(lay.targets) for lay in chunk)
        env = VecMtspEnv(len(chunk), n, m, env_cfg, reward_cfg, seed=seed + s, auto_reset=False)
        obs = env.reset(chunk)
        policy.reset(env)
        res: dict[int, EpisodeStats] = {}
        while env.active.any():
            acts, _ = policy.act(env, obs)
            obs, _r, _te, _tr, info = env.step(acts)
            for i, st in info.episodes:
                res[i] = st
        out += [res[i] for i in range(len(chunk))]
    return out


def policy_env_cfg(spec: PolicySpec, default: EnvConfig | None) -> EnvConfig:
    if spec.kind == "model":
        from marl_mtsp.registry.models import read_meta

        return EnvConfig.model_validate(read_meta(spec.name)["train_config"]["env"])
    return default or EnvConfig()


def row_from_stats(
    label: str, n: int, m: int, stats: list[EpisodeStats], planned: tuple[float, ...]
) -> EvalRow:
    lengths = [s.length for s in stats]
    gaps = [s.path_length / p - 1 if p > 0 else 0.0 for s, p in zip(stats, planned, strict=True) if s.success]
    return EvalRow(
        policy=label,
        n_agents=n,
        n_targets=m,
        episodes=len(stats),
        success_rate=float(np.mean([s.success for s in stats])),
        median_length=float(np.median(lengths)),
        mean_length=float(np.mean(lengths)),
        mean_path_length=float(np.mean([s.path_length for s in stats])),
        optimality_gap=float(np.mean(gaps)) if gaps else float("nan"),
        collisions_mean=float(np.mean([s.collisions for s in stats])),
        reward_mean=float(np.mean([s.total_reward for s in stats])),
        lengths=lengths,
    )


def spec_label(spec: PolicySpec) -> str:
    if spec.kind == "baseline":
        return spec.name
    sel = spec.selection if spec.selection != "softmax" else f"softmax T={spec.temperature:g}"
    if spec.selection == "epsilon":
        sel = f"eps={spec.epsilon:g}"
    return f"{spec.name} ({sel})"


def evaluate(
    specs: list[PolicySpec],
    grid: list[tuple[int, int]],
    episodes: int = 200,
    seed: int = EVAL_SEED,
    env_cfg: EnvConfig | None = None,
    policies: list[Policy] | None = None,
) -> list[EvalRow]:
    rows: list[EvalRow] = []
    for idx, spec in enumerate(specs):
        cfg = policy_env_cfg(spec, env_cfg)
        pol = policies[idx] if policies else make_policy(spec, cfg, seed=seed)
        for n, m in grid:
            pol.rng = np.random.default_rng(seed + 1000 * n + 100_000 * m)  # same numbers in every report
            stats = run_episodes(pol, eval_layouts(n, m, episodes, seed, cfg), cfg, seed=seed)
            rows.append(row_from_stats(spec_label(spec), n, m, stats, _planned(n, m, episodes, seed)))
    return rows


def rows_to_markdown(rows: list[EvalRow]) -> str:
    head = (
        "| policy | N | M | success | median len | mean len | path len | opt. gap | collisions | reward |\n"
        "|---|---|---|---|---|---|---|---|---|---|\n"
    )
    body = "".join(
        f"| {r.policy} | {r.n_agents} | {r.n_targets} | {r.success_rate:.1%} | {r.median_length:.0f} | "
        f"{r.mean_length:.1f} | {r.mean_path_length:.2f} | {r.optimality_gap:+.1%} | {r.collisions_mean:.2f} | "
        f"{r.reward_mean:.1f} |\n"
        for r in rows
    )
    return head + body


def report_dict(
    rows: list[EvalRow], episodes: int, seed: int, extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    from marl_mtsp.registry.models import now_iso

    return {
        "created_at": now_iso(),
        "episodes": episodes,
        "seed": seed,
        "rows": [asdict(r) for r in rows],
        **(extra or {}),
    }


def write_report(
    model: str,
    rows: list[EvalRow],
    episodes: int,
    seed: int,
    title: str = "",
    notes: str = "",
    extra: dict[str, Any] | None = None,
) -> None:
    from marl_mtsp.registry.models import model_dir

    d = model_dir(model)
    rep = report_dict(rows, episodes, seed, extra)
    (d / "eval_report.json").write_text(json.dumps(rep, indent=2, allow_nan=True))
    md = f"# Evaluation report: {title or model}\n\n{episodes} episodes per config (layout seed base {seed}).\n\n"
    md += rows_to_markdown(rows) + ("\n" + notes if notes else "")
    (d / "eval_report.md").write_text(md)
