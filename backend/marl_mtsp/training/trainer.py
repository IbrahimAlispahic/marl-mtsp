"""Training loop for DQN and REINFORCE with parameter sharing (CONTRACTS.md §5)."""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from collections.abc import Callable
from datetime import datetime
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from marl_mtsp import config as C
from marl_mtsp.algos.dqn import DQNLearner, eps_greedy, epsilon_at
from marl_mtsp.algos.policies import ModelPolicy
from marl_mtsp.algos.reinforce import ReinforceLearner, discounted_returns
from marl_mtsp.algos.replay import ReplayBuffer
from marl_mtsp.config import PolicySpec, TrainConfig
from marl_mtsp.env import EpisodeStats, Layout, VecMtspEnv, max_steps_for, obs_dim, seeded_layout
from marl_mtsp.eval.evaluate import eval_layouts, run_episodes
from marl_mtsp.models.nets import build_net
from marl_mtsp.registry import metrics
from marl_mtsp.registry.models import build_meta, load_net, model_dir, save_model
from marl_mtsp.training.curriculum import Curriculum

VAL_SEED = 20_000  # validation layouts; final evaluation uses 10_000, training uses the trainer's RNG stream


class Logger:
    def __init__(self, run: str) -> None:
        self.run = run
        self.tb = SummaryWriter(str(C.RUNS_DIR / run))
        self.acc: dict[str, list[float]] = defaultdict(list)

    def episode(self, st: EpisodeStats) -> None:
        self.acc["episode_reward"].append(st.total_reward)
        self.acc["episode_length"].append(st.length)
        self.acc["success"].append(float(st.success))
        self.acc["collisions"].append(st.collisions)

    def scalar(self, key: str, value: float) -> None:
        self.acc[key].append(value)

    def flush(self, step: int, extra: dict[str, float]) -> dict[str, float]:
        vals = {k: float(np.mean(v)) for k, v in self.acc.items() if v} | extra
        for k, v in vals.items():
            self.tb.add_scalar(k, v, step)
        metrics.log_metrics(self.run, step, vals)
        self.acc.clear()
        return vals


class Ctx:
    """Shared state of one training run."""

    def __init__(self, cfg: TrainConfig, run: str, should_stop: Callable[[], bool] | None) -> None:
        self.cfg, self.run = cfg, run
        self.should_stop = should_stop or (lambda: False)
        self.t0 = time.time()
        self.steps = 0
        self.episodes = 0
        self.best_score = -np.inf
        self.best_at = 0
        self.stopped = False
        self.last_latest = 0.0
        self.meta = build_meta(cfg, run=run)
        self.log = Logger(run)
        self.rng = np.random.default_rng(cfg.seed)
        seeded = cfg.layout.mode == "seeded"
        fixed = (cfg.n_agents, cfg.n_targets) if (seeded or not cfg.curriculum.enabled) else None
        self.cur = Curriculum(cfg.curriculum, fixed)
        self.val_layouts = self._val_layouts()

    def _val_layouts(self) -> list[tuple[int, int, list[Layout]]]:
        cfg = self.cfg
        if cfg.layout.mode == "seeded":
            lay = seeded_layout(cfg.layout.seed, cfg.n_agents, cfg.n_targets, cfg.env)
            return [(cfg.n_agents, cfg.n_targets, [lay] * cfg.eval_episodes)]
        return [(n, m, eval_layouts(n, m, cfg.eval_episodes, VAL_SEED, cfg.env)) for n, m in cfg.eval_configs]

    @property
    def elapsed(self) -> float:
        return time.time() - self.t0

    @property
    def frac(self) -> float:
        f = self.steps / self.cfg.total_env_steps
        if self.cfg.wall_time_s:
            f = max(f, self.elapsed / self.cfg.wall_time_s)
        return min(f, 1.0)

    def done(self) -> bool:
        if self.should_stop():
            self.stopped = True
            return True
        return self.frac >= 1.0

    def episode(self, st: EpisodeStats) -> None:
        self.episodes += 1
        self.log.episode(st)
        self.cur.update(st.success)

    def flush(self, extra: dict[str, float]) -> None:
        lvl = self.cur.current
        self.log.flush(
            self.steps,
            extra
            | {
                "curriculum_level": self.cur.level,
                "n_agents_max": lvl[0],
                "n_targets_max": lvl[1],
                "curriculum_success": self.cur.success_rate,
                "wall_time_s": self.elapsed,
            },
        )

    def maybe_save_latest(self, net: nn.Module, force: bool = False) -> None:
        if force or time.time() - self.last_latest > 15:
            save_model(self.cfg.name, net, self.meta, filename="latest.pt")
            self.last_latest = time.time()

    def validate(self, net: nn.Module) -> float:
        cfg = self.cfg
        pol = ModelPolicy(
            net,
            self.meta,
            PolicySpec(selection=cfg.eval_selection, temperature=cfg.eval_temperature),
            seed=cfg.seed,
        )
        scores, vals = [], {}
        net.eval()
        for n, m, lays in self.val_layouts:
            stats = run_episodes(pol, lays, cfg.env, cfg.reward, seed=VAL_SEED)
            succ = float(np.mean([s.success for s in stats]))
            med = float(np.median([s.length for s in stats]))
            vals[f"val_success_{n}x{m}"], vals[f"val_length_{n}x{m}"] = succ, med
            scores.append(succ - med / max_steps_for(cfg.env, n, m))
        net.train()
        score = float(np.mean(scores))
        vals["val_score"] = score
        for k, v in vals.items():
            self.log.tb.add_scalar(k, v, self.steps)
        metrics.log_metrics(self.run, self.steps, vals)
        if score > self.best_score:
            self.best_score, self.best_at = score, self.steps
            self._save_model(net)
        return score

    def _save_model(self, net: nn.Module) -> None:
        self.meta.update(
            env_steps=self.steps,
            episodes=self.episodes,
            wall_time_s=round(self.elapsed, 1),
            best_val_score=self.best_score,
            best_at_env_steps=self.best_at,
        )
        save_model(self.cfg.name, net, self.meta, self.cfg)

    def finalize(self, net: nn.Module) -> None:
        d = model_dir(self.cfg.name)
        if not (d / "model.pt").exists() or self.best_score == -np.inf:
            self._save_model(net)  # no validation yet: ship the latest weights
        self.meta.update(
            env_steps=self.steps,
            episodes=self.episodes,
            wall_time_s=round(self.elapsed, 1),
            best_val_score=None if self.best_score == -np.inf else self.best_score,
            best_at_env_steps=self.best_at,
        )
        (d / "meta.json").write_text(json.dumps(self.meta, indent=2))
        self.maybe_save_latest(net, force=True)
        self.log.tb.close()


def _make_env(ctx: Ctx, auto_reset: bool) -> VecMtspEnv:
    cfg = ctx.cfg
    n_max, m_max = ctx.cur.max_n
    return VecMtspEnv(
        cfg.num_envs,
        n_max,
        m_max,
        cfg.env,
        cfg.reward,
        seed=cfg.seed,
        auto_reset=auto_reset,
        sampler=ctx.cur.sample,
        layout_seed=cfg.layout.seed if cfg.layout.mode == "seeded" else None,
    )


def _train_dqn(ctx: Ctx, net: nn.Module) -> None:
    cfg, c = ctx.cfg, ctx.cfg.dqn
    env = _make_env(ctx, auto_reset=True)
    learner = DQNLearner(net, c)
    buf = ReplayBuffer(
        c.buffer_size, env.obs_dim, seed=cfg.seed, prioritized=c.prioritized, alpha=c.per_alpha
    )
    obs = env.reset()
    vec_steps, next_log, next_eval = 0, cfg.log_every, cfg.eval_every
    lr = c.lr
    while not ctx.done():
        frac = ctx.frac
        eps = epsilon_at(c, frac)
        mask = env.agent_mask.copy()
        with torch.no_grad():
            q = net(torch.from_numpy(obs[mask])).numpy()
        acts = np.zeros(mask.shape, np.int64)
        acts[mask] = eps_greedy(q, eps, ctx.rng)
        nobs, r, term, trunc, info = env.step(acts)
        real = nobs
        if info.final_obs is not None:
            real = nobs.copy()
            done = term | trunc
            real[done] = info.final_obs[done]
        dflag = np.broadcast_to(term[:, None], mask.shape)[mask].astype(np.float32)
        buf.add(obs[mask], acts[mask], r[mask], real[mask], dflag)
        obs = nobs
        ctx.steps += int(mask.sum())
        vec_steps += 1
        for _i, st in info.episodes:
            ctx.episode(st)
        if buf.size >= c.learning_starts and vec_steps % c.train_freq == 0:
            lr = learner.set_progress(frac)
            beta = c.per_beta + (1 - c.per_beta) * frac
            for _ in range(c.gradient_steps):
                loss, mq = learner.update(buf, beta)
                ctx.log.scalar("loss", loss)
                ctx.log.scalar("mean_q", mq)
        if ctx.steps >= next_log:
            next_log += cfg.log_every
            ctx.flush({"epsilon": eps, "lr": lr})
            ctx.maybe_save_latest(net)
        if ctx.steps >= next_eval:
            next_eval += cfg.eval_every
            ctx.validate(net)


def _train_reinforce(ctx: Ctx, net: nn.Module) -> None:
    cfg = ctx.cfg
    env = _make_env(ctx, auto_reset=False)
    learner = ReinforceLearner(net, cfg.reinforce)
    next_log, next_eval = cfg.log_every, cfg.eval_every
    while not ctx.done():
        obs = env.reset()
        O, A, R, L = [], [], [], []
        while env.active.any():
            live = env.agent_mask & env.active[:, None]
            with torch.no_grad():
                p = torch.softmax(net(torch.from_numpy(obs)), dim=-1).numpy()
            u = ctx.rng.random(p.shape[:-1] + (1,))
            acts = np.minimum((p.cumsum(-1) < u).sum(-1), p.shape[-1] - 1)
            nobs, r, _te, _tr, info = env.step(acts)
            O.append(obs)
            A.append(acts)
            R.append(r)
            L.append(live)
            for _i, st in info.episodes:
                ctx.episode(st)
            obs = nobs
        Lm = np.stack(L)
        G = discounted_returns(np.stack(R), Lm, cfg.reinforce.gamma)
        loss, ent = learner.update(np.stack(O)[Lm], np.stack(A)[Lm].astype(np.int64), G[Lm])
        ctx.steps += int(Lm.sum())
        ctx.log.scalar("loss", loss)
        ctx.log.scalar("entropy", ent)
        if ctx.steps >= next_log:
            next_log = ctx.steps + cfg.log_every
            ctx.flush({"lr": cfg.reinforce.lr})
            ctx.maybe_save_latest(net)
        if ctx.steps >= next_eval:
            next_eval = ctx.steps + cfg.eval_every
            ctx.validate(net)


def run_training(
    cfg: TrainConfig, run_name: str | None = None, should_stop: Callable[[], bool] | None = None
) -> dict[str, Any]:
    meta_path = model_dir(cfg.name) / "meta.json"
    if (
        meta_path.exists()
        and json.loads(meta_path.read_text()).get("shipped")
        and os.environ.get("MARL_MTSP_OVERWRITE_SHIPPED") != "1"
    ):
        raise ValueError(
            f"models/{cfg.name} is a shipped model; pick another name (--set name=...) "
            "or set MARL_MTSP_OVERWRITE_SHIPPED=1 (done by `make train-default`)"
        )
    torch.set_num_threads(max(1, cfg.torch_threads))
    torch.manual_seed(cfg.seed)
    run = run_name or f"{cfg.name}_{datetime.now():%Y%m%d_%H%M%S}"
    ctx = Ctx(cfg, run, should_stop)
    algo = "dqn" if cfg.algo == "dqn" else "reinforce"
    net = build_net(
        cfg.net,
        obs_dim(cfg.env.k_targets, cfg.env.k_agents),
        cfg.env.action_set,
        cfg.dqn.dueling and algo == "dqn",
        cfg.env,
    )
    if cfg.warm_start:
        src, _ = load_net(cfg.warm_start)
        net.load_state_dict(src.state_dict())
    metrics.delete_run(run)  # a re-run with the same name starts a fresh curve
    metrics.upsert_run(run, algo=algo, config=cfg.model_dump(mode="json"), status="running")
    status = "failed"
    try:
        (_train_dqn if algo == "dqn" else _train_reinforce)(ctx, net)
        if not ctx.stopped:
            ctx.validate(net)
        status = "stopped" if ctx.stopped else "finished"
    finally:
        ctx.finalize(net)
        metrics.upsert_run(run, status=status)
        metrics.write_summary(run, algo, cfg.model_dump(mode="json"))
    return {
        "model": cfg.name,
        "run": run,
        "env_steps": ctx.steps,
        "wall_time_s": ctx.elapsed,
        "best_val_score": None if ctx.best_score == -np.inf else ctx.best_score,
        "status": status,
    }
