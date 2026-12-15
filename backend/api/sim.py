"""Episode simulation for /ws/sim, /api/episodes/run and job previews (CONTRACTS.md §7, §8)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
from typing import Annotated, Any, Literal

import numpy as np
from fastapi import WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ConfigDict, Field, model_validator

from marl_mtsp.algos.policies import ModelPolicy, Policy, classical_routes, make_policy
from marl_mtsp.config import N_AGENTS_MAX, N_TARGETS_MAX, EnvConfig, PolicySpec, RewardConfig, Selection
from marl_mtsp.env import Layout, VecMtspEnv, action_names, sample_layout, seeded_layout
from marl_mtsp.eval.evaluate import policy_env_cfg

Coord = Annotated[float, Field(ge=0.0, le=1.0)]
Point = tuple[Coord, Coord]


class LayoutIn(BaseModel):
    agents: list[Point] = Field(min_length=1, max_length=N_AGENTS_MAX)
    targets: list[Point] = Field(min_length=1, max_length=N_TARGETS_MAX)


class SimConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n_agents: int = Field(default=4, ge=1, le=N_AGENTS_MAX)
    n_targets: int = Field(default=20, ge=1, le=N_TARGETS_MAX)
    layout_mode: Literal["random", "seeded", "manual"] = "random"
    seed: int | None = None
    layout: LayoutIn | None = None
    policy: PolicySpec = Field(default_factory=PolicySpec)
    compare_policy: PolicySpec | None = None
    speed: float = Field(default=30.0, ge=1, le=300)
    selected_agent: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _manual(self) -> SimConfig:
        if self.layout_mode == "manual":
            if self.layout is None:
                raise ValueError("layout_mode 'manual' requires a layout")
            self.n_agents, self.n_targets = len(self.layout.agents), len(self.layout.targets)
        return self


class SetMsg(BaseModel):
    model_config = ConfigDict(extra="ignore")
    speed: float | None = Field(default=None, ge=1, le=300)
    selected_agent: int | None = Field(default=None, ge=0)
    selection: Selection | None = None
    temperature: float | None = Field(default=None, gt=0)
    epsilon: float | None = Field(default=None, ge=0, le=1)
    index: int = Field(default=0, ge=0, le=1)  # additive: policy (0, or compare = 1) to apply selection to


def _reward_cfg(spec: PolicySpec) -> RewardConfig:
    if spec.kind != "model":
        return RewardConfig()
    from marl_mtsp.registry.models import read_meta

    return RewardConfig.model_validate(read_meta(spec.name)["train_config"]["reward"])


class Sim:
    """One or two B=1 envs stepped in lockstep on the same layout."""

    def __init__(self, cfg: SimConfig, prebuilt: list[tuple[Policy, EnvConfig]] | None = None) -> None:
        self.cfg = cfg
        self.specs = [cfg.policy] + ([cfg.compare_policy] if cfg.compare_policy else [])
        if prebuilt is None:
            prebuilt = []
            for spec in self.specs:
                ecfg = policy_env_cfg(spec, None)
                prebuilt.append((make_policy(spec, ecfg, seed=cfg.seed), ecfg))
            rcfgs = [_reward_cfg(s) for s in self.specs]
        else:
            rcfgs = [RewardConfig()] * len(prebuilt)
        self.policies = [p for p, _ in prebuilt]
        self.env_cfg = prebuilt[0][1]
        n, m = cfg.n_agents, cfg.n_targets
        self.envs = [
            VecMtspEnv(1, n, m, e, r, seed=cfg.seed, auto_reset=False)
            for (_, e), r in zip(prebuilt, rcfgs, strict=True)
        ]
        self.rng = np.random.default_rng(cfg.seed)
        self.new_layout()

    def new_layout(self) -> None:
        c = self.cfg
        if c.layout_mode == "manual":
            assert c.layout is not None
            lay = c.layout
            self.layout = Layout(np.asarray(lay.agents, np.float32), np.asarray(lay.targets, np.float32))
        elif c.layout_mode == "seeded":
            self.layout = seeded_layout(c.seed or 0, c.n_agents, c.n_targets, self.env_cfg)
        else:
            self.layout = sample_layout(self.rng, c.n_agents, c.n_targets, self.env_cfg)
        self.restart()

    def restart(self) -> None:
        self.obs = []
        self.summaries: list[dict[str, Any] | None] = [None] * len(self.envs)
        for pol, env in zip(self.policies, self.envs, strict=True):
            self.obs.append(env.reset([self.layout]))
            pol.reset(env)
        self.frames = []
        for k, (pol, env) in enumerate(zip(self.policies, self.envs, strict=True)):
            # scores the policy sees at step 0, so the UI can show Q-values/probs before the first step
            scores = pol.act(env, self.obs[k])[1] if pol.score_kind else None
            self.frames.append(self._frame(k, None, scores, 0))

    @property
    def done(self) -> bool:
        return not any(env.active[0] for env in self.envs)

    def set_spec(self, index: int, **update: Any) -> None:
        if index >= len(self.specs) or not update:
            return
        self.specs[index] = self.specs[index].model_copy(update=update)
        pol = self.policies[index]
        if isinstance(pol, ModelPolicy):
            pol.spec = self.specs[index]

    def step(self) -> list[dict[str, Any]]:
        for k, (pol, env) in enumerate(zip(self.policies, self.envs, strict=True)):
            if not env.active[0]:
                continue
            acts, scores = pol.act(env, self.obs[k])
            self.obs[k], _r, _te, _tr, info = env.step(acts)
            for _i, st in info.episodes:
                self.summaries[k] = {
                    "success": st.success,
                    "length": st.length,
                    "total_reward": st.total_reward,
                    "collisions": st.collisions,
                    "path_length": st.path_length,
                }
            coll = int(info.collisions_step[0]) if info.collisions_step is not None else 0
            self.frames[k] = self._frame(k, acts, scores, coll)
        return list(self.frames)

    def _frame(self, k: int, acts: np.ndarray | None, scores: np.ndarray | None, coll: int) -> dict[str, Any]:
        env, pol = self.envs[k], self.policies[k]
        n = int(env.n[0])
        f = env.frame(0)
        f.update(
            collisions_step=coll,
            total_reward=float(env.cum_reward[0, :n].sum()),
            done=not env.active[0],
            success=bool(env.visited[0].all()),
            actions=[] if acts is None else acts[0, :n].tolist(),
            scores=None,
        )
        if scores is not None and pol.score_kind:
            a = min(self.cfg.selected_agent, n - 1)
            f["scores"] = {"agent": a, "kind": pol.score_kind, "values": scores[0, a].tolist()}
        return f

    def init_msg(self) -> dict[str, Any]:
        return {
            "type": "init",
            "layout": self.layout.to_json(),
            "reference_routes": self.reference_routes(),
            "action_names": action_names(self.policies[0].action_set),
            "policies": [s.model_dump() for s in self.specs],
            "frames": self.frames,
        }

    def reference_routes(self) -> list[list[list[float]]]:
        return classical_routes(self.layout, self.env_cfg)

    def steps(self, k: int) -> list[list[dict[str, Any]]]:
        """Up to k steps (stops when done). Returns the frames after each step, oldest first."""
        out: list[list[dict[str, Any]]] = []
        while len(out) < k and not self.done:
            out.append(self.step())
        return out

    def done_msg(self) -> dict[str, Any]:
        return {"type": "done", "frames": self.frames, "summaries": self.summaries}

    def trajectory(self) -> dict[str, Any]:
        """Run to the end; keeps frames of policy 0 only (a compare policy is stepped but not recorded)."""
        frames = [self.frames[0]]
        while self.envs[0].active[0]:
            frames.append(self.step()[0])
        return {
            "config": self.cfg.model_dump(),
            "layout": self.layout.to_json(),
            "frames": frames,
            "reference_routes": self.reference_routes(),
        }


MAX_MSGS_PER_S = 60
RUN_TO_END_CHUNK = 200  # steps per frame message during run_to_end


def frame_msg(batch: list[list[dict[str, Any]]]) -> dict[str, Any]:
    """`frames` = latest per-policy frames (contract); `batch` = every step since the previous message."""
    return {"type": "frame", "frames": batch[-1], "batch": batch}


async def sim_ws(ws: WebSocket) -> None:
    await ws.accept()
    sim: Sim | None = None
    play: asyncio.Task[None] | None = None

    async def stop_play() -> None:
        nonlocal play
        if play is not None:
            play.cancel()
            try:
                await play
            except asyncio.CancelledError:
                pass
            play = None

    async def play_loop() -> None:
        try:
            await _play()
        except WebSocketDisconnect:
            pass
        except Exception as e:
            with contextlib.suppress(Exception):  # socket may already be closed
                await ws.send_json({"type": "error", "message": f"{type(e).__name__}: {e}"})

    async def _play() -> None:
        assert sim is not None
        loop = asyncio.get_running_loop()
        nxt = loop.time()
        while not sim.done:
            speed = sim.cfg.speed
            k = max(1, math.ceil(speed / MAX_MSGS_PER_S))
            await ws.send_json(frame_msg(sim.steps(k)))
            nxt += k / speed
            await asyncio.sleep(max(0.0, nxt - loop.time()))
            nxt = max(nxt, loop.time() - 0.5)  # don't burst to catch up after a stall
        await ws.send_json(sim.done_msg())

    try:
        while True:
            raw = await ws.receive_text()
            try:
                msg = json.loads(raw)
                if not isinstance(msg, dict):
                    raise ValueError("message must be a JSON object")
                t = msg.get("type")
                if t == "config":
                    await stop_play()
                    sim = None
                    cfg = SimConfig.model_validate(msg.get("config") or {})
                    sim = await asyncio.to_thread(Sim, cfg)
                    await ws.send_json(sim.init_msg())
                    continue
                if sim is None:
                    raise ValueError("send a config message first")
                if t == "control":
                    action = msg.get("action")
                    if action == "play":
                        if play is None or play.done():
                            play = asyncio.create_task(play_loop())
                    elif action == "pause":
                        await stop_play()
                    elif action == "step":
                        await stop_play()
                        if sim.done:
                            await ws.send_json(sim.done_msg())
                        else:
                            await ws.send_json(frame_msg([sim.step()]))
                            if sim.done:
                                await ws.send_json(sim.done_msg())
                    elif action in ("reset", "restart"):
                        await stop_play()
                        sim.new_layout() if action == "reset" else sim.restart()
                        await ws.send_json(sim.init_msg())
                    elif action == "run_to_end":
                        await stop_play()
                        while not sim.done:
                            batch = await asyncio.to_thread(sim.steps, RUN_TO_END_CHUNK)
                            await ws.send_json(frame_msg(batch))
                        await ws.send_json(sim.done_msg())
                    else:
                        raise ValueError(f"unknown control action {action!r}")
                elif t == "set":
                    s = SetMsg.model_validate(msg)
                    if s.speed is not None:
                        sim.cfg.speed = s.speed
                    if s.selected_agent is not None:
                        sim.cfg.selected_agent = s.selected_agent
                    sim.set_spec(
                        s.index,
                        **s.model_dump(include={"selection", "temperature", "epsilon"}, exclude_none=True),
                    )
                    sim.cfg.policy = sim.specs[0]
                    if len(sim.specs) > 1:
                        sim.cfg.compare_policy = sim.specs[1]
                else:
                    raise ValueError(f"unknown message type {t!r}")
            except WebSocketDisconnect:
                raise
            except Exception as e:  # bad input must not kill the session
                await ws.send_json({"type": "error", "message": f"{type(e).__name__}: {e}"})
    except WebSocketDisconnect:
        pass
    finally:
        if play is not None:
            play.cancel()
