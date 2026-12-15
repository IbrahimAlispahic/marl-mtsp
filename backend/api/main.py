"""FastAPI app: REST (CONTRACTS.md §7) + WebSockets (§8, §9).

Run from backend/: .venv/bin/uvicorn api.main:app --port 8000
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import zipfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import torch
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlmodel import Session, select

from api import jobs
from api.sim import Sim, SimConfig, sim_ws
from marl_mtsp import config as C
from marl_mtsp.algos.policies import BASELINES, ModelPolicy
from marl_mtsp.config import N_AGENTS_MAX, N_TARGETS_MAX, PolicySpec, TrainConfig, load_config
from marl_mtsp.registry import metrics
from marl_mtsp.registry import models as reg
from marl_mtsp.training import presets


class SafeJSON(JSONResponse):
    def render(self, content: Any) -> bytes:
        return json.dumps(jobs._clean(content), separators=(",", ":")).encode()


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    jobs.init_db()
    metrics.import_summaries()
    sched = jobs.Scheduler()
    sched.start()
    yield
    await asyncio.to_thread(sched.shutdown)


app = FastAPI(title="marl-mtsp", lifespan=lifespan, default_response_class=SafeJSON)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _job_or_404(job_id: int) -> jobs.Job:
    j = jobs.get_job(job_id)
    if j is None:
        raise HTTPException(404, f"job {job_id} not found")
    return j


def _model_or_404(name: str) -> None:
    try:
        ok = (reg.model_dir(name) / "meta.json").exists()
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    if not ok:
        raise HTTPException(404, f"model {name!r} not found")


DEMO = os.environ.get("MARL_MTSP_DEMO") == "1"  # public deployment: simulation + small evals only


def _no_demo(what: str) -> None:
    if DEMO:
        raise HTTPException(403, f"{what} is disabled in the public demo; run the app locally to use it")


def _not_shipped(name: str) -> None:
    """Training jobs overwrite models/<name>/; never let them clobber a shipped model."""
    try:
        shipped = reg.read_meta(name).get("shipped")
    except (FileNotFoundError, ValueError):
        shipped = False
    if shipped:
        raise HTTPException(409, f"model {name!r} is shipped; pick another config name")


# ---------------- config / models ----------------


@app.get("/api/health")
def health() -> dict[str, bool]:
    return {"ok": True, "demo": DEMO}


@app.get("/api/config/defaults")
def config_defaults() -> dict[str, Any]:
    return {"config": TrainConfig().model_dump(mode="json"), "schema": TrainConfig.model_json_schema()}


@app.get("/api/configs")
def configs() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for p in sorted(C.CONFIGS_DIR.glob("*.yaml")):
        try:
            out.append({"name": p.stem, "config": load_config(p).model_dump(mode="json")})
        except Exception as e:  # a broken YAML should be visible, not hide the others
            out.append({"name": p.stem, "config": None, "error": str(e)})
    return out


@app.get("/api/baselines")
def baselines() -> list[str]:
    return BASELINES


@app.get("/api/models")
def models() -> list[dict[str, Any]]:
    return reg.list_models()


@app.get("/api/models/{name}")
def model(name: str) -> dict[str, Any]:
    _model_or_404(name)
    m = reg.get_model(name)
    m["config"] = m.get("train_config")
    return m


@app.get("/api/models/{name}/download")
def model_download(name: str) -> Response:
    _model_or_404(name)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(reg.model_dir(name).rglob("*")):
            if f.is_file():
                z.write(f, f"{name}/{f.relative_to(reg.model_dir(name))}")
    return Response(
        buf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{name}.zip"'},
    )


@app.delete("/api/models/{name}")
def model_delete(name: str) -> dict[str, bool]:
    _no_demo("deleting models")
    _model_or_404(name)
    _not_shipped(name)
    reg.delete_model(name)
    return {"ok": True}


# ---------------- jobs ----------------


class TrainBody(BaseModel):
    config: TrainConfig


class EvalBody(BaseModel):
    policies: list[PolicySpec] = Field(min_length=1)
    grid: list[tuple[int, int]] = Field(min_length=1)
    episodes: int = Field(default=200, ge=1, le=5000)
    seed: int = 10_000
    name: str = ""  # additive: optional job label


class PreviewBody(BaseModel):
    n_agents: int = Field(default=4, ge=1, le=N_AGENTS_MAX)
    n_targets: int = Field(default=20, ge=1, le=N_TARGETS_MAX)
    seed: int | None = None


@app.get("/api/jobs")
def list_jobs() -> list[dict[str, Any]]:
    return [jobs.job_dict(j) for j in jobs.list_jobs()]


@app.post("/api/jobs/train")
def job_train(body: TrainBody) -> dict[str, Any]:
    _no_demo("training")
    _not_shipped(body.config.name)
    return jobs.job_dict(jobs.create_train(body.config))


def _check_eval(body: EvalBody) -> None:
    if DEMO and (body.episodes > 100 or len(body.grid) * len(body.policies) > 12):
        raise HTTPException(403, "public demo limit: at most 100 episodes and 12 policy x config cells")
    for n, m in body.grid:
        if not (1 <= n <= N_AGENTS_MAX and 1 <= m <= N_TARGETS_MAX):
            raise HTTPException(422, f"grid entry {n}x{m} out of range")
    for p in body.policies:
        if p.kind == "baseline" and p.name not in BASELINES:
            raise HTTPException(422, f"unknown baseline {p.name!r}")
        if p.kind == "model":
            _model_or_404(p.name)


@app.post("/api/jobs/eval")
def job_eval(body: EvalBody) -> dict[str, Any]:
    _check_eval(body)
    return jobs.job_dict(jobs.create_eval(body.model_dump(mode="json", exclude={"name"}), body.name))


@app.get("/api/jobs/{job_id}")
def job_get(job_id: int) -> dict[str, Any]:
    return jobs.job_dict(_job_or_404(job_id))


@app.post("/api/jobs/{job_id}/stop")
def job_stop(job_id: int) -> dict[str, Any]:
    _job_or_404(job_id)
    jobs.stop_job(job_id)
    return jobs.job_dict(_job_or_404(job_id))


@app.post("/api/jobs/{job_id}/relaunch")
def job_relaunch(job_id: int) -> dict[str, Any]:
    j = _job_or_404(job_id)
    if j.kind == "train":
        _no_demo("training")
        _not_shipped(j.name)
    return jobs.job_dict(jobs.relaunch(j))


@app.post("/api/jobs/{job_id}/preview")
def job_preview(job_id: int, body: PreviewBody) -> dict[str, Any]:
    j = _job_or_404(job_id)
    if j.kind != "train":
        raise HTTPException(400, "preview is only available for train jobs")
    cfg = TrainConfig.model_validate_json(j.config_json)
    d = reg.model_dir(cfg.name)
    ckpt = next((d / f for f in ("latest.pt", "model.pt") if (d / f).exists()), None)
    if ckpt is None:
        raise HTTPException(404, "no checkpoint yet")
    meta = reg.build_meta(cfg)
    net = reg.net_from_meta(meta)
    try:
        net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    except RuntimeError as e:  # checkpoint in models/<name>/ belongs to a different architecture
        raise HTTPException(409, f"checkpoint does not match the job config: {e}") from e
    net.eval()
    spec = PolicySpec(kind="model", name=cfg.name, selection="softmax", temperature=0.3)
    sim_cfg = SimConfig(
        n_agents=body.n_agents, n_targets=body.n_targets, seed=body.seed, layout_mode="random", policy=spec
    )
    return Sim(sim_cfg, [(ModelPolicy(net, meta, spec, body.seed), cfg.env)]).trajectory()


# ---------------- runs / episodes / presets ----------------


@app.get("/api/runs")
def runs() -> list[dict[str, Any]]:
    return metrics.list_runs()


@app.get("/api/runs/{name}/metrics")
def run_metrics(name: str, keys: str | None = None, since: int = -1) -> dict[str, list[list[float]]]:
    return metrics.get_metrics(name, keys.split(",") if keys else None, since_step=since)


@app.post("/api/episodes/run")
def episode_run(cfg: SimConfig) -> dict[str, Any]:
    for spec in (cfg.policy, cfg.compare_policy):
        if spec is not None and spec.kind == "model":
            _model_or_404(spec.name)
    try:
        return Sim(cfg).trajectory()
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


EVAL_EPISODES = {"quick": 50, "full": 200}


@app.get("/api/presets")
def preset_list() -> list[dict[str, Any]]:
    return presets.list_presets()


@app.post("/api/presets/{preset_id}")
def preset_run(
    preset_id: str, variant: str = Query("quick", pattern="^(quick|full)$")
) -> list[dict[str, Any]]:
    if DEMO and preset_id not in presets.EVAL_PRESETS:
        _no_demo("training presets")
    if DEMO:
        variant = "quick"
    if preset_id in presets.EVAL_PRESETS:
        title, _desc, specs, grid = presets.EVAL_PRESETS[preset_id]
        body = EvalBody(policies=specs, grid=grid, episodes=EVAL_EPISODES[variant])
        _check_eval(body)
        return [
            jobs.job_dict(
                jobs.create_eval(body.model_dump(mode="json", exclude={"name"}), f"{title} ({variant})")
            )
        ]
    if preset_id not in presets.PRESETS:
        raise HTTPException(404, f"unknown preset {preset_id!r}")
    cfgs = presets.preset_configs(preset_id, variant)
    for c in cfgs:
        _not_shipped(c.name)
    return [jobs.job_dict(jobs.create_train(c, c.name)) for c in cfgs]


# ---------------- websockets ----------------

app.add_api_websocket_route("/ws/sim", sim_ws)


@app.websocket("/ws/train/{job_id}")
async def train_ws(ws: WebSocket, job_id: int) -> None:
    await ws.accept()
    j = jobs.get_job(job_id)
    if j is None:
        await ws.send_json({"type": "error", "message": f"job {job_id} not found"})
        await ws.close()
        return
    last_id, last_job = 0, None
    try:
        while True:
            j = await asyncio.to_thread(jobs.get_job, job_id)
            assert j is not None
            jd = jobs._clean(jobs.job_dict(j))
            if jd != last_job:
                await ws.send_json({"type": "job", "job": jd})
                last_job = jd
            if j.run:
                data, last_id = await asyncio.to_thread(_new_metrics, j.run, last_id)
                if data:
                    await ws.send_json({"type": "metrics", "data": jobs._clean(data)})
            try:  # ~1 Hz tick that also notices client disconnects
                await asyncio.wait_for(ws.receive_text(), timeout=1.0)
            except TimeoutError:
                pass
    except WebSocketDisconnect:
        pass


def _new_metrics(run: str, since_id: int) -> tuple[dict[str, list[list[float]]], int]:
    out: dict[str, list[list[float]]] = {}
    with Session(metrics.engine()) as s:
        q = select(metrics.Metric).where(metrics.Metric.run == run, metrics.Metric.id > since_id)  # type: ignore[operator]
        for m in s.exec(q.order_by(metrics.Metric.id)):  # type: ignore[arg-type]
            out.setdefault(m.key, []).append([m.step, m.value])
            since_id = max(since_id, m.id or 0)
    return out, since_id


_dist = C.REPO_ROOT / "frontend" / "dist"
if _dist.is_dir():
    app.mount("/", StaticFiles(directory=_dist, html=True), name="frontend")
