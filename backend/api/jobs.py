"""Persistent job queue: train/eval jobs run in spawned child processes (CONTRACTS.md §7)."""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import platform
import threading
import traceback
from dataclasses import asdict
from datetime import UTC, datetime
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from multiprocessing.synchronize import Event
from typing import Any

from sqlalchemy import func
from sqlmodel import Field, Session, SQLModel, select

from marl_mtsp.config import TrainConfig
from marl_mtsp.registry import metrics
from marl_mtsp.registry.metrics import Metric

TERMINAL = ("finished", "stopped", "failed")


class Job(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    kind: str  # train | eval
    status: str = "queued"
    name: str = ""
    config_json: str = "{}"
    seed: int = 0
    created_at: str = ""
    started_at: str | None = None
    finished_at: str | None = None
    run: str | None = None
    model: str | None = None
    result_json: str | None = None
    error: str | None = None
    versions_json: str = "{}"


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def versions() -> dict[str, str]:
    import numpy
    import torch

    return {"python": platform.python_version(), "torch": torch.__version__, "numpy": numpy.__version__}


def init_db() -> None:
    SQLModel.metadata.create_all(metrics.engine())
    with Session(metrics.engine()) as s:
        for j in s.exec(select(Job).where(Job.status == "running")):
            j.status, j.error, j.finished_at = "failed", "server stopped while the job was running", now()
            s.add(j)
        s.commit()


def _clean(o: Any) -> Any:
    """NaN/inf -> None so results are valid JSON for browsers."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_clean(v) for v in o]
    return o


# ---------------- serialization / progress ----------------


def _latest_step(run: str) -> int:
    with Session(metrics.engine()) as s:
        return int(s.exec(select(func.max(Metric.step)).where(Metric.run == run)).one() or 0)


def job_dict(j: Job) -> dict[str, Any]:
    cfg = json.loads(j.config_json)
    progress, eta = (1.0 if j.status == "finished" else 0.0), None
    if j.status == "stopped" and j.kind == "train" and j.run:
        progress = min(_latest_step(j.run) / max(1, int(cfg.get("total_env_steps", 1))), 1.0)
    if j.status == "running" and j.kind == "train" and j.run and j.started_at:
        elapsed = (datetime.now(UTC) - datetime.fromisoformat(j.started_at)).total_seconds()
        progress = _latest_step(j.run) / max(1, int(cfg.get("total_env_steps", 1)))
        if cfg.get("wall_time_s"):
            progress = max(progress, elapsed / float(cfg["wall_time_s"]))
        progress = min(progress, 1.0)
        eta = elapsed * (1 - progress) / progress if progress > 0 else None
    return {
        "id": j.id,
        "kind": j.kind,
        "status": j.status,
        "name": j.name,
        "config": cfg,
        "seed": j.seed,
        "created_at": j.created_at,
        "started_at": j.started_at,
        "finished_at": j.finished_at,
        "progress": progress,
        "eta_s": eta,
        "run": j.run,
        "model": j.model,
        "result": json.loads(j.result_json) if j.result_json else None,
        "error": j.error,
        "versions": json.loads(j.versions_json),
    }


def get_job(job_id: int) -> Job | None:
    with Session(metrics.engine()) as s:
        return s.get(Job, job_id)


def list_jobs() -> list[Job]:
    with Session(metrics.engine()) as s:
        return list(s.exec(select(Job).order_by(Job.id.desc())))  # type: ignore[union-attr]


def _save(j: Job) -> Job:
    with Session(metrics.engine()) as s:
        s.add(j)
        s.commit()
        s.refresh(j)
        return j


def _unique_run(base: str) -> str:
    with Session(metrics.engine()) as s:
        taken = set(s.exec(select(Job.run).where(Job.run.startswith(base)))) | {  # type: ignore[union-attr]
            r.name for r in s.exec(select(metrics.Run).where(metrics.Run.name.startswith(base)))
        }
    run, i = base, 2
    while run in taken:
        run, i = f"{base}_{i}", i + 1
    return run


def create_train(cfg: TrainConfig, run: str | None = None) -> Job:
    run = _unique_run(run or f"{cfg.name}_{datetime.now(UTC):%Y%m%d-%H%M%S}")
    return _save(
        Job(
            kind="train",
            name=cfg.name,
            config_json=json.dumps(cfg.model_dump(mode="json")),
            seed=cfg.seed,
            created_at=now(),
            run=run,
            model=cfg.name,
            versions_json=json.dumps(versions()),
        )
    )


def create_eval(body: dict[str, Any], name: str = "") -> Job:
    """body = {policies: [PolicySpec json], grid: [[N, M]], episodes, seed}"""
    label = name or "eval: " + ", ".join(p["name"] for p in body["policies"])
    return _save(
        Job(
            kind="eval",
            name=label,
            config_json=json.dumps(body),
            seed=int(body["seed"]),
            created_at=now(),
            versions_json=json.dumps(versions()),
        )
    )


def relaunch(j: Job) -> Job:
    cfg = json.loads(j.config_json)
    if j.kind == "train":
        return create_train(TrainConfig.model_validate(cfg))
    return create_eval(cfg, j.name)


# ---------------- child process ----------------


def _child(kind: str, cfg: dict[str, Any], run: str | None, conn: Connection, stop: Event) -> None:
    try:
        if kind == "train":
            from marl_mtsp.training.trainer import run_training

            res: Any = run_training(TrainConfig.model_validate(cfg), run, stop.is_set)
        else:
            import torch

            from marl_mtsp.config import PolicySpec
            from marl_mtsp.eval.evaluate import evaluate

            torch.set_num_threads(2)
            specs = [PolicySpec.model_validate(p) for p in cfg["policies"]]
            grid = [(int(n), int(m)) for n, m in cfg["grid"]]
            rows = evaluate(specs, grid, int(cfg["episodes"]), int(cfg["seed"]))
            res = {"rows": [asdict(r) for r in rows]}
        conn.send(("ok", _clean(res)))
    except BaseException:
        conn.send(("error", traceback.format_exc(limit=8)))


# ---------------- scheduler ----------------

_ctx = mp.get_context("spawn")
_procs: dict[int, tuple[BaseProcess, Connection, Event]] = {}
_lock = threading.Lock()


def max_jobs() -> int:
    return int(os.environ.get("MARL_MTSP_MAX_JOBS", "2"))


def _finish(job_id: int, status: str, result: Any = None, error: str | None = None) -> None:
    j = get_job(job_id)
    if j is None:
        return
    j.status, j.finished_at, j.error = status, now(), error
    if result is not None:
        j.result_json = json.dumps(result)
    _save(j)
    if j.kind == "train" and j.run:  # trainer crashed/killed: don't leave its run marked running
        with Session(metrics.engine()) as s:
            r = s.get(metrics.Run, j.run)
            if r is not None and r.status == "running":
                r.status, r.updated_at = status, now()
                s.add(r)
                s.commit()


def tick(start_new: bool = True) -> None:
    """Reap finished children, start queued jobs. Called periodically by the scheduler thread."""
    with _lock:
        for jid, (p, conn, stop) in list(_procs.items()):
            alive = p.is_alive()
            msg = conn.recv() if conn.poll() else None
            if msg is None and alive:
                continue
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
            del _procs[jid]
            if msg is None:
                status, res, err = (
                    ("stopped", None, None)
                    if stop.is_set()
                    else ("failed", None, f"process exited with code {p.exitcode}")
                )
            elif msg[0] == "ok":
                status, res, err = ("stopped" if stop.is_set() else "finished"), msg[1], None
            else:
                status, res, err = "failed", None, msg[1]
            _finish(jid, status, res, err)

        free = max_jobs() - len(_procs)
        if free <= 0 or not start_new:
            return
        with Session(metrics.engine()) as s:
            queued = list(s.exec(select(Job).where(Job.status == "queued").order_by(Job.id).limit(free)))  # type: ignore[arg-type]
        for j in queued:
            assert j.id is not None
            recv, send = _ctx.Pipe(duplex=False)
            stop = _ctx.Event()
            p = _ctx.Process(
                target=_child,
                args=(j.kind, json.loads(j.config_json), j.run, send, stop),
                name=f"job-{j.id}",
                daemon=False,
            )
            p.start()
            send.close()
            _procs[j.id] = (p, recv, stop)
            j.status, j.started_at = "running", now()
            _save(j)


def stop_job(job_id: int) -> None:
    with _lock:
        j = get_job(job_id)
        if j is None or j.status in TERMINAL:
            return
        if j.id in _procs:
            p, _conn, stop = _procs[job_id]
            stop.set()
            if j.kind == "eval":  # evaluation has no checkpoint to save
                p.terminate()
            return
    _finish(job_id, "stopped")


class Scheduler:
    def __init__(self, interval: float = 0.5) -> None:
        self.interval = interval
        self._quit = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="job-scheduler", daemon=True)

    def _loop(self) -> None:
        while not self._quit.wait(self.interval):
            try:
                tick()
            except Exception:
                traceback.print_exc()

    def start(self) -> None:
        self._thread.start()

    def shutdown(self, grace_s: float = 15.0) -> None:
        """Ask running jobs to stop (trainers save a checkpoint), then reap them."""
        self._quit.set()
        self._thread.join()
        with _lock:
            for _p, _c, stop in _procs.values():
                stop.set()
            for p, _c, _s in _procs.values():
                p.join(timeout=grace_s)
                if p.is_alive():
                    p.terminate()
        tick(start_new=False)
