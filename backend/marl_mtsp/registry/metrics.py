"""SQLite metrics + run registry (CONTRACTS.md §6). Safe for one writer process per run (WAL mode)."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Any

from sqlalchemy import event
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError
from sqlmodel import Field, Session, SQLModel, create_engine, select

from marl_mtsp import config as C


class Run(SQLModel, table=True):
    name: str = Field(primary_key=True)
    algo: str = ""
    config_json: str = "{}"
    status: str = "running"
    shipped: bool = False
    created_at: str = ""
    updated_at: str = ""


class Metric(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    run: str = Field(index=True)
    step: int
    key: str = Field(index=True)
    value: float


def db_path() -> Path:
    return Path(os.environ.get("MARL_MTSP_DB", C.DATA_DIR / "app.sqlite"))


@cache
def _engine(path: str) -> Engine:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    eng = create_engine(f"sqlite:///{path}", connect_args={"check_same_thread": False, "timeout": 30})

    @event.listens_for(eng, "connect")
    def _pragma(conn: Any, _rec: Any) -> None:
        cur = conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA synchronous=NORMAL")
        cur.close()

    try:
        SQLModel.metadata.create_all(eng)
    except OperationalError as e:  # another process created the tables between check and CREATE
        if "already exists" not in str(e):
            raise
        SQLModel.metadata.create_all(eng)
    return eng


def engine() -> Engine:
    return _engine(str(db_path()))


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def upsert_run(name: str, **fields: Any) -> None:
    with Session(engine()) as s:
        run = s.get(Run, name)
        if run is None:
            run = Run(name=name, created_at=_now())
        for k, v in fields.items():
            if k == "config":
                k, v = "config_json", json.dumps(v)
            setattr(run, k, v)
        run.updated_at = _now()
        s.add(run)
        s.commit()


def log_metrics(run: str, step: int, values: dict[str, float]) -> None:
    with Session(engine()) as s:
        for k, v in values.items():
            s.add(Metric(run=run, step=int(step), key=k, value=float(v)))
        s.commit()


def get_metrics(
    run: str, keys: list[str] | None = None, since_step: int = -1, since_id: int = 0
) -> dict[str, list[list[float]]]:
    with Session(engine()) as s:
        q = select(Metric).where(Metric.run == run, Metric.step > since_step, Metric.id > since_id)  # type: ignore[operator]
        if keys:
            q = q.where(Metric.key.in_(keys))  # type: ignore[attr-defined]
        out: dict[str, list[list[float]]] = {}
        for m in s.exec(q.order_by(Metric.id)):  # type: ignore[arg-type]
            out.setdefault(m.key, []).append([m.step, m.value])
        return out


def max_metric_id(run: str) -> int:
    with Session(engine()) as s:
        q = select(Metric.id).where(Metric.run == run).order_by(Metric.id.desc()).limit(1)  # type: ignore[union-attr]
        r = s.exec(q).first()
        return int(r or 0)


def list_runs() -> list[dict[str, Any]]:
    with Session(engine()) as s:
        out = []
        for r in s.exec(select(Run).order_by(Run.created_at)):
            d = r.model_dump()
            d["config"] = json.loads(d.pop("config_json") or "{}")
            out.append(d)
        return out


def delete_run(name: str) -> None:
    with Session(engine()) as s:
        for m in s.exec(select(Metric).where(Metric.run == name)):
            s.delete(m)
        r = s.get(Run, name)
        if r:
            s.delete(r)
        s.commit()


def downsample(series: list[list[float]], n: int = 2000) -> list[list[float]]:
    if len(series) <= n:
        return series
    stride = len(series) / n
    return [series[int(i * stride)] for i in range(n)] + [series[-1]]


def write_summary(run: str, algo: str, cfg: dict[str, Any], shipped: bool = False) -> Path:
    data = {k: downsample(v) for k, v in get_metrics(run).items()}
    d = C.RUNS_DIR / run
    d.mkdir(parents=True, exist_ok=True)
    p = d / "summary.json"
    p.write_text(json.dumps({"run": run, "algo": algo, "config": cfg, "shipped": shipped, "metrics": data}))
    return p


def import_summaries() -> int:
    """Load runs/*/summary.json into the DB for runs that are not there yet. Returns count imported."""
    n = 0
    if not C.RUNS_DIR.exists():
        return 0
    with Session(engine()) as s:
        known = {r.name for r in s.exec(select(Run))}
    for p in sorted(C.RUNS_DIR.glob("*/summary.json")):
        data = json.loads(p.read_text())
        if data["run"] in known:
            continue
        upsert_run(
            data["run"],
            algo=data.get("algo", ""),
            config=data.get("config", {}),
            status="finished",
            shipped=bool(data.get("shipped", False)),
        )
        with Session(engine()) as s:
            for k, pts in data["metrics"].items():
                for step, v in pts:
                    s.add(Metric(run=data["run"], step=int(step), key=k, value=float(v)))
            s.commit()
        n += 1
    return n
