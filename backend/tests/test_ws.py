"""WebSocket protocol tests: /ws/sim (CONTRACTS.md §8) and /ws/train (§9)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from starlette.testclient import WebSocketTestSession

from marl_mtsp import config as C

FRAME_KEYS = {
    "step",
    "max_steps",
    "positions",
    "velocities",
    "targets",
    "visited",
    "assignments",
    "cum_rewards",
    "path_lengths",
    "collisions",
    "n_visited",
    "collisions_step",
    "total_reward",
    "done",
    "success",
    "actions",
    "scores",
}


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setattr(C, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(C, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setenv("MARL_MTSP_DB", str(tmp_path / "app.sqlite"))
    monkeypatch.setenv("MARL_MTSP_MAX_JOBS", "0")
    from api.main import app

    with TestClient(app) as c:
        yield c


def cfg(**kw: Any) -> dict[str, Any]:
    return {
        "n_agents": 2,
        "n_targets": 5,
        "layout_mode": "random",
        "seed": 1,
        "policy": {"kind": "baseline", "name": "greedy"},
        "speed": 300,
        "selected_agent": 0,
        **kw,
    }


def recv_until(ws: WebSocketTestSession, kind: str) -> dict[str, Any]:
    for _ in range(10_000):
        m = ws.receive_json()
        if m["type"] == kind:
            return m
    raise AssertionError(kind)


def test_sim_protocol(client: TestClient) -> None:
    with client.websocket_connect("/ws/sim") as ws:
        ws.send_json({"type": "control", "action": "step"})
        assert ws.receive_json()["type"] == "error"  # no config yet
        ws.send_json({"type": "config", "config": cfg()})
        init = ws.receive_json()
        assert init["type"] == "init" and len(init["action_names"]) == 9 and len(init["frames"]) == 1
        assert len(init["layout"]["agents"]) == 2 and len(init["reference_routes"]) == 2
        ws.send_json({"type": "control", "action": "step"})
        f = ws.receive_json()
        assert f["type"] == "frame" and set(f["frames"][0]) == FRAME_KEYS and f["frames"][0]["step"] == 1
        assert len(f["frames"][0]["actions"]) == 2
        ws.send_json({"type": "control", "action": "run_to_end"})
        done = recv_until(ws, "done")
        assert done["frames"][0]["done"] and set(done["summaries"][0]) >= {"success", "length", "path_length"}
        ws.send_json({"type": "control", "action": "restart"})
        again = ws.receive_json()
        assert again["type"] == "init" and again["layout"] == init["layout"]
        ws.send_json({"type": "control", "action": "reset"})
        assert ws.receive_json()["layout"] != init["layout"]
        ws.send_json({"type": "set", "speed": 300, "selected_agent": 1})
        ws.send_json({"type": "control", "action": "play"})
        assert recv_until(ws, "done")["frames"][0]["done"]


def test_sim_compare_and_errors(client: TestClient) -> None:
    with client.websocket_connect("/ws/sim") as ws:
        ws.send_json(
            {"type": "config", "config": cfg(compare_policy={"kind": "baseline", "name": "classical"})}
        )
        init = ws.receive_json()
        assert len(init["frames"]) == 2 and len(init["policies"]) == 2
        assert init["frames"][0]["targets"] == init["frames"][1]["targets"]
        assert init["frames"][0]["positions"] == init["frames"][1]["positions"]
        ws.send_json({"type": "control", "action": "step"})
        assert len(ws.receive_json()["frames"]) == 2
        ws.send_json({"type": "control", "action": "run_to_end"})
        done = recv_until(ws, "done")
        assert len(done["summaries"]) == 2 and all(done["summaries"])

        for bad in (
            cfg(n_agents=11),
            cfg(n_targets=0),
            cfg(policy={"kind": "model", "name": "missing"}),
            cfg(layout_mode="manual"),
        ):
            ws.send_json({"type": "config", "config": bad})
            assert ws.receive_json()["type"] == "error"
        ws.send_text("not json")
        assert ws.receive_json()["type"] == "error"
        man = cfg(layout_mode="manual", layout={"agents": [[0.2, 0.2]], "targets": [[0.5, 0.5], [0.8, 0.8]]})
        ws.send_json({"type": "config", "config": man})
        init = ws.receive_json()
        assert init["layout"]["agents"] == [[pytest.approx(0.2), pytest.approx(0.2)]]


def test_train_ws(client: TestClient) -> None:
    j = client.post("/api/jobs/train", json={"config": {"name": "ws_job"}}).json()
    from marl_mtsp.registry import metrics

    metrics.log_metrics(j["run"], 100, {"loss": 1.0, "episode_reward": 2.0})
    with client.websocket_connect(f"/ws/train/{j['id']}") as ws:
        first = [ws.receive_json(), ws.receive_json()]
        assert {m["type"] for m in first} == {"job", "metrics"}
        data = next(m for m in first if m["type"] == "metrics")["data"]
        assert data == {"loss": [[100, 1.0]], "episode_reward": [[100, 2.0]]}
        metrics.log_metrics(j["run"], 200, {"loss": 0.5})
        assert recv_until(ws, "metrics")["data"] == {"loss": [[200, 0.5]]}
        client.post(f"/api/jobs/{j['id']}/stop")
        assert recv_until(ws, "job")["job"]["status"] == "stopped"
    with client.websocket_connect("/ws/train/9999") as ws:
        assert ws.receive_json()["type"] == "error"
