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


def steps_until_done(ws: WebSocketTestSession) -> tuple[list[int], dict[str, Any]]:
    """Step numbers of policy 0 over all `batch` entries until `done`; also returns the done message."""
    steps: list[int] = []
    while True:
        m = ws.receive_json()
        if m["type"] == "done":
            return steps, m
        assert m["type"] == "frame" and m["batch"][-1] == m["frames"]
        steps += [b[0]["step"] for b in m["batch"]]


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
        assert len(f["frames"][0]["actions"]) == 2 and f["batch"] == [f["frames"]]
        ws.send_json({"type": "control", "action": "run_to_end"})
        steps, done = steps_until_done(ws)
        last = done["frames"][0]["step"]
        assert steps == list(range(2, last + 1))  # every intermediate frame was sent
        assert done["frames"][0]["done"] and set(done["summaries"][0]) >= {"success", "length", "path_length"}
        ws.send_json({"type": "control", "action": "restart"})
        again = ws.receive_json()
        assert again["type"] == "init" and again["layout"] == init["layout"]
        ws.send_json({"type": "control", "action": "reset"})
        assert ws.receive_json()["layout"] != init["layout"]
        ws.send_json({"type": "set", "speed": 300, "selected_agent": 1})
        ws.send_json({"type": "control", "action": "play"})
        steps, done = steps_until_done(ws)
        assert done["frames"][0]["done"] and steps == list(range(1, done["frames"][0]["step"] + 1))


def test_sim_model_scores_and_per_policy_set(client: TestClient) -> None:
    from marl_mtsp.config import NetConfig, TrainConfig
    from marl_mtsp.registry import models as reg

    tc = TrainConfig(name="tiny_ws", net=NetConfig(hidden=[16]))
    meta = reg.build_meta(tc)
    reg.save_model("tiny_ws", reg.net_from_meta(meta), meta, tc)
    pol = {"kind": "model", "name": "tiny_ws", "selection": "softmax", "temperature": 0.3}
    with client.websocket_connect("/ws/sim") as ws:
        ws.send_json({"type": "config", "config": cfg(policy=pol, compare_policy=pol)})
        init = ws.receive_json()
        for f in init["frames"]:  # Q-values are available before the first step
            assert f["scores"]["kind"] == "q" and len(f["scores"]["values"]) == 9 and f["actions"] == []
        ws.send_json({"type": "set", "index": 1, "selection": "argmax", "temperature": 0.7})
        ws.send_json({"type": "set", "index": 0, "epsilon": 0.2})
        ws.send_json({"type": "control", "action": "restart"})
        p0, p1 = ws.receive_json()["policies"]
        assert (p0["selection"], p0["temperature"], p0["epsilon"]) == ("softmax", 0.3, 0.2)
        assert (p1["selection"], p1["temperature"], p1["epsilon"]) == ("argmax", 0.7, 0.05)
        ws.send_json({"type": "control", "action": "step"})
        assert all(f["scores"] for f in ws.receive_json()["frames"])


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
        _steps, done = steps_until_done(ws)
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
