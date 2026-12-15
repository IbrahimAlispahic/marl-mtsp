"""REST API + job worker tests (temp DB / models / runs dirs; child processes inherit them via env)."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from marl_mtsp import config as C
from marl_mtsp.config import NetConfig, TrainConfig
from marl_mtsp.registry import models as reg

TINY = "tiny_test_model"


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    for env, attr, sub in (
        ("MARL_MTSP_MODELS_DIR", "MODELS_DIR", "models"),
        ("MARL_MTSP_RUNS_DIR", "RUNS_DIR", "runs"),
    ):
        monkeypatch.setenv(env, str(tmp_path / sub))
        monkeypatch.setattr(C, attr, tmp_path / sub)
    monkeypatch.setenv("MARL_MTSP_DB", str(tmp_path / "app.sqlite"))
    from api.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture
def tiny_model(client: TestClient) -> str:
    cfg = TrainConfig(name=TINY, net=NetConfig(hidden=[16]))
    meta = reg.build_meta(cfg)
    reg.save_model(TINY, reg.net_from_meta(meta), meta, cfg)
    return TINY


def wait_job(c: TestClient, jid: int, timeout: float = 120) -> dict[str, Any]:
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = c.get(f"/api/jobs/{jid}").json()
        if j["status"] in ("finished", "stopped", "failed"):
            return j
        time.sleep(0.3)
    raise AssertionError(f"job {jid} did not finish: {j}")


def test_basic_endpoints(client: TestClient) -> None:
    assert client.get("/api/health").json()["ok"] is True
    d = client.get("/api/config/defaults").json()
    assert d["config"]["algo"] == "dqn" and "properties" in d["schema"]
    assert client.get("/api/baselines").json() == ["random", "greedy", "classical"]
    assert isinstance(client.get("/api/configs").json(), list)
    assert client.get("/api/models").json() == []
    assert client.get("/api/runs").json() == []
    assert client.get("/api/jobs").json() == []
    assert client.get("/api/jobs/999").status_code == 404
    assert client.get("/api/models/nope").status_code == 404


def test_models(client: TestClient, tiny_model: str) -> None:
    ms = client.get("/api/models").json()
    assert [m["name"] for m in ms] == [tiny_model] and ms[0]["has_eval_report"] is False
    m = client.get(f"/api/models/{tiny_model}").json()
    assert m["eval_report"] is None and m["config"]["name"] == tiny_model
    r = client.get(f"/api/models/{tiny_model}/download")
    assert r.status_code == 200 and r.content[:2] == b"PK"
    assert client.delete(f"/api/models/{tiny_model}").json() == {"ok": True}
    assert client.get("/api/models").json() == []


def test_episode_run(client: TestClient, tiny_model: str) -> None:
    cfg = {
        "n_agents": 2,
        "n_targets": 4,
        "layout_mode": "seeded",
        "seed": 3,
        "policy": {"kind": "baseline", "name": "greedy"},
        "speed": 30,
        "selected_agent": 0,
    }
    tr = client.post("/api/episodes/run", json=cfg).json()
    assert len(tr["layout"]["agents"]) == 2 and len(tr["layout"]["targets"]) == 4
    assert tr["frames"][-1]["done"] and len(tr["reference_routes"]) == 2
    cfg["policy"] = {"kind": "model", "name": tiny_model, "selection": "argmax"}
    tr = client.post("/api/episodes/run", json=cfg).json()
    assert tr["frames"][1]["scores"]["kind"] == "q" and len(tr["frames"][1]["scores"]["values"]) == 9
    assert client.post("/api/episodes/run", json={**cfg, "n_agents": 11}).status_code == 422
    cfg["policy"] = {"kind": "model", "name": "missing"}
    assert client.post("/api/episodes/run", json=cfg).status_code == 404


def test_eval_job(client: TestClient) -> None:
    body = {
        "policies": [{"kind": "baseline", "name": "greedy"}, {"kind": "baseline", "name": "classical"}],
        "grid": [[1, 2]],
        "episodes": 3,
        "seed": 10_000,
    }
    j = client.post("/api/jobs/eval", json=body).json()
    assert (
        j["status"] == "queued" and j["kind"] == "eval" and set(j["versions"]) == {"python", "torch", "numpy"}
    )
    j = wait_job(client, j["id"])
    assert j["status"] == "finished", j["error"]
    rows = j["result"]["rows"]
    assert [r["policy"] for r in rows] == ["greedy", "classical"] and rows[0]["episodes"] == 3
    j2 = client.post(f"/api/jobs/{j['id']}/relaunch").json()
    assert j2["id"] != j["id"] and j2["config"] == j["config"]
    bad = {**body, "policies": [{"kind": "baseline", "name": "nope"}]}
    assert client.post("/api/jobs/eval", json=bad).status_code == 422


def test_queued_stop_preview_presets(
    client: TestClient, tiny_model: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MARL_MTSP_MAX_JOBS", "0")  # keep everything queued
    cfg = TrainConfig(name=tiny_model, net=NetConfig(hidden=[16])).model_dump(mode="json")
    j = client.post("/api/jobs/train", json={"config": cfg}).json()
    assert j["status"] == "queued" and j["run"].startswith(tiny_model) and j["model"] == tiny_model
    tr = client.post(f"/api/jobs/{j['id']}/preview", json={"n_agents": 2, "n_targets": 3, "seed": 1}).json()
    assert len(tr["frames"]) >= 2 and tr["config"]["policy"]["temperature"] == 0.3
    assert client.post(f"/api/jobs/{j['id']}/stop").json()["status"] == "stopped"

    ps = {p["id"]: p for p in client.get("/api/presets").json()}
    assert set(ps) == {
        "soft_update",
        "weight_decay",
        "dqn_vs_reinforce",
        "general_vs_fixed",
        "softmax_vs_argmax",
    }
    js = client.post("/api/presets/soft_update?variant=quick").json()
    assert [x["run"] for x in js] == ["abl_soft_update_soft_quick", "abl_soft_update_hard_quick"]
    assert js[1]["config"]["dqn"]["target_update"] == "hard" and js[0]["config"]["name"] == js[0]["run"]
    js = client.post("/api/presets/general_vs_fixed?variant=full").json()
    assert (
        js[1]["config"]["layout"]["mode"] == "seeded" and js[1]["model"] == "abl_general_vs_fixed_fixed_full"
    )
    again = client.post("/api/presets/soft_update?variant=quick").json()
    assert again[0]["run"] == "abl_soft_update_soft_quick_2"
    assert client.post("/api/presets/softmax_vs_argmax").status_code == 404  # dqn_general not present
    assert client.post("/api/presets/nope").status_code == 404

    meta = reg.read_meta(tiny_model)  # shipped models must not be overwritten by UI jobs
    (reg.model_dir(tiny_model) / "meta.json").write_text(json.dumps({**meta, "shipped": True}))
    assert client.post("/api/jobs/train", json={"config": cfg}).status_code == 409
    assert client.post(f"/api/jobs/{j['id']}/relaunch").status_code == 409
    assert client.delete(f"/api/models/{tiny_model}").status_code == 409
    for x in client.get("/api/jobs").json():
        client.post(f"/api/jobs/{x['id']}/stop")


def test_train_job_lifecycle(client: TestClient) -> None:
    cfg = TrainConfig.model_validate(
        {
            "name": "tiny_train",
            "num_envs": 4,
            "total_env_steps": 3000,
            "log_every": 500,
            "eval_every": 1500,
            "eval_episodes": 3,
            "eval_configs": [[1, 2]],
            "curriculum": {"enabled": False},
            "n_agents": 1,
            "n_targets": 2,
            "net": {"hidden": [16]},
            "dqn": {"learning_starts": 500, "buffer_size": 10_000},
        }
    )
    j = client.post("/api/jobs/train", json={"config": cfg.model_dump(mode="json")}).json()
    j = wait_job(client, j["id"], timeout=300)
    if j["status"] == "failed" and "NotImplementedError" in (j["error"] or ""):
        pytest.skip("run_training not implemented yet")
    assert j["status"] == "finished", j["error"]
    assert j["progress"] == 1.0 and j["result"]["model"] == "tiny_train"
    assert client.get(f"/api/runs/{j['run']}/metrics").json()
    assert any(m["name"] == "tiny_train" for m in client.get("/api/models").json())


def test_train_job_stop(client: TestClient) -> None:
    cfg = TrainConfig(
        name="tiny_stop", num_envs=4, total_env_steps=10_000_000, log_every=200, net=NetConfig(hidden=[16])
    )
    cfg.dqn.learning_starts = 200
    cfg.dqn.buffer_size = 10_000
    j = client.post("/api/jobs/train", json={"config": cfg.model_dump(mode="json")}).json()
    t0 = time.time()
    while time.time() - t0 < 120:
        j = client.get(f"/api/jobs/{j['id']}").json()
        if j["status"] != "queued" and j["progress"] > 0 or j["status"] in ("finished", "stopped", "failed"):
            break
        time.sleep(0.3)
    if j["status"] == "failed" and "NotImplementedError" in (j["error"] or ""):
        pytest.skip("run_training not implemented yet")
    assert j["status"] == "running" and 0 < j["progress"] < 1 and j["eta_s"] is not None
    client.post(f"/api/jobs/{j['id']}/stop")
    j = wait_job(client, j["id"])
    assert j["status"] == "stopped", j["error"]
    assert any(m["name"] == "tiny_stop" for m in client.get("/api/models").json())


def test_public_demo_mode(client: TestClient, tiny_model: str, monkeypatch: pytest.MonkeyPatch) -> None:
    import api.main as main

    monkeypatch.setattr(main, "DEMO", True)
    assert client.get("/api/health").json()["demo"] is True
    assert (
        client.post("/api/jobs/train", json={"config": {"name": "x", "total_env_steps": 1000}}).status_code
        == 403
    )
    assert client.delete(f"/api/models/{tiny_model}").status_code == 403
    assert client.post("/api/presets/soft_update?variant=quick").status_code == 403
    big = {"policies": [{"kind": "baseline", "name": "greedy"}], "grid": [[1, 2]], "episodes": 500}
    assert client.post("/api/jobs/eval", json=big).status_code == 403
    ok = {"policies": [{"kind": "baseline", "name": "greedy"}], "grid": [[1, 2]], "episodes": 3}
    assert client.post("/api/jobs/eval", json=ok).status_code == 200
