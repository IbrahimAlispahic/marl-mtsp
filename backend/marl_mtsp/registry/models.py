"""Checkpoint I/O for models/<name>/ (CONTRACTS.md §4)."""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from torch import nn

from marl_mtsp import config as C
from marl_mtsp.config import EnvConfig, NetConfig, TrainConfig, dump_config
from marl_mtsp.env import obs_dim
from marl_mtsp.models.nets import build_net


def models_dir() -> Path:
    return C.MODELS_DIR


def model_dir(name: str) -> Path:
    if not name or "/" in name or "\\" in name or name.startswith("."):
        raise ValueError(f"invalid model name: {name!r}")
    return models_dir() / name


def git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=C.REPO_ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def build_meta(cfg: TrainConfig, **extra: Any) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "name": cfg.name,
        "algo": cfg.algo,
        "obs_version": 1,
        "obs_dim": obs_dim(cfg.env.k_targets, cfg.env.k_agents),
        "n_actions": cfg.env.action_set,
        "action_set": cfg.env.action_set,
        "net": {
            "arch": cfg.net.arch,
            "hidden": cfg.net.hidden,
            "dueling": cfg.dqn.dueling and cfg.algo == "dqn",
        },
        "train_config": cfg.model_dump(mode="json"),
        "git_hash": git_hash(),
        "created_at": now_iso(),
        "shipped": False,
    }
    meta.update(extra)
    return meta


def save_model(
    name: str,
    net: nn.Module,
    meta: dict[str, Any],
    cfg: TrainConfig | None = None,
    filename: str = "model.pt",
) -> Path:
    d = model_dir(name)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / (filename + ".tmp")
    torch.save(net.state_dict(), tmp)
    tmp.replace(d / filename)
    if filename == "model.pt":
        (d / "meta.json").write_text(json.dumps(meta, indent=2))
        if cfg is not None:
            dump_config(cfg, d / "config.yaml")
    return d


def read_meta(name: str) -> dict[str, Any]:
    return json.loads((model_dir(name) / "meta.json").read_text())


def net_from_meta(meta: dict[str, Any]) -> nn.Module:
    env_cfg = EnvConfig.model_validate(meta["train_config"]["env"])
    n = meta["net"]
    return build_net(
        NetConfig(arch=n["arch"], hidden=n["hidden"]),
        meta["obs_dim"],
        meta["n_actions"],
        bool(n.get("dueling")),
        env_cfg,
    )


def load_net(name: str, filename: str = "model.pt") -> tuple[nn.Module, dict[str, Any]]:
    meta = read_meta(name)
    net = net_from_meta(meta)
    net.load_state_dict(torch.load(model_dir(name) / filename, map_location="cpu", weights_only=True))
    net.eval()
    return net, meta


def list_models() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not models_dir().exists():
        return out
    for d in sorted(models_dir().iterdir()):
        if (d / "meta.json").exists() and (d / "model.pt").exists():
            meta = json.loads((d / "meta.json").read_text())
            meta.pop("train_config", None)
            meta["has_eval_report"] = (d / "eval_report.json").exists()
            out.append(meta)
    return out


def get_model(name: str) -> dict[str, Any]:
    d = model_dir(name)
    meta = read_meta(name)
    rep = d / "eval_report.json"
    meta["eval_report"] = json.loads(rep.read_text()) if rep.exists() else None
    md = d / "eval_report.md"
    meta["eval_report_md"] = md.read_text() if md.exists() else None
    return meta


def delete_model(name: str) -> None:
    shutil.rmtree(model_dir(name))
