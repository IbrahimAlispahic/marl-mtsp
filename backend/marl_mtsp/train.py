"""CLI: python -m marl_mtsp.train --config configs/dqn_general.yaml [--set dqn.lr=5e-4 ...]"""

from __future__ import annotations

import argparse
import json

import yaml

from marl_mtsp.config import TrainConfig, load_config
from marl_mtsp.training.trainer import run_training


def apply_overrides(cfg: TrainConfig, sets: list[str]) -> TrainConfig:
    data = cfg.model_dump(mode="json")
    for s in sets:
        key, val = s.split("=", 1)
        node = data
        *path, last = key.split(".")
        for p in path:
            node = node[p]
        node[last] = yaml.safe_load(val)
    return TrainConfig.model_validate(data)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", default=None, help="run name (default: <name>_<timestamp>)")
    ap.add_argument("--set", action="append", default=[], help="override, e.g. dqn.lr=5e-4")
    a = ap.parse_args()
    cfg = apply_overrides(load_config(a.config), a.set)
    print(json.dumps(run_training(cfg, a.run), indent=2, default=str))


if __name__ == "__main__":
    main()
