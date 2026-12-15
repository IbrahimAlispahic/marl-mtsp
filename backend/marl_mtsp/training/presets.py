"""Ablation presets (section 7.5): one base config, each arm overrides a few fields.

Run / model name: abl_<preset>_<arm>_<variant>. Shipped runs use variant "full".
"""

from __future__ import annotations

from typing import Any

from marl_mtsp.config import CONFIGS_DIR, PolicySpec, TrainConfig, load_config

VARIANT_STEPS = {"quick": 300_000, "full": 3_000_000}

# preset id -> (title, description, {arm: overrides})
PRESETS: dict[str, tuple[str, str, dict[str, dict[str, Any]]]] = {
    "soft_update": (
        "Soft vs hard target update",
        "Polyak averaging tau=0.005 every step vs hard copy every 1000 gradient steps.",
        {"soft": {}, "hard": {"dqn": {"target_update": "hard", "hard_update_every": 1000}}},
    ),
    "weight_decay": (
        "Weight decay",
        "Adam weight decay 1e-4 vs 0.",
        {"wd": {}, "nowd": {"dqn": {"weight_decay": 0.0}}},
    ),
    "dqn_vs_reinforce": (
        "DQN vs REINFORCE",
        "Same curriculum, observation and budget; value-based vs policy-gradient.",
        {
            "dqn": {},
            "reinforce": {
                "algo": "reinforce",
                "num_envs": 16,
                "reinforce": {"lr": 0.002, "entropy_coef": 0.03},
            },
        },
    ),
    "general_vs_fixed": (
        "General vs fixed-layout training",
        "Random layouts with a curriculum vs one seeded 4-agent/20-target layout, both from scratch.",
        {
            "general": {},
            "fixed": {
                "layout": {"mode": "seeded", "seed": 42},
                "n_agents": 4,
                "n_targets": 20,
                "curriculum": {"enabled": False},
                "eval_episodes": 20,
            },
        },
    ),
}

# eval-only preset: dqn_general with softmax vs argmax selection
EVAL_PRESETS: dict[str, tuple[str, str, list[PolicySpec], list[tuple[int, int]]]] = {
    "softmax_vs_argmax": (
        "Softmax vs argmax at validation",
        "dqn_general evaluated with softmax (T=0.3) vs argmax action selection.",
        [
            PolicySpec(name="dqn_general", selection="softmax", temperature=0.3),
            PolicySpec(name="dqn_general", selection="argmax"),
        ],
        [(1, 5), (4, 20), (8, 40)],
    ),
}


def _merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def run_name(preset: str, arm: str, variant: str) -> str:
    return f"abl_{preset}_{arm}_{variant}"


def preset_configs(preset: str, variant: str = "quick") -> list[TrainConfig]:
    if preset not in PRESETS or variant not in VARIANT_STEPS:
        raise KeyError(f"unknown preset/variant {preset}/{variant}")
    base = load_config(CONFIGS_DIR / "ablation_base.yaml").model_dump(mode="json")
    steps = VARIANT_STEPS[variant]
    out = []
    for arm, over in PRESETS[preset][2].items():
        name = run_name(preset, arm, variant)
        d = _merge(base, over) | {
            "name": name,
            "total_env_steps": steps,
            "eval_every": max(steps // 20, 15_000),
            "log_every": max(steps // 300, 2_000),
        }
        out.append(TrainConfig.model_validate(d))
    return out


def list_presets() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [
        {
            "id": pid,
            "title": t,
            "description": desc,
            "kind": "train",
            "variants": list(VARIANT_STEPS),
            "arms": list(arms),
            "runs": {v: [run_name(pid, a, v) for a in arms] for v in VARIANT_STEPS},
        }
        for pid, (t, desc, arms) in PRESETS.items()
    ]
    out += [
        {
            "id": pid,
            "title": t,
            "description": desc,
            "kind": "eval",
            "variants": ["quick", "full"],
            "arms": [p.selection for p in specs],
            "runs": {},
        }
        for pid, (t, desc, specs, _g) in EVAL_PRESETS.items()
    ]
    return out
