"""Paper A: "Revisiting DQN for multi-agent target visiting: what actually matters".

Every arm is the ablation base config (3M agent transitions, curriculum up to 6 agents / 25 targets) with a
few fields overridden, trained with SEEDS independent seeds. Each run's best checkpoint is then evaluated on
fixed seeded layouts with softmax and argmax selection, and the results are aggregated with 95% CIs.

python -m marl_mtsp.paper_a [--stage train|eval|report|all] [--workers 6] [--seeds 5] [--arms a,b]

Models, curves and the metrics DB go to experiments/paper_a/work/ (gitignored), so the app's models/ and
runs/ are untouched; results.json, results.md and figures/ are the shareable outputs.
"""

from __future__ import annotations

import os
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "experiments" / "paper_a"
WORK = OUT / "work"
# must be set before marl_mtsp.config is imported (here and in spawned workers)
os.environ.setdefault("MARL_MTSP_MODELS_DIR", str(WORK / "models"))
os.environ.setdefault("MARL_MTSP_RUNS_DIR", str(WORK / "runs"))
os.environ.setdefault("MARL_MTSP_DB", str(WORK / "metrics.sqlite"))

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from dataclasses import asdict  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

from marl_mtsp.config import CONFIGS_DIR, PolicySpec, TrainConfig, load_config  # noqa: E402
from marl_mtsp.eval.evaluate import evaluate  # noqa: E402
from marl_mtsp.registry import metrics  # noqa: E402
from marl_mtsp.registry.models import model_dir  # noqa: E402
from marl_mtsp.training.presets import _merge  # noqa: E402
from marl_mtsp.training.trainer import run_training  # noqa: E402

STEPS = 3_000_000
GRID = [(1, 5), (4, 20), (8, 40)]
EVAL_EPISODES = 100
THRESHOLD = 0.95  # validation success on 4x20 for the sample-efficiency metric

# arm -> (description, overrides on configs/ablation_base.yaml)
ARMS: dict[str, tuple[str, dict[str, Any]]] = {
    "default": ("Double DQN, Huber, soft tau=0.005, wd 1e-4, gamma 0.95, curriculum, MLP 256x2", {}),
    "hard_target": ("hard target copy every 1000 updates", {"dqn": {"target_update": "hard"}}),
    "no_double": ("vanilla max target (no Double DQN)", {"dqn": {"double": False}}),
    "mse": ("MSE loss instead of Huber (thesis)", {"dqn": {"loss": "mse"}}),
    "gamma_0.8": ("gamma 0.8 (thesis)", {"dqn": {"gamma": 0.8}}),
    "no_wd": ("no weight decay", {"dqn": {"weight_decay": 0.0}}),
    "wd_0.01": ("weight decay 0.01 (thesis)", {"dqn": {"weight_decay": 0.01}}),
    "no_curriculum": (
        "full N/M range sampled from the start",
        {"curriculum": {"start_n_agents_max": 6, "start_n_targets_max": 25}},
    ),
    "dueling": ("dueling head", {"dqn": {"dueling": True}}),
    "attention": ("attention set encoder instead of MLP", {"net": {"arch": "attention"}}),
    "per": ("prioritized replay", {"dqn": {"prioritized": True}}),
    "thesis_recipe": (
        "thesis hyperparameters: gamma 0.8, MSE, no Double DQN, wd 0.01, batch 64, no grad clip",
        {
            "dqn": {
                "gamma": 0.8,
                "loss": "mse",
                "double": False,
                "weight_decay": 0.01,
                "batch_size": 64,
                "grad_clip": 1e9,
            }
        },
    ),
    "reinforce": (
        "REINFORCE, same observation/curriculum/budget",
        {"algo": "reinforce", "num_envs": 16, "reinforce": {"lr": 0.002, "entropy_coef": 0.03}},
    ),
    "fixed": (
        "one seeded 4x20 layout, no curriculum (validated on random 4x20)",
        {
            "layout": {"mode": "seeded", "seed": 42},
            "n_agents": 4,
            "n_targets": 20,
            "curriculum": {"enabled": False},
        },
    ),
}
FIG_GROUPS = {
    "stability": ["default", "hard_target", "no_double", "mse", "gamma_0.8", "thesis_recipe"],
    "regularisation": ["default", "no_wd", "wd_0.01"],
    "curriculum_architecture": ["default", "no_curriculum", "dueling", "attention", "per"],
    "algorithm_layout": ["default", "reinforce", "fixed"],
}


def run_id(arm: str, seed: int) -> str:
    return f"pa_{arm.replace('.', '')}_s{seed}"


def make_config(arm: str, seed: int) -> TrainConfig:
    base = load_config(CONFIGS_DIR / "ablation_base.yaml").model_dump(mode="json")
    d = _merge(base, ARMS[arm][1]) | {
        "name": run_id(arm, seed),
        "seed": seed,
        "total_env_steps": STEPS,
        "eval_every": STEPS // 20,
        "log_every": STEPS // 300,
    }
    return TrainConfig.model_validate(d)


def _train(cfg_json: dict[str, Any]) -> dict[str, Any]:
    cfg = TrainConfig.model_validate(cfg_json)
    res = run_training(cfg, run_name=cfg.name)
    (WORK / "done").mkdir(parents=True, exist_ok=True)
    (WORK / "done" / f"{cfg.name}.json").write_text(json.dumps(res))
    print(f"[paper_a] {cfg.name}: {res['wall_time_s']:.0f}s best={res['best_val_score']}", flush=True)
    return res


def _eval(name: str) -> None:
    specs = [
        PolicySpec(name=name, selection="softmax", temperature=0.3),
        PolicySpec(name=name, selection="argmax"),
    ]
    rows = evaluate(specs, GRID, episodes=EVAL_EPISODES)
    for r, sel in zip(rows, [s.selection for s in specs for _ in GRID], strict=True):
        r.policy = sel
    out = [{k: v for k, v in asdict(r).items() if k != "lengths"} for r in rows]
    (WORK / "eval").mkdir(parents=True, exist_ok=True)
    (WORK / "eval" / f"{name}.json").write_text(json.dumps(out))
    print(f"[paper_a] evaluated {name}", flush=True)


def _pool(fn: Any, items: list[Any], workers: int) -> None:
    """Run fn over items; a failed item is logged and skipped (rerun the stage to retry it)."""
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
        futs = {ex.submit(fn, it): it for it in items}
        for f in as_completed(futs):
            if f.exception() is not None:
                it = futs[f]
                print(
                    f"[paper_a] FAILED {it.get('name', it) if isinstance(it, dict) else it}: {f.exception()!r}",
                    flush=True,
                )


def stage_train(arms: list[str], seeds: int, workers: int) -> None:
    todo = [
        make_config(a, s).model_dump(mode="json")
        for s in range(seeds)  # seed-major order: every arm gets seed 0 first
        for a in arms
        if not (WORK / "done" / f"{run_id(a, s)}.json").exists()
    ]
    print(f"[paper_a] training {len(todo)} runs with {workers} workers", flush=True)
    _pool(_train, todo, workers)


def stage_eval(arms: list[str], seeds: int, workers: int) -> None:
    todo = [
        run_id(a, s)
        for a in arms
        for s in range(seeds)
        if (model_dir(run_id(a, s)) / "model.pt").exists()
        and not (WORK / "eval" / f"{run_id(a, s)}.json").exists()
    ]
    print(f"[paper_a] evaluating {len(todo)} models", flush=True)
    _pool(_eval, todo, workers)


# ---------------- report ----------------


def ci95(x: list[float]) -> tuple[float, float]:
    a = np.asarray(x, float)
    if len(a) < 2:
        return float(a.mean()) if len(a) else float("nan"), float("nan")
    return float(a.mean()), float(stats.t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a)))


def _first_cross(series: list[list[float]], thr: float) -> float:
    return next((s for s, v in series if v >= thr), float("nan"))


def _curve(series: list[list[float]], grid: np.ndarray) -> np.ndarray:
    if not series:
        return np.full_like(grid, np.nan)
    s = np.asarray(series, float)
    return np.interp(grid, s[:, 0], s[:, 1], left=np.nan, right=s[-1, 1])


def stage_report(arms: list[str], seeds: int) -> dict[str, Any]:
    res: dict[str, Any] = {
        "steps": STEPS,
        "seeds": seeds,
        "grid": GRID,
        "eval_episodes": EVAL_EPISODES,
        "arms": {},
    }
    grid = np.linspace(0, STEPS, 61)
    curves: dict[str, dict[str, np.ndarray]] = {}
    for arm in arms:
        per_seed: list[dict[str, Any]] = []
        cv: dict[str, list[np.ndarray]] = {"val_success_4x20": [], "episode_length": []}
        for s in range(seeds):
            name = run_id(arm, s)
            done, ev = WORK / "done" / f"{name}.json", WORK / "eval" / f"{name}.json"
            if not (done.exists() and ev.exists()):
                continue
            m = metrics.get_metrics(name, ["val_success_4x20", "episode_length"])
            rec = {"seed": s, "wall_time_s": json.loads(done.read_text())["wall_time_s"]}
            rec["steps_to_95"] = _first_cross(m.get("val_success_4x20", []), THRESHOLD)
            for r in json.loads(ev.read_text()):
                k = f"{r['policy']}_{r['n_agents']}x{r['n_targets']}"
                rec[k] = {
                    f: r[f] for f in ("success_rate", "median_length", "mean_path_length", "collisions_mean")
                }
            per_seed.append(rec)
            for key in cv:
                cv[key].append(_curve(m.get(key, []), grid))
        if not per_seed:
            continue
        agg: dict[str, Any] = {"n": len(per_seed), "description": ARMS[arm][0]}
        for key in ("wall_time_s", "steps_to_95"):
            vals = [r[key] for r in per_seed]
            agg[key] = ci95([v for v in vals if np.isfinite(v)]) + (int(sum(np.isfinite(v) for v in vals)),)
        for k in [k for k in per_seed[0] if isinstance(per_seed[0][k], dict)]:
            agg[k] = {f: ci95([r[k][f] for r in per_seed]) for f in per_seed[0][k]}
        agg["per_seed"] = per_seed
        res["arms"][arm] = agg
        curves[arm] = {k: np.array(v) for k, v in cv.items()}
    _welch(res)
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    (OUT / "results.md").write_text(_markdown(res))
    _figures(curves, grid)
    print(f"[paper_a] wrote {OUT / 'results.md'}", flush=True)
    return res


def _welch(res: dict[str, Any]) -> None:
    """p-values vs default (Welch t-test over seeds) for the headline 4x20 softmax metrics."""
    base = res["arms"].get("default")
    if not base:
        return
    for arm, agg in res["arms"].items():
        agg["p_vs_default"] = {}
        for f in ("success_rate", "median_length", "mean_path_length", "collisions_mean"):
            a = [r["softmax_4x20"][f] for r in agg["per_seed"]]
            b = [r["softmax_4x20"][f] for r in base["per_seed"]]
            p = (
                stats.ttest_ind(a, b, equal_var=False).pvalue
                if arm != "default" and len(a) > 1
                else float("nan")
            )
            agg["p_vs_default"][f] = float(p)


def _fmt(mc: tuple[float, float], pct: bool = False, digits: int = 1) -> str:
    m, c = mc[0], mc[1]
    if not np.isfinite(m):
        return "–"
    if pct:
        m, c = 100 * m, 100 * c
    return f"{m:.{digits}f} ± {c:.{digits}f}" if np.isfinite(c) else f"{m:.{digits}f}"


def _markdown(res: dict[str, Any]) -> str:
    L = [
        "# Paper A results",
        "",
        f"{res['steps'] / 1e6:.0f}M agent transitions per run, up to {res['seeds']} seeds per arm. Final evaluation of "
        f"each run's best checkpoint on {res['eval_episodes']} seeded layouts per config. Values are mean ± 95% CI "
        "over seeds (t-distribution); p = Welch t-test vs `default` on the 4x20 softmax metric.",
        "",
        "## 4 agents / 20 targets (softmax T=0.3)",
        "",
        "| arm | seeds | success % | median len | path | collisions | p(len) | p(coll) | transitions to 95% val "
        "(runs reaching) | wall s |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for arm, a in res["arms"].items():
        k = a.get("softmax_4x20", {})
        p = a.get("p_vs_default", {})
        st = a["steps_to_95"]
        L.append(
            f"| {arm} | {a['n']} | {_fmt(k['success_rate'], True)} | {_fmt(k['median_length'])} | "
            f"{_fmt(k['mean_path_length'], digits=2)} | {_fmt(k['collisions_mean'], digits=2)} | "
            f"{p.get('median_length', float('nan')):.3f} | {p.get('collisions_mean', float('nan')):.3f} | "
            f"{_fmt((st[0] / 1e3, st[1] / 1e3), digits=0) + 'k' if st[2] else '–'} ({st[2]}/{a['n']}) | {_fmt(a['wall_time_s'], digits=0)} |"
        )
    L += ["", "## Generalisation and selection rule", ""]
    L += ["| arm | 1x5 softmax | 8x40 softmax (out of training range) | 4x20 argmax len | 4x20 argmax coll |"]
    L += ["|---|---|---|---|---|"]
    for arm, a in res["arms"].items():
        L.append(
            f"| {arm} | {_fmt(a['softmax_1x5']['success_rate'], True)}% / {_fmt(a['softmax_1x5']['median_length'])} | "
            f"{_fmt(a['softmax_8x40']['success_rate'], True)}% / {_fmt(a['softmax_8x40']['median_length'])} | "
            f"{_fmt(a['argmax_4x20']['median_length'])} | {_fmt(a['argmax_4x20']['collisions_mean'], digits=2)} |"
        )
    L += ["", "## Arms", ""] + [f"- `{arm}`: {a['description']}" for arm, a in res["arms"].items()]
    L += ["", "Figures: `figures/*.png` (mean ± 95% CI bands over seeds)."]
    return "\n".join(L) + "\n"


def _figures(curves: dict[str, dict[str, np.ndarray]], grid: np.ndarray) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    for group, arms in FIG_GROUPS.items():
        arms = [a for a in arms if a in curves]
        if not arms:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        for ax, key, title in zip(
            axes,
            ["val_success_4x20", "episode_length"],
            ["validation success, 4x20", "training episode length"],
            strict=True,
        ):
            for arm in arms:
                y = curves[arm][key]
                if not len(y):
                    continue
                n = np.sum(np.isfinite(y), axis=0)
                mu = np.nanmean(y, axis=0)
                sd = np.nanstd(y, axis=0, ddof=1) if y.shape[0] > 1 else np.zeros_like(mu)
                ci = stats.t.ppf(0.975, np.maximum(n - 1, 1)) * sd / np.sqrt(np.maximum(n, 1))
                ax.plot(grid / 1e6, mu, label=arm)
                ax.fill_between(grid / 1e6, mu - ci, mu + ci, alpha=0.2)
            ax.set_title(title)
            ax.set_xlabel("agent transitions (M)")
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / "figures" / f"{group}.png", dpi=150)
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["train", "eval", "report", "all"], default="all")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--arms", default=",".join(ARMS))
    a = ap.parse_args()
    arms = [x for x in a.arms.split(",") if x]
    unknown = set(arms) - set(ARMS)
    if unknown:
        raise SystemExit(f"unknown arms: {sorted(unknown)}")
    t = time.time()
    if a.stage in ("train", "all"):
        stage_train(arms, a.seeds, a.workers)
    if a.stage in ("eval", "all"):
        stage_eval(arms, a.seeds, a.workers)
    if a.stage in ("report", "all"):
        stage_report(arms, a.seeds)
    print(f"[paper_a] {a.stage} done in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
