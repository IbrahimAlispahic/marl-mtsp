"""Reproduce every shipped model, ablation run and eval report (`make train-default`).

python -m marl_mtsp.ship [--stage train|fixed|eval|all] [--workers 6] [--episodes 200]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from typing import Any

from marl_mtsp.algos.policies import ClassicalPolicy, make_policy
from marl_mtsp.config import CONFIGS_DIR, PolicySpec, TrainConfig, load_config
from marl_mtsp.env import seeded_layout
from marl_mtsp.eval.evaluate import EvalRow, evaluate, row_from_stats, run_episodes, spec_label, write_report
from marl_mtsp.registry import metrics
from marl_mtsp.registry.models import model_dir, read_meta
from marl_mtsp.training.presets import PRESETS, preset_configs
from marl_mtsp.training.trainer import run_training

GRID_GENERAL = [(1, 5), (2, 8), (4, 20), (6, 25), (8, 40), (10, 50)]
BASELINES = [PolicySpec(kind="baseline", name=b) for b in ("random", "greedy", "classical")]


def _train(cfg_json: dict[str, Any]) -> dict[str, Any]:
    cfg = TrainConfig.model_validate(cfg_json)
    t = time.time()
    res = run_training(cfg, run_name=cfg.name)
    print(f"[ship] trained {cfg.name} in {time.time() - t:.0f}s: {res}", flush=True)
    return res


def _train_all(cfgs: list[TrainConfig], workers: int) -> None:
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
        for _ in ex.map(_train, [c.model_dump(mode="json") for c in cfgs]):
            pass


def _mark_shipped(name: str, keep_model: bool = True) -> None:
    run = metrics.list_runs()
    rec = next((r for r in run if r["name"] == name), None)
    if rec is None:
        return
    metrics.upsert_run(name, shipped=True)
    metrics.write_summary(name, rec["algo"], rec["config"], shipped=True)
    d = model_dir(name)
    if keep_model and (d / "meta.json").exists():
        meta = read_meta(name)
        meta["shipped"] = True
        (d / "meta.json").write_text(json.dumps(meta, indent=2))
    elif not keep_model and d.exists():
        shutil.rmtree(d)  # ablation arms ship as learning curves only


def _quality_bars(rows: list[EvalRow], label: str) -> dict[str, Any]:
    def get(policy: str, n: int, m: int) -> EvalRow:
        return next(r for r in rows if r.policy == policy and (r.n_agents, r.n_targets) == (n, m))

    d1, d4, d8 = get(label, 1, 5), get(label, 4, 20), get(label, 8, 40)
    g4 = get("greedy", 4, 20)
    beats_random = all(
        get(label, n, m).success_rate >= get("random", n, m).success_rate + 0.5 for n, m in GRID_GENERAL
    )
    fewer_coll = all(
        get(label, n, m).collisions_mean < get("greedy", n, m).collisions_mean
        for n, m in GRID_GENERAL
        if n > 1
    )
    bars = {
        "1x5 success >= 98%": d1.success_rate >= 0.98,
        "4x20 success >= 95%": d4.success_rate >= 0.95,
        "4x20 median length <= 1.5x greedy": d4.median_length <= 1.5 * g4.median_length,
        "8x40 success >= 80% (aim, out of training range)": d8.success_rate >= 0.80,
        "beats random by a wide margin everywhere": beats_random,
        "lower collision rate than greedy (N>1)": fewer_coll,
    }
    return {"quality_bars": bars, "all_pass": all(bars.values())}


def _bars_md(q: dict[str, Any]) -> str:
    return "## Quality bars\n\n" + "".join(
        f"- [{'x' if ok else ' '}] {k}\n" for k, ok in q["quality_bars"].items()
    )


def eval_general(episodes: int) -> None:
    sm = PolicySpec(name="dqn_general", selection="softmax", temperature=0.3)
    am = PolicySpec(name="dqn_general", selection="argmax")
    rows = evaluate([sm, am, *BASELINES], GRID_GENERAL, episodes)
    q = _quality_bars(rows, spec_label(sm))
    write_report("dqn_general", rows, episodes, 10_000, notes=_bars_md(q), extra=q)
    print(_bars_md(q))

    rs = PolicySpec(name="reinforce_general", selection="softmax", temperature=1.0)
    ra = PolicySpec(name="reinforce_general", selection="argmax")
    grid = [(1, 5), (4, 20), (8, 40)]
    rrows = evaluate([rs, ra, sm, *BASELINES], grid, episodes)
    write_report(
        "reinforce_general",
        rrows,
        episodes,
        10_000,
        notes="REINFORCE baseline trained on the same curriculum; dqn_general shown for comparison.\n",
    )


def eval_fixed(episodes: int) -> None:
    cfg = load_config(CONFIGS_DIR / "dqn_fixed_4a20t.yaml")
    lay = seeded_layout(cfg.layout.seed, cfg.n_agents, cfg.n_targets, cfg.env)
    lays = [lay] * episodes
    ref = run_episodes(ClassicalPolicy(0), lays, cfg.env)
    planned = tuple(s.path_length for s in ref)
    specs = [
        PolicySpec(name="dqn_fixed_4a20t", selection="softmax", temperature=0.3),
        PolicySpec(name="dqn_fixed_4a20t", selection="argmax"),
        PolicySpec(name="dqn_general", selection="softmax", temperature=0.3),
        PolicySpec(name="dqn_general", selection="argmax"),
        *BASELINES[1:],
    ]
    rows = []
    for spec in specs:
        stats = run_episodes(make_policy(spec, cfg.env, seed=4_020), lays, cfg.env, seed=0)
        r = row_from_stats(spec_label(spec) + " [fixed layout]", 4, 20, stats, planned)
        rows.append(r)
    rows += evaluate(specs[:1] + specs[2:3] + [BASELINES[1]], [(4, 20)], episodes)
    notes = (
        f"First block: the fixed training layout (seeded_layout seed={cfg.layout.seed}), {episodes} episodes "
        "(differences come from softmax sampling). Second block: random held-out 4x20 layouts.\n"
    )
    write_report("dqn_fixed_4a20t", rows, episodes, cfg.layout.seed, notes=notes)


def main() -> None:
    os.environ["MARL_MTSP_OVERWRITE_SHIPPED"] = "1"  # inherited by spawned workers
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", default="all", choices=["train", "fixed", "eval", "all"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--episodes", type=int, default=200)
    a = ap.parse_args()
    t0 = time.time()
    abl = [c for p in PRESETS for c in preset_configs(p, "full")]
    if a.stage in ("train", "all"):
        main_cfgs = [load_config(CONFIGS_DIR / f"{n}.yaml") for n in ("dqn_general", "reinforce_general")]
        _train_all(main_cfgs + abl, a.workers)
    if a.stage in ("fixed", "train", "all"):
        _train_all([load_config(CONFIGS_DIR / "dqn_fixed_4a20t.yaml")], 1)
    for name in ("dqn_general", "reinforce_general", "dqn_fixed_4a20t"):
        _mark_shipped(name)
    for c in abl:
        _mark_shipped(c.name, keep_model=False)
    if a.stage in ("eval", "all"):
        eval_general(a.episodes)
        eval_fixed(min(a.episodes, 100))
    print(f"[ship] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
